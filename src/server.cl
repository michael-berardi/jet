// SPDX-License-Identifier: Apache-2.0
// HTTP/1.1 + SSE front end (OpenAI and Anthropic shapes). The engine is reached through one channel:
// the server sends a `Job`, the engine answers with `GenerationEvent`s ending in `Done` or `Error`.

use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::fd::AsRawFd;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use crate::chat;
use crate::chat::{ChatRequest, ContentPart, Delta, Message, StreamParser, ToolCall};
use crate::config::JetConfig;
use crate::sampler::{SamplingParams, StopMatcher};
use crate::tokenizer::Segment;

const MAX_HEAD: usize = 65536;
const MAX_BODY: usize = 67108864;
const MAX_CONNECTIONS: i64 = 128;
const MAX_IMAGES: usize = 8;
const MAX_PROMPT: usize = 4 * 1024 * 1024;
/// How often a request that is not streamed checks that its client is still there.
const CLIENT_CHECK: Duration = Duration::from_millis(500);

extern "C" {
    #[axiom]
    fn recv(fd: i32, buf: *mut u8, len: usize, flags: i32) -> isize;
}

/// A connection, and the CORS headers of every answer on it, errors included.
struct Client {
    tcp: TcpStream,
    cors: String,
    keep_alive: bool,
    buf: Vec<u8>,
}

impl Client {
    /// Whether the client closed the connection. Reads nothing and does not wait.
    fn left(&self) -> bool {
        let mut byte = [0u8; 1];
        let flags: i32 = 0x2 | 0x80; // MSG_PEEK | MSG_DONTWAIT
        let n = unsafe { recv(self.tcp.as_raw_fd(), byte.as_mut_ptr(), 1, flags) };
        if n < 0 {
            let kind = std::io::Error::last_os_error().kind();
            return kind != std::io::ErrorKind::WouldBlock && kind != std::io::ErrorKind::Interrupted;
        }
        n == 0
    }
}

/// Whether a web page's origin is this machine: plain HTTP on a loopback name, with any port.
fn is_local(origin: &str) -> bool {
    for host in ["http://localhost", "http://127.0.0.1", "http://[::1]"] {
        if let Some(rest) = origin.strip_prefix(host) {
            return match rest.strip_prefix(":") {
                Some(port) => !port.is_empty() && port.len() <= 5 && port.bytes().all(|b| b.is_ascii_digit()),
                None => rest.is_empty(),
            };
        }
    }
    false
}

/// The CORS headers for a request's head: only local web pages may read the answers.
fn cors_for(head: &str) -> String {
    for line in head.split("\r\n") {
        if let Some((name, value)) = line.split_once(':') {
            if name.trim().to_lowercase() == "origin" && is_local(value.trim()) {
                return format!("Access-Control-Allow-Origin: {}\r\nVary: Origin\r\n", value.trim());
            }
        }
    }
    "Vary: Origin\r\n".to_string()
}

#[derive(Clone, Debug)]
pub struct GenerationRequest {
    pub id: String,
    /// The rendered prompt; tokenize with `Tokenizer::encode_segments`.
    pub prompt: Vec<Segment>,
    /// Image URLs or data URIs, one per `<|image_pad|>` in prompt order.
    pub images: Vec<String>,
    pub sampling: SamplingParams,
    /// -1 means up to the context size.
    pub max_tokens: i64,
    /// When true, the scheduler only tokenizes the prompt and reports `prompt_tokens`.
    pub count_only: bool,
}

#[derive(Clone, Debug)]
pub struct Usage {
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    pub cached_tokens: i64,
}

#[derive(Clone, Debug)]
pub enum GenerationEvent {
    /// Newly generated text, whole UTF-8 characters, control tags included.
    Text(String),
    /// Finished: "stop" (end token) or "length".
    Done(String, Usage),
    Error(String),
}

pub struct Job {
    pub request: GenerationRequest,
    pub events: mpsc::Sender<GenerationEvent>,
    /// Set by the server when the answer is no longer wanted; the engine should stop.
    pub cancel: Arc<AtomicBool>,
}

struct State {
    cfg: JetConfig,
    jobs: Mutex<mpsc::Sender<Job>>,
    ready: Arc<AtomicBool>,
    serial: AtomicI64,
    active: AtomicI64,
    inflight: Arc<AtomicI64>,
    /// Unix seconds, reported as each model's `created`.
    started: i64,
}

#[derive(Clone, Copy, PartialEq)]
enum Api {
    Chat,
    Completion,
    Messages,
}

/// What the request asked for beyond the engine's part.
struct Options {
    api: Api,
    stream: bool,
    include_usage: bool,
    stops: Vec<String>,
    tools: Vec<Value>,
    thinking_open: bool,
}

struct HttpRequest {
    method: String,
    path: String,
    body: Vec<u8>,
}

struct HttpError {
    status: i64,
    message: String,
}

fn fail(status: i64, message: &str) -> HttpError {
    HttpError { status: status, message: message.to_string() }
}

fn bad(message: &str) -> HttpError {
    fail(400, message)
}

/// The status of an error the engine reports: 400 when the request caused it, else 500.
fn engine_status(message: &str) -> i64 {
    let client = [
        "invalid image",
        "cannot decode image",
        "the image cannot be decoded",
        "the image is ",
        "an image must be",
        "image input needs",
        "the prompt has",
        "bad request",
    ];
    if client.iter().any(|p| message.starts_with(*p)) { 400 } else { 500 }
}

fn reason(status: i64) -> &'static str {
    match status {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        411 => "Length Required",
        413 => "Payload Too Large",
        431 => "Request Header Fields Too Large",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    }
}

fn send(s: &mut Client, text: &str) -> bool {
    s.tcp.write_all(text.as_bytes()).is_ok()
}

fn respond(s: &mut Client, status: i64, body: &Value) {
    let b = body.to_string();
    let conn = if s.keep_alive { "keep-alive" } else { "close" };
    let head = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{}Connection: {}\r\n\r\n",
        status,
        reason(status),
        b.len(),
        s.cors,
        conn
    );
    // A client that has gone away needs no answer.
    if !send(s, &format!("{}{}", head, b)) {
        s.keep_alive = false;
    }
}

fn error_body(api: Api, status: i64, message: &str) -> Value {
    let kind = if status >= 500 { "server_error" } else { "invalid_request_error" };
    if api == Api::Messages {
        json!({"type": "error", "error": {"type": if status >= 500 { "api_error" } else { kind }, "message": message}})
    } else {
        json!({"error": {"code": status, "type": kind, "message": message}})
    }
}

fn read_request(s: &mut Client, idle_eof: bool) -> Result<Option<HttpRequest>, HttpError> {
    let mut data: Vec<u8> = std::mem::take(&mut s.buf);
    let mut chunk = vec![0u8; 16384];
    let mut head_end: usize = 0;
    let mut scan_from: usize = 0;
    loop {
        if data.len() >= 4 {
            let mut i = scan_from;
            while i + 3 < data.len() {
                if data[i] == b'\r' && data[i + 1] == b'\n' && data[i + 2] == b'\r' && data[i + 3] == b'\n' {
                    head_end = i + 4;
                    break;
                }
                i += 1;
            }
            if head_end > 0 {
                if head_end > MAX_HEAD {
                    return Err(fail(431, "request headers are too large"));
                }
                break;
            }
            scan_from = data.len() - 3;
        }
        if data.len() > MAX_HEAD {
            return Err(fail(431, "request headers are too large"));
        }
        let n = match s.tcp.read(&mut chunk) {
            Ok(n) => n,
            Err(e) => {
                if idle_eof && data.is_empty() {
                    return Ok(None);
                }
                return Err(bad(&format!("could not read the request: {}", e)));
            }
        };
        if n == 0 {
            if idle_eof && data.is_empty() {
                return Ok(None);
            }
            return Err(bad("connection closed before the request ended"));
        }
        data.extend_from_slice(&chunk[..n]);
    }
    let head = String::from_utf8_lossy(&data[..head_end]).to_string();
    s.cors = cors_for(&head);
    let mut lines = head.split("\r\n");
    let first = lines.next().unwrap_or("").to_string();
    let mut words = first.split(' ');
    let method = words.next().unwrap_or("").to_string();
    let target = words.next().unwrap_or("").to_string();
    let _version = words.next().unwrap_or("HTTP/1.1");
    let path = match target.split_once('?') {
        Some((p, _)) => p.to_string(),
        None => target.clone(),
    };
    let mut length: usize = 0;
    let mut has_length = false;
    let mut expect = false;
    let mut keep_alive = false;
    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            let name = name.trim().to_lowercase();
            let value = value.trim();
            if name == "content-length" {
                if has_length {
                    return Err(bad("duplicate Content-Length"));
                }
                has_length = true;
                length = match value.parse::<i64>() {
                    Ok(v) if v >= 0 => v as usize,
                    _ => return Err(bad("bad Content-Length")),
                };
            } else if name == "transfer-encoding" {
                return Err(fail(411, "send the body with Content-Length"));
            } else if name == "expect" && value.to_lowercase() == "100-continue" {
                expect = true;
            } else if name == "connection" {
                let lower = value.to_lowercase();
                if lower.contains("close") {
                    keep_alive = false;
                } else if lower.contains("keep-alive") {
                    keep_alive = true;
                }
            }
        }
    }
    s.keep_alive = keep_alive;
    if length > MAX_BODY {
        return Err(fail(413, "request body is larger than 64 MiB"));
    }
    let mut body: Vec<u8> = data[head_end..].to_vec();
    if expect && body.len() < length {
        let _ = send(s, "HTTP/1.1 100 Continue\r\n\r\n");
    }
    while body.len() < length {
        let n = match s.tcp.read(&mut chunk) {
            Ok(n) => n,
            Err(e) => return Err(bad(&format!("could not read the body: {}", e))),
        };
        if n == 0 {
            return Err(bad("connection closed before the body ended"));
        }
        body.extend_from_slice(&chunk[..n]);
    }
    if body.len() > length {
        s.buf = body[length..].to_vec();
        body.truncate(length);
    }
    Ok(Some(HttpRequest { method: method, path: path, body: body }))
}

fn number(v: &Value, key: &str, default: f64, min: f64, max: f64) -> Result<f64, HttpError> {
    if v[key].is_null() {
        return Ok(default);
    }
    match v[key].as_f64() {
        Some(x) if x >= min && x <= max => Ok(x),
        _ => Err(bad(&format!("'{}' must be a number from {} to {}", key, min, max))),
    }
}

fn sampling_of(v: &Value, serial: i64) -> Result<SamplingParams, HttpError> {
    let d = SamplingParams::default();
    let penalty_key = if v["repetition_penalty"].is_null() { "repeat_penalty" } else { "repetition_penalty" };
    let seed: u64 = match v["seed"].as_i64() {
        Some(s) if s >= 0 => s as u64,
        _ => (std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|t| t.as_nanos() as u64)
            .unwrap_or(1))
            ^ (serial as u64),
    };
    Ok(SamplingParams {
        temperature: number(v, "temperature", d.temperature, 0.0, 100.0)?,
        top_k: number(v, "top_k", d.top_k as f64, 0.0, 1000000.0)? as i64,
        top_p: number(v, "top_p", d.top_p, 0.0, 1.0)?,
        min_p: number(v, "min_p", d.min_p, 0.0, 1.0)?,
        repeat_penalty: number(v, penalty_key, d.repeat_penalty, 0.01, 10.0)?,
        frequency_penalty: number(v, "frequency_penalty", d.frequency_penalty, -2.0, 2.0)?,
        presence_penalty: number(v, "presence_penalty", d.presence_penalty, -2.0, 2.0)?,
        repeat_last_n: number(v, "repeat_last_n", d.repeat_last_n as f64, -1.0, 1000000.0)? as i64,
        seed: seed,
    })
}

fn stops_of(v: &Value) -> Result<Vec<String>, HttpError> {
    let mut out: Vec<String> = Vec::new();
    if v.is_null() {
        return Ok(out);
    }
    if let Some(s) = v.as_str() {
        out.push(s.to_string());
        return Ok(out);
    }
    let list = match v.as_array() {
        Some(a) => a,
        None => return Err(bad("stop sequences must be text or a list of text")),
    };
    for s in list {
        match s.as_str() {
            Some(s) => out.push(s.to_string()),
            None => return Err(bad("stop sequences must be text")),
        }
    }
    Ok(out)
}

/// OpenAI content: a string, null, or a list of parts.
fn parts_of(v: &Value) -> Result<Vec<ContentPart>, HttpError> {
    let mut out: Vec<ContentPart> = Vec::new();
    if v.is_null() {
        return Ok(out);
    }
    if let Some(s) = v.as_str() {
        out.push(chat::text_part(s));
        return Ok(out);
    }
    let list = match v.as_array() {
        Some(a) => a,
        None => return Err(bad("message content must be text or a list of parts")),
    };
    for p in list {
        match p["type"].as_str().unwrap_or("") {
            "text" => out.push(chat::text_part(p["text"].as_str().unwrap_or(""))),
            "image" | "image_url" => {
                let url = if let Some(u) = p["image_url"]["url"].as_str() {
                    u.to_string()
                } else if let Some(u) = p["image_url"].as_str() {
                    u.to_string()
                } else if let Some(d) = p["source"]["data"].as_str() {
                    format!("data:{};base64,{}", p["source"]["media_type"].as_str().unwrap_or("image/png"), d)
                } else if let Some(u) = p["source"]["url"].as_str() {
                    u.to_string()
                } else {
                    return Err(bad("image part has no data"));
                };
                out.push(ContentPart { kind: "image".to_string(), data: url });
            }
            other => return Err(bad(&format!("unsupported content part type '{}'", other))),
        }
    }
    Ok(out)
}

fn message(role: &str, content: Vec<ContentPart>) -> Message {
    Message {
        role: role.to_string(),
        content: content,
        reasoning: String::new(),
        tool_calls: Vec::new(),
        tool_call_id: String::new(),
    }
}

fn openai_messages(v: &Value) -> Result<Vec<Message>, HttpError> {
    let list = match v.as_array() {
        Some(a) if !a.is_empty() => a,
        _ => return Err(bad("'messages' must be a non-empty list")),
    };
    let mut out: Vec<Message> = Vec::new();
    for m in list {
        let mut msg = message(m["role"].as_str().unwrap_or(""), parts_of(&m["content"])?);
        msg.reasoning = m["reasoning_content"].as_str().or(m["reasoning"].as_str()).unwrap_or("").to_string();
        msg.tool_call_id = m["tool_call_id"].as_str().unwrap_or("").to_string();
        if let Some(calls) = m["tool_calls"].as_array() {
            for c in calls {
                let f = &c["function"];
                let arguments = match f["arguments"].as_str() {
                    Some(s) => s.to_string(),
                    None => {
                        if f["arguments"].is_null() { String::new() } else { f["arguments"].to_string() }
                    }
                };
                msg.tool_calls.push(ToolCall {
                    id: c["id"].as_str().unwrap_or("").to_string(),
                    name: f["name"].as_str().unwrap_or("").to_string(),
                    arguments: arguments,
                });
            }
        }
        out.push(msg);
    }
    Ok(out)
}

fn anthropic_messages(body: &Value) -> Result<Vec<Message>, HttpError> {
    let mut out: Vec<Message> = Vec::new();
    if !body["system"].is_null() {
        out.push(message("system", parts_of(&body["system"])?));
    }
    let list = match body["messages"].as_array() {
        Some(a) if !a.is_empty() => a,
        _ => return Err(bad("'messages' must be a non-empty list")),
    };
    for m in list {
        let role = m["role"].as_str().unwrap_or("");
        if role != "user" && role != "assistant" && role != "system" {
            return Err(bad(&format!("unexpected message role '{}'", role)));
        }
        let blocks = match m["content"].as_array() {
            Some(a) => a,
            None => {
                out.push(message(role, parts_of(&m["content"])?));
                continue;
            }
        };
        let mut msg = message(role, Vec::new());
        let mut results: i64 = 0;
        for b in blocks {
            match b["type"].as_str().unwrap_or("") {
                "thinking" => msg.reasoning.push_str(b["thinking"].as_str().unwrap_or("")),
                "redacted_thinking" => {}
                "tool_use" => msg.tool_calls.push(ToolCall {
                    id: b["id"].as_str().unwrap_or("").to_string(),
                    name: b["name"].as_str().unwrap_or("").to_string(),
                    arguments: b["input"].to_string(),
                }),
                "tool_result" => {
                    let mut t = message("tool", parts_of(&b["content"])?);
                    t.tool_call_id = b["tool_use_id"].as_str().unwrap_or("").to_string();
                    out.push(t);
                    results += 1;
                }
                _ => {
                    let one = json!([b.clone()]);
                    for p in parts_of(&one)? {
                        msg.content.push(p);
                    }
                }
            }
        }
        if results == 0 || !msg.content.is_empty() {
            out.push(msg);
        }
    }
    Ok(out)
}

fn tools_of(body: &Value, api: Api) -> Result<Vec<Value>, HttpError> {
    let mut out: Vec<Value> = Vec::new();
    if body["tools"].is_null() || body["tool_choice"].as_str() == Some("none") || body["tool_choice"]["type"].as_str() == Some("none") {
        return Ok(out);
    }
    let list = match body["tools"].as_array() {
        Some(a) => a,
        None => return Err(bad("'tools' must be a list")),
    };
    for t in list {
        if !t.is_object() {
            return Err(bad("each tool must be an object"));
        }
        if api == Api::Messages {
            out.push(json!({"type": "function", "function": {
                "name": t["name"].clone(),
                "description": t["description"].clone(),
                "parameters": t["input_schema"].clone()
            }}));
        } else if !t["function"].is_null() {
            out.push(json!({"type": "function", "function": t["function"].clone()}));
        } else {
            out.push(json!({"type": "function", "function": t.clone()}));
        }
    }
    Ok(out)
}

fn prepare(state: &State, api: Api, body: &Value) -> Result<(GenerationRequest, Options), HttpError> {
    let serial = state.serial.fetch_add(1, Ordering::SeqCst);
    let prefix = match api {
        Api::Chat => "chatcmpl",
        Api::Completion => "cmpl",
        Api::Messages => "msg",
    };
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|t| t.as_secs() as i64)
        .unwrap_or(0);
    if body["n"].as_i64().unwrap_or(1) != 1 {
        return Err(bad("only n = 1 is supported"));
    }
    let max_key = if body["max_completion_tokens"].is_null() {
        if body["max_tokens"].is_null() { "n_predict" } else { "max_tokens" }
    } else {
        "max_completion_tokens"
    };
    let max_tokens = number(body, max_key, -1.0, -1.0, 1048576.0)? as i64;
    let sampling = sampling_of(body, serial)?;
    let stops = stops_of(if api == Api::Messages { &body["stop_sequences"] } else { &body["stop"] })?;
    let mut images: Vec<String> = Vec::new();
    let mut tools: Vec<Value> = Vec::new();
    let mut thinking_open = false;
    let prompt: Vec<Segment>;
    if api == Api::Completion {
        let text = match body["prompt"].as_str() {
            Some(s) => s.to_string(),
            None => match body["prompt"].as_array() {
                Some(a) if a.len() == 1 && a[0].is_string() => a[0].as_str().unwrap_or("").to_string(),
                _ => return Err(bad("'prompt' must be one text")),
            },
        };
        if text.is_empty() {
            return Err(bad("'prompt' is empty"));
        }
        prompt = vec![Segment { text: text, special: true }];
    } else {
        let messages = if api == Api::Messages { anthropic_messages(body)? } else { openai_messages(&body["messages"])? };
        for m in messages.iter() {
            for p in m.content.iter() {
                if p.kind == "image" {
                    images.push(p.data.clone());
                }
            }
        }
        if images.len() > MAX_IMAGES {
            return Err(bad(&format!("the request has {} images; at most {} are allowed", images.len(), MAX_IMAGES)));
        }
        if !images.is_empty() && state.cfg.mmproj_path.is_empty() {
            return Err(bad("image input needs the server to be started with --mmproj"));
        }
        tools = tools_of(body, api)?;
        let kwargs = &body["chat_template_kwargs"];
        let mut enable: i64 = match body["enable_thinking"].as_bool().or(kwargs["enable_thinking"].as_bool()) {
            Some(b) => b as i64,
            None => -1,
        };
        let mut effort = body["reasoning_effort"]
            .as_str()
            .or(kwargs["reasoning_effort"].as_str())
            .or(body["output_config"]["effort"].as_str())
            .unwrap_or("")
            .to_string();
        if api == Api::Messages {
            match body["thinking"]["type"].as_str().unwrap_or("") {
                "disabled" => {
                    enable = 0;
                    effort = String::new();
                }
                "enabled" | "adaptive" => enable = 1,
                _ => {}
            }
            if effort == "max" {
                effort = "xhigh".to_string();
            }
        }
        let resolved = match chat::resolve_effort(enable, &effort, &state.cfg.default_reasoning_effort, state.cfg.strict_thinking) {
            Ok(e) => e,
            Err(e) => return Err(bad(&e)),
        };
        thinking_open = resolved != "off";
        let req = ChatRequest {
            messages: messages,
            tools: tools.clone(),
            effort: resolved,
            preserve_thinking: kwargs["preserve_thinking"].as_bool().unwrap_or(true),
        };
        prompt = match chat::render(&req) {
            Ok(p) => p,
            Err(e) => return Err(bad(&e)),
        };
    }
    let mut size: usize = 0;
    for part in prompt.iter() {
        size += part.text.len();
    }
    if size > MAX_PROMPT {
        return Err(bad(&format!("the prompt has {} bytes of text; at most {} are allowed", size, MAX_PROMPT)));
    }
    let request = GenerationRequest {
        id: format!("{}-{}-{}", prefix, now, serial),
        prompt: prompt,
        images: images,
        sampling: sampling,
        max_tokens: max_tokens,
        count_only: false,
    };
    let options = Options {
        api: api,
        stream: body["stream"].as_bool().unwrap_or(false),
        include_usage: body["stream_options"]["include_usage"].as_bool().unwrap_or(false),
        stops: stops,
        tools: tools,
        thinking_open: thinking_open,
    };
    Ok((request, options))
}

fn usage_json(api: Api, u: &Usage) -> Value {
    if api == Api::Messages {
        json!({"input_tokens": u.prompt_tokens - u.cached_tokens, "cache_read_input_tokens": u.cached_tokens, "output_tokens": u.completion_tokens})
    } else {
        json!({"prompt_tokens": u.prompt_tokens, "completion_tokens": u.completion_tokens,
            "total_tokens": u.prompt_tokens + u.completion_tokens,
            "prompt_tokens_details": {"cached_tokens": u.cached_tokens}})
    }
}

fn now_secs() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|t| t.as_secs() as i64).unwrap_or(0)
}

/// Writes the answer as it is generated (SSE) or collects it for one JSON body.
struct Writer {
    api: Api,
    stream: bool,
    id: String,
    model: String,
    created: i64,
    alive: bool,
    content: String,
    reasoning: String,
    calls: Vec<ToolCall>,
    /// Anthropic: the open content block's type ("" for none) and the next index.
    block: String,
    index: i64,
}

impl Writer {
    fn data(&mut self, s: &mut Client, v: &Value) {
        if self.alive {
            self.alive = send(s, &format!("data: {}\n\n", v.to_string()));
        }
    }

    fn event(&mut self, s: &mut Client, name: &str, v: &Value) {
        if self.alive {
            self.alive = send(s, &format!("event: {}\ndata: {}\n\n", name, v.to_string()));
        }
    }

    fn chat_chunk(&mut self, s: &mut Client, delta: Value, finish: Value) {
        let v = json!({"id": self.id, "object": "chat.completion.chunk", "created": self.created, "model": self.model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]});
        self.data(s, &v);
    }

    fn completion_chunk(&mut self, s: &mut Client, text: &str, finish: Value) {
        let v = json!({"id": self.id, "object": "text_completion", "created": self.created, "model": self.model,
            "choices": [{"index": 0, "text": text, "finish_reason": finish}]});
        self.data(s, &v);
    }

    fn open_block(&mut self, s: &mut Client, kind: &str, block: Value) {
        if self.block == kind && kind != "tool_use" {
            return;
        }
        self.close_block(s);
        let v = json!({"type": "content_block_start", "index": self.index, "content_block": block});
        self.event(s, "content_block_start", &v);
        self.block = kind.to_string();
    }

    fn close_block(&mut self, s: &mut Client) {
        if !self.block.is_empty() {
            let v = json!({"type": "content_block_stop", "index": self.index});
            self.event(s, "content_block_stop", &v);
            self.block = String::new();
            self.index += 1;
        }
    }

    fn block_delta(&mut self, s: &mut Client, delta: Value) {
        let v = json!({"type": "content_block_delta", "index": self.index, "delta": delta});
        self.event(s, "content_block_delta", &v);
    }

    fn start(&mut self, s: &mut Client) {
        if !self.stream {
            return;
        }
        s.keep_alive = false;
        let head = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n{}Connection: close\r\n\r\n",
            s.cors
        );
        self.alive = send(s, &head);
        if self.api == Api::Chat {
            self.chat_chunk(s, json!({"role": "assistant", "content": null}), json!(null));
        } else if self.api == Api::Messages {
            let v = json!({"type": "message_start", "message": {"id": self.id, "type": "message", "role": "assistant",
                "model": self.model, "content": [], "stop_reason": null, "stop_sequence": null,
                "usage": {"input_tokens": 0, "output_tokens": 0}}});
            self.event(s, "message_start", &v);
        }
    }

    /// Keeps the connection warm and notices a client that left.
    fn ping(&mut self, s: &mut Client) {
        if self.stream && self.alive {
            self.alive = send(s, ": ping\n\n");
        }
    }

    fn delta(&mut self, s: &mut Client, d: Delta) {
        match d {
            Delta::Content(t) => {
                if !self.stream {
                    self.content.push_str(&t);
                } else if self.api == Api::Chat {
                    self.chat_chunk(s, json!({"content": t}), json!(null));
                } else if self.api == Api::Completion {
                    self.completion_chunk(s, &t, json!(null));
                } else {
                    self.open_block(s, "text", json!({"type": "text", "text": ""}));
                    self.block_delta(s, json!({"type": "text_delta", "text": t}));
                }
            }
            Delta::Reasoning(t) => {
                if !self.stream {
                    self.reasoning.push_str(&t);
                } else if self.api == Api::Chat {
                    self.chat_chunk(s, json!({"reasoning_content": t}), json!(null));
                } else if self.api == Api::Messages {
                    self.open_block(s, "thinking", json!({"type": "thinking", "thinking": "", "signature": ""}));
                    self.block_delta(s, json!({"type": "thinking_delta", "thinking": t}));
                }
            }
            Delta::Tool(c) => {
                let index = self.calls.len() as i64;
                if self.stream && self.api == Api::Chat {
                    self.chat_chunk(s, json!({"tool_calls": [{"index": index, "id": c.id, "type": "function",
                        "function": {"name": c.name, "arguments": c.arguments}}]}), json!(null));
                } else if self.stream && self.api == Api::Messages {
                    self.open_block(s, "tool_use", json!({"type": "tool_use", "id": c.id, "name": c.name, "input": {}}));
                    self.block_delta(s, json!({"type": "input_json_delta", "partial_json": c.arguments}));
                }
                self.calls.push(c);
            }
        }
    }

    fn finish(&mut self, s: &mut Client, reason: &str, stop_sequence: &Option<String>, usage: &Usage, include_usage: bool) {
        let called = !self.calls.is_empty() && reason == "stop";
        let finish = if called { "tool_calls" } else { reason };
        let stop_reason = if called {
            "tool_use"
        } else if stop_sequence.is_some() {
            "stop_sequence"
        } else if reason == "length" {
            "max_tokens"
        } else {
            "end_turn"
        };
        let sequence = match stop_sequence {
            Some(q) => json!(q),
            None => json!(null),
        };
        if self.stream {
            if self.api == Api::Messages {
                self.close_block(s);
                let v = json!({"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": sequence},
                    "usage": usage_json(self.api, usage)});
                self.event(s, "message_delta", &v);
                self.event(s, "message_stop", &json!({"type": "message_stop"}));
                return;
            }
            if self.api == Api::Chat {
                self.chat_chunk(s, json!({}), json!(finish));
            } else {
                self.completion_chunk(s, "", json!(finish));
            }
            if include_usage {
                let object = if self.api == Api::Chat { "chat.completion.chunk" } else { "text_completion" };
                let v = json!({"id": self.id, "object": object, "created": self.created, "model": self.model,
                    "choices": [], "usage": usage_json(self.api, usage)});
                self.data(s, &v);
            }
            if self.alive {
                self.alive = send(s, "data: [DONE]\n\n");
            }
            return;
        }
        let body = if self.api == Api::Chat {
            let mut msg = json!({"role": "assistant", "content": self.content});
            if !self.reasoning.is_empty() {
                msg["reasoning_content"] = json!(self.reasoning);
            }
            if !self.calls.is_empty() {
                let calls = self.calls.iter()
                    .map(|c| json!({"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}))
                    .collect::<Vec<Value>>();
                msg["tool_calls"] = json!(calls);
            }
            json!({"id": self.id, "object": "chat.completion", "created": self.created, "model": self.model,
                "choices": [{"index": 0, "message": msg, "finish_reason": finish}], "usage": usage_json(self.api, usage)})
        } else if self.api == Api::Completion {
            json!({"id": self.id, "object": "text_completion", "created": self.created, "model": self.model,
                "choices": [{"index": 0, "text": self.content, "finish_reason": finish}], "usage": usage_json(self.api, usage)})
        } else {
            let mut blocks: Vec<Value> = Vec::new();
            if !self.reasoning.is_empty() {
                blocks.push(json!({"type": "thinking", "thinking": self.reasoning, "signature": ""}));
            }
            if !self.content.is_empty() {
                blocks.push(json!({"type": "text", "text": self.content}));
            }
            for c in self.calls.iter() {
                let input: Value = serde_json::from_str(&c.arguments).unwrap_or(json!({}));
                blocks.push(json!({"type": "tool_use", "id": c.id, "name": c.name, "input": input}));
            }
            json!({"id": self.id, "type": "message", "role": "assistant", "model": self.model, "content": blocks,
                "stop_reason": stop_reason, "stop_sequence": sequence, "usage": usage_json(self.api, usage)})
        };
        respond(s, 200, &body);
    }

    fn error(&mut self, s: &mut Client, status: i64, message: &str) {
        let body = error_body(self.api, status, message);
        if !self.stream {
            respond(s, status, &body);
        } else if self.api == Api::Messages {
            self.event(s, "error", &body);
        } else {
            self.data(s, &body);
        }
    }
}

fn generate(state: &State, s: &mut Client, api: Api, body: &Value) {
    if !state.ready.load(Ordering::SeqCst) {
        respond(s, 503, &error_body(api, 503, "the model is still loading"));
        return;
    }
    let (request, options) = match prepare(state, api, body) {
        Ok(p) => p,
        Err(e) => {
            respond(s, e.status, &error_body(api, e.status, &e.message));
            return;
        }
    };
    let id = request.id.clone();
    let cancel = Arc::new(AtomicBool::new(false));
    let (tx, rx) = mpsc::channel::<GenerationEvent>();
    let sent = {
        let jobs = state.jobs.lock().unwrap();
        jobs.send(Job { request: request, events: tx, cancel: cancel.clone() }).is_ok()
    };
    let mut w = Writer {
        api: api,
        stream: options.stream,
        id: id.clone(),
        model: state.cfg.served_model_names.first().cloned().unwrap_or("jet".to_string()),
        created: now_secs(),
        alive: true,
        content: String::new(),
        reasoning: String::new(),
        calls: Vec::new(),
        block: String::new(),
        index: 0,
    };
    if !sent {
        respond(s, 500, &error_body(api, 500, "the engine is not running"));
        return;
    }
    let mut parser = StreamParser::new(options.thinking_open, options.tools.clone(), &id);
    // Raw completions pass through untouched; only chat output is parsed.
    let parsed = api != Api::Completion;
    let mut stops = StopMatcher::new(options.stops.clone());
    let mut emitted: i64 = 0;
    // The response head waits for the first event (at most one ping interval), so that a request the
    // engine refuses gets its HTTP status even when it asked for a stream.
    let wait = if options.stream { Duration::from_secs(5) } else { CLIENT_CHECK };
    let mut checked = Instant::now();
    let mut first = Some(rx.recv_timeout(wait));
    if let Some(Ok(GenerationEvent::Error(e))) = &first {
        let status = engine_status(e);
        respond(s, status, &error_body(api, status, e));
        return;
    }
    w.start(s);
    loop {
        // A stream notices a client that left when it writes. A whole answer is only written at the end.
        if !options.stream && checked.elapsed() >= CLIENT_CHECK {
            checked = Instant::now();
            w.alive = !s.left();
        }
        if !w.alive {
            cancel.store(true, Ordering::SeqCst);
            s.keep_alive = false;
            return;
        }
        let next = match first.take() {
            Some(n) => n,
            None => rx.recv_timeout(wait),
        };
        match next {
            Ok(GenerationEvent::Text(t)) => {
                emitted += 1;
                let safe = stops.push(&t);
                if parsed {
                    for d in parser.push(&safe) {
                        w.delta(s, d);
                    }
                } else if !safe.is_empty() {
                    w.delta(s, Delta::Content(safe));
                }
                if stops.matched.is_some() {
                    cancel.store(true, Ordering::SeqCst);
                    break;
                }
            }
            Ok(GenerationEvent::Done(why, usage)) => {
                let rest = stops.finish();
                if parsed {
                    for d in parser.push(&rest) {
                        w.delta(s, d);
                    }
                    for d in parser.finish() {
                        w.delta(s, d);
                    }
                } else if !rest.is_empty() {
                    w.delta(s, Delta::Content(rest));
                }
                w.finish(s, &why, &None, &usage, options.include_usage);
                return;
            }
            Ok(GenerationEvent::Error(e)) => {
                w.error(s, engine_status(&e), &e);
                return;
            }
            Err(mpsc::RecvTimeoutError::Timeout) => w.ping(s),
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                w.error(s, 500, "the engine stopped without an answer");
                return;
            }
        }
    }
    // A stop sequence ended the answer: wait briefly for the engine's token counts.
    let mut usage = Usage { prompt_tokens: 0, completion_tokens: emitted, cached_tokens: 0 };
    loop {
        match rx.recv_timeout(Duration::from_secs(10)) {
            Ok(GenerationEvent::Text(_)) => {}
            Ok(GenerationEvent::Done(_, u)) => {
                usage = u;
                break;
            }
            Ok(GenerationEvent::Error(_)) => break,
            Err(_) => break,
        }
    }
    if parsed {
        for d in parser.finish() {
            w.delta(s, d);
        }
    }
    let matched = stops.matched.clone();
    w.finish(s, "stop", &matched, &usage, options.include_usage);
}

fn count_tokens(state: &State, s: &mut Client, api: Api, req: GenerationRequest) {
    if !state.ready.load(Ordering::SeqCst) {
        respond(s, 503, &error_body(api, 503, "the model is still loading"));
        return;
    }
    let (tx, rx) = mpsc::channel::<GenerationEvent>();
    let cancel = Arc::new(AtomicBool::new(false));
    let job = Job { request: req, events: tx, cancel: cancel.clone() };
    let sent = match state.jobs.lock() {
        Ok(guard) => guard.send(job).is_ok(),
        Err(_) => false,
    };
    if !sent {
        respond(s, 503, &error_body(api, 503, "the engine is not running"));
        return;
    }
    match rx.recv_timeout(Duration::from_secs(30)) {
        Ok(GenerationEvent::Done(_, usage)) => {
            if api == Api::Messages {
                respond(s, 200, &json!({"input_tokens": usage.prompt_tokens}));
            } else {
                respond(s, 200, &json!({"count": usage.prompt_tokens}));
            }
        }
        Ok(GenerationEvent::Error(e)) => {
            let status = engine_status(&e);
            respond(s, status, &error_body(api, status, &e));
        }
        _ => {
            cancel.store(true, Ordering::SeqCst);
            respond(s, 500, &error_body(api, 500, "token count failed"));
        }
    }
}

/// Answers a browser's CORS check. A `*` in the headers does not cover `Authorization`, so it is named.
fn preflight(s: &mut Client) {
    let conn = if s.keep_alive { "keep-alive" } else { "close" };
    let answer = format!(
        "HTTP/1.1 204 {}\r\n{}Access-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Authorization, *\r\nAccess-Control-Max-Age: 86400\r\nContent-Length: 0\r\nConnection: {}\r\n\r\n",
        reason(204),
        s.cors,
        conn
    );
    if !send(s, &answer) {
        s.keep_alive = false;
    }
}

fn route(state: &State, s: &mut Client, req: &HttpRequest, counted: &mut bool) {
    if req.method == "OPTIONS" {
        preflight(s);
        return;
    }
    let api = match req.path.as_str() {
        "/v1/chat/completions" | "/chat/completions" => Some(Api::Chat),
        "/v1/completions" | "/completions" => Some(Api::Completion),
        "/v1/messages" => Some(Api::Messages),
        _ => None,
    };
    if let Some(api) = api {
        if req.method != "POST" {
            respond(s, 405, &error_body(api, 405, "use POST"));
            return;
        }
        if !*counted {
            state.inflight.fetch_add(1, Ordering::SeqCst);
            *counted = true;
        }
        let text = String::from_utf8_lossy(&req.body).to_string();
        match serde_json::from_str::<Value>(&text) {
            Ok(body) => generate(state, s, api, &body),
            Err(e) => respond(s, 400, &error_body(api, 400, &format!("body is not JSON: {}", e))),
        }
        if *counted {
            state.inflight.fetch_sub(1, Ordering::SeqCst);
            *counted = false;
        }
        return;
    }
    if *counted {
        state.inflight.fetch_sub(1, Ordering::SeqCst);
        *counted = false;
    }
    match (req.method.as_str(), req.path.as_str()) {
        ("POST", "/v1/messages/count_tokens") => {
            let text = String::from_utf8_lossy(&req.body).to_string();
            let body = match serde_json::from_str::<Value>(&text) {
                Ok(v) => v,
                Err(e) => { respond(s, 400, &error_body(Api::Messages, 400, &format!("body is not JSON: {}", e))); return; }
            };
            match prepare(state, Api::Messages, &body) {
                Ok((mut gen_req, _)) => {
                    gen_req.count_only = true;
                    count_tokens(state, s, Api::Messages, gen_req);
                }
                Err(e) => respond(s, e.status, &error_body(Api::Messages, e.status, &e.message)),
            }
        }
        ("POST", "/tokenize") | ("POST", "/v1/tokenize") => {
            let text = String::from_utf8_lossy(&req.body).to_string();
            let body = match serde_json::from_str::<Value>(&text) {
                Ok(v) => v,
                Err(e) => { respond(s, 400, &error_body(Api::Chat, 400, &format!("body is not JSON: {}", e))); return; }
            };
            let content = match body["content"].as_str().or(body["text"].as_str()) {
                Some(t) => t.to_string(),
                None => { respond(s, 400, &error_body(Api::Chat, 400, "'content' must be text")); return; }
            };
            if content.len() > MAX_PROMPT {
                respond(s, 400, &error_body(Api::Chat, 400, "'content' is too large"));
                return;
            }
            let gen_req = GenerationRequest {
                id: format!("tok-{}", state.serial.fetch_add(1, Ordering::SeqCst)),
                prompt: vec![Segment { text: content, special: true }],
                images: Vec::new(),
                sampling: SamplingParams::default(),
                max_tokens: 0,
                count_only: true,
            };
            count_tokens(state, s, Api::Chat, gen_req);
        }
        ("GET", "/health") | ("GET", "/v1/health") => {
            if state.ready.load(Ordering::SeqCst) {
                respond(s, 200, &json!({"status": "ok"}));
            } else {
                respond(s, 503, &error_body(Api::Chat, 503, "loading model"));
            }
        }
        ("GET", "/v1/models") | ("GET", "/models") => {
            let data = state.cfg.served_model_names.iter()
                .map(|n| json!({"id": n, "object": "model", "created": state.started, "owned_by": "jet", "meta": {"n_ctx": state.cfg.max_ctx}}))
                .collect::<Vec<Value>>();
            respond(s, 200, &json!({"object": "list", "data": data}));
        }
        _ => respond(s, 404, &error_body(Api::Chat, 404, "no such endpoint")),
    }
}

fn handle(state: &State, mut s: Client) {
    // Without this, Nagle's algorithm holds back small SSE token writes.
    if let Err(e) = s.tcp.set_nodelay(true) {
        eprintln!("jet: cannot set TCP_NODELAY: {}", e);
    }
    let _ = s.tcp.set_write_timeout(Some(Duration::from_secs(60)));
    let mut handled: usize = 0;
    let mut counted = true;
    loop {
        let timeout = if handled == 0 { Duration::from_secs(60) } else { Duration::from_secs(30) };
        let _ = s.tcp.set_read_timeout(Some(timeout));
        match read_request(&mut s, handled > 0) {
            Ok(Some(req)) => {
                if handled + 1 >= 256 {
                    s.keep_alive = false;
                }
                route(state, &mut s, &req, &mut counted);
                if counted {
                    state.inflight.fetch_sub(1, Ordering::SeqCst);
                    counted = false;
                }
                handled += 1;
                if !s.keep_alive {
                    break;
                }
            }
            Ok(None) => break,
            Err(e) => {
                s.keep_alive = false;
                respond(&mut s, e.status, &error_body(Api::Chat, e.status, &e.message));
                break;
            }
        }
    }
    if counted {
        state.inflight.fetch_sub(1, Ordering::SeqCst);
    }
}

pub fn bind(cfg: &JetConfig) -> Result<TcpListener, String> {
    let at = if cfg.host.contains(':') {
        format!("[{}]:{}", cfg.host, cfg.port)
    } else {
        format!("{}:{}", cfg.host, cfg.port)
    };
    match TcpListener::bind(at.as_str()) {
        Ok(l) => Ok(l),
        Err(e) => Err(format!("cannot listen on {}: {}", at, e)),
    }
}

/// Accepts connections for ever, one thread each. `ready` is raised by the engine once the model is loaded.
pub fn serve(listener: TcpListener, cfg: JetConfig, jobs: mpsc::Sender<Job>, ready: Arc<AtomicBool>) -> Result<(), String> {
    serve_with_active(listener, cfg, jobs, ready, Arc::new(AtomicI64::new(0)))
}

pub fn serve_with_active(listener: TcpListener, cfg: JetConfig, jobs: mpsc::Sender<Job>, ready: Arc<AtomicBool>, active: Arc<AtomicI64>) -> Result<(), String> {
    let state = Arc::new(State {
        cfg: cfg,
        jobs: Mutex::new(jobs),
        ready: ready,
        serial: AtomicI64::new(1),
        active: AtomicI64::new(0),
        inflight: active,
        started: now_secs(),
    });
    for conn in listener.incoming() {
        let mut s = match conn {
            Ok(tcp) => Client { tcp: tcp, cors: cors_for(""), keep_alive: false, buf: Vec::new() },
            Err(e) => {
                eprintln!("jet: accept failed: {}", e);
                std::thread::sleep(Duration::from_millis(50));
                continue;
            }
        };
        if state.active.fetch_add(1, Ordering::SeqCst) >= MAX_CONNECTIONS {
            state.active.fetch_sub(1, Ordering::SeqCst);
            respond(&mut s, 503, &error_body(Api::Chat, 503, "too many connections"));
            continue;
        }
        state.inflight.fetch_add(1, Ordering::SeqCst);
        let shared = state.clone();
        let _worker = std::thread::spawn(move || {
            handle(&shared, s);
            shared.active.fetch_sub(1, Ordering::SeqCst);
        });
    }
    Ok(())
}
