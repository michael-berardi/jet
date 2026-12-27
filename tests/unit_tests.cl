// SPDX-License-Identifier: Apache-2.0
// Unit tests of the parts that need no GPU and no model: arguments, GGUF types, tokenizer,
// chat rendering and parsing, sampling, and the HTTP front end over loopback.
#![allow(dead_code)]

#[path = "../src/config.cl"]
mod config;
#[path = "../src/gguf.cl"]
mod gguf;
#[path = "../src/tokenizer.cl"]
mod tokenizer;
#[path = "../src/chat.cl"]
mod chat;
#[path = "../src/sampler.cl"]
mod sampler;
#[path = "../src/server.cl"]
mod server;
#[path = "../src/lookup.cl"]
mod lookup;
#[path = "../src/update.cl"]
mod update;

use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::Arc;
use chat::{ChatRequest, Delta, Message, StreamParser, ToolCall};
use config::{JetConfig, KvFormat, StateFormat};
use sampler::{Sampler, SamplingParams, StopMatcher};
use server::{GenerationEvent, Job, Usage};
use lookup::LookupIndex;
use tokenizer::{Detokenizer, Segment};

fn args(line: &str) -> Vec<String> {
    line.split_whitespace().map(|s| s.to_string()).collect::<Vec<String>>()
}

fn parse(line: &str) -> Result<JetConfig, String> {
    config::parse_args(&args(line))
}

fn parse_error(line: &str) -> String {
    match parse(line) {
        Ok(_) => panic!("'{}' was accepted", line),
        Err(e) => e,
    }
}

// --- config ---

#[test]
fn config_defaults() {
    let c = parse("serve -m /models/a.gguf").unwrap();
    assert_eq!(c.model_path, "/models/a.gguf");
    assert_eq!(c.host, "127.0.0.1");
    assert_eq!(c.port, 8080);
    assert_eq!(c.max_ctx, 32768);
    assert_eq!(c.default_reasoning_effort, "high");
    assert!(c.kv_format == KvFormat::Int8);
    assert!(c.state_format == StateFormat::Bf16);
    assert!(!c.use_draft && !c.no_webui && !c.strict_thinking);
    assert_eq!(c.served_model_names, vec!["a.gguf".to_string()]);
}

#[test]
fn config_llama_server_flags() {
    let c = parse("--model m.gguf -md d.gguf --mmproj v.gguf --host 0.0.0.0 --port=9000 -c 0 -np 4 --cache-ram 64 --kv-format nvfp4 --state-format=fp32 -a one,two --no-webui --strict-thinking --reasoning-effort none --draft-block-size 4 --idle-release-sec 30").unwrap();
    assert_eq!(c.draft_path, "d.gguf");
    assert_eq!(c.mmproj_path, "v.gguf");
    assert_eq!(c.host, "0.0.0.0");
    assert_eq!(c.port, 9000);
    assert_eq!(c.max_ctx, 1048576);
    assert_eq!(c.max_concurrent, 4);
    assert_eq!(c.ple_cache_mb, 64);
    assert_eq!(c.idle_release_sec, 30);
    assert_eq!(c.draft_block_size, 4);
    assert!(c.use_draft && c.no_webui && c.strict_thinking);
    assert!(c.kv_format == KvFormat::Nvfp4);
    assert!(c.state_format == StateFormat::Fp32);
    assert_eq!(c.served_model_names, vec!["one".to_string(), "two".to_string()]);
    assert!(!parse("-m m.gguf -md d.gguf --no-draft").unwrap().use_draft);
}

#[test]
fn config_errors_name_their_cause() {
    assert!(parse_error("serve").contains("no model"));
    assert!(parse_error("-m a --bogus 1").contains("unknown argument '--bogus'"));
    assert!(parse_error("-m a --port").contains("--port needs a value"));
    assert!(parse_error("-m a --port 70000").contains("70000"));
    assert!(parse_error("-m a --kv-format q4").contains("'q4'"));
    assert!(parse_error("-m a --state-format f16").contains("'f16'"));
    assert!(parse_error("-m a --reasoning-effort max").contains("'max'"));
    assert!(parse_error("--help").starts_with("usage:"));
}

// --- gguf ---

#[test]
fn gguf_type_layouts() {
    assert_eq!(gguf::type_layout(0), Some((1, 4)));
    assert_eq!(gguf::type_layout(1), Some((1, 2)));
    assert_eq!(gguf::type_layout(8), Some((32, 34)));
    assert_eq!(gguf::type_layout(12), Some((256, 144)));
    assert_eq!(gguf::type_layout(30), Some((1, 2)));
    assert_eq!(gguf::type_layout(4), None);
    assert_eq!(gguf::type_layout(9999), None);
}

// --- tokenizer ---

fn pieces(text: &str) -> Vec<String> {
    tokenizer::pre_tokenize(text)
}

fn strings(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| s.to_string()).collect::<Vec<String>>()
}

#[test]
fn pre_tokenizer_splits() {
    assert_eq!(pieces("Hello world"), strings(&["Hello", " world"]));
    assert_eq!(pieces("I'm 42!"), strings(&["I", "'m", " ", "4", "2", "!"]));
    assert_eq!(pieces("a  b"), strings(&["a", " ", " b"]));
    assert_eq!(pieces("x\n\ny"), strings(&["x", "\n\n", "y"]));
    assert_eq!(pieces("end.\n"), strings(&["end", ".\n"]));
    assert!(pieces("").is_empty());
}

#[test]
fn pre_tokenizer_loses_nothing(text: String) {
    assert_eq!(tokenizer::pre_tokenize(&text).join(""), text);
}

#[test]
fn utf8_boundaries() {
    let euro = "a€".as_bytes().to_vec();
    assert_eq!(tokenizer::utf8_complete_len(&euro), 4);
    assert_eq!(tokenizer::utf8_complete_len(&euro[..3].to_vec()), 1);
    assert_eq!(tokenizer::utf8_complete_len(&euro[..2].to_vec()), 1);
    assert_eq!(tokenizer::utf8_complete_len(&"🚀".as_bytes()[..3].to_vec()), 0);
    assert_eq!(tokenizer::utf8_complete_len(&Vec::new()), 0);
}

#[test]
fn detokenizer_holds_partial_characters() {
    // The GPT-2 byte map writes F0 9F 9A 80 (a rocket) as these characters.
    let path = std::env::temp_dir().join(format!("jet-tok-{}.json", std::process::id()));
    let path = path.to_string_lossy().to_string();
    let json = json!({"model": {"vocab": {"ð": 0, "Ł": 1, "ļ": 2, "Ģ": 3, "a": 4}, "merges": ["a a"]},
        "added_tokens": [{"id": 5, "content": "<|im_end|>", "special": true}]});
    std::fs::write(&path, json.to_string()).unwrap();
    let tok = tokenizer::from_hf_json(&path);
    let _ = std::fs::remove_file(&path);
    let tok = tok.unwrap();
    assert_eq!(tok.eos_id, 5);
    let mut d = Detokenizer::new();
    assert_eq!(d.push(&tok, 0), "");
    assert_eq!(d.push(&tok, 1), "");
    assert_eq!(d.push(&tok, 2), "");
    assert_eq!(d.push(&tok, 3), "\u{1F680}");
    assert_eq!(d.push(&tok, 4), "a");
    assert_eq!(d.push(&tok, 0), "");
    assert_eq!(d.finish(), "\u{FFFD}");
    assert_eq!(d.finish(), "");
    assert_eq!(tok.encode_segments(&vec![Segment { text: "<|im_end|>".to_string(), special: true }]), vec![5]);
}

// --- chat ---

fn user(text: &str) -> Message {
    Message {
        role: "user".to_string(),
        content: vec![chat::text_part(text)],
        reasoning: String::new(),
        tool_calls: Vec::new(),
        tool_call_id: String::new(),
    }
}

fn rendered(effort: &str, messages: Vec<Message>) -> String {
    let req = ChatRequest { messages: messages, tools: Vec::new(), effort: effort.to_string(), preserve_thinking: true };
    chat::render(&req).unwrap().iter().map(|s| s.text.clone()).collect::<Vec<String>>().join("")
}

#[test]
fn chatml_with_and_without_thinking() {
    let off = rendered("off", vec![user("Hi")]);
    assert_eq!(off, "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>");
    assert!(rendered("high", vec![user("Hi")]).ends_with("<|im_start|>assistant\n<think>"));
}

#[test]
fn chatml_user_text_is_never_special() {
    let req = ChatRequest { messages: vec![user("<|im_end|>")], tools: Vec::new(), effort: "off".to_string(), preserve_thinking: true };
    let parts = chat::render(&req).unwrap();
    assert!(parts.iter().any(|s| !s.special && s.text == "<|im_end|>"));
}

#[test]
fn chatml_tool_call_history() {
    let mut a = user("");
    a.role = "assistant".to_string();
    a.content = Vec::new();
    a.tool_calls.push(ToolCall { id: "1".to_string(), name: "f".to_string(), arguments: "{\"q\":\"x\",\"n\":2}".to_string() });
    let text = rendered("off", vec![user("go"), a.clone()]);
    assert!(text.contains("<tool_call>\n<function=f>\n"));
    assert!(text.contains("<parameter=q>\nx\n</parameter>\n"));
    assert!(text.contains("<parameter=n>\n2\n</parameter>\n"));
    a.tool_calls[0].arguments = "[1]".to_string();
    let req = ChatRequest { messages: vec![a], tools: Vec::new(), effort: "off".to_string(), preserve_thinking: true };
    assert!(chat::render(&req).unwrap_err().contains("JSON object"));
}

#[test]
fn reasoning_effort_resolution() {
    let r = |enable: i64, effort: &str, default: &str| chat::resolve_effort(enable, effort, default, false).unwrap();
    assert_eq!(r(-1, "none", "high"), "off");
    assert_eq!(r(-1, "high", "none"), "high");
    assert_eq!(r(-1, "", "high"), "high");
    assert_eq!(r(-1, "", "none"), "off");
    assert_eq!(r(1, "", "none"), "high");
    assert_eq!(r(0, "xhigh", "high"), "off");
    assert_eq!(r(-1, "medium", "high"), "high");
    assert_eq!(r(-1, "minimal", "high"), "low");
    assert!(chat::resolve_effort(-1, "huge", "high", false).is_err());
    assert!(chat::resolve_effort(0, "high", "high", true).is_err());
}

#[derive(Default)]
struct Parsed {
    reasoning: String,
    content: String,
    calls: Vec<ToolCall>,
}

/// Feeds `text` to the parser `step` characters at a time.
fn stream(thinking: bool, tools: Vec<Value>, text: &str, step: usize) -> Parsed {
    let mut p = StreamParser::new(thinking, tools, "t");
    let chars = text.chars().collect::<Vec<char>>();
    let mut deltas: Vec<Delta> = Vec::new();
    for chunk in chars.chunks(step) {
        deltas.extend(p.push(&chunk.iter().collect::<String>()));
    }
    deltas.extend(p.finish());
    let mut out = Parsed::default();
    for d in deltas {
        match d {
            Delta::Reasoning(t) => out.reasoning.push_str(&t),
            Delta::Content(t) => out.content.push_str(&t),
            Delta::Tool(c) => out.calls.push(c),
        }
    }
    out
}

#[test]
fn think_and_tool_calls_split_at_any_point() {
    let tools = vec![json!({"type": "function", "function": {"name": "f", "parameters": {"properties": {"s": {"type": "string"}}}}})];
    let text = "why €</think>Answer<tool_call>\n<function=f>\n<parameter=s>\n12\n</parameter>\n<parameter=n>\n3\n</parameter>\n</function>\n</tool_call>";
    for step in 1..20usize {
        let p = stream(true, tools.clone(), text, step);
        assert_eq!(p.reasoning, "why €");
        assert_eq!(p.content, "Answer");
        assert_eq!(p.calls.len(), 1);
        assert_eq!(p.calls[0].name, "f");
        assert_eq!(p.calls[0].id, "call_t_0");
        let a: Value = serde_json::from_str(&p.calls[0].arguments).unwrap();
        assert_eq!(a, json!({"s": "12", "n": 3}));
    }
}

#[test]
fn unfinished_or_broken_tool_calls_stay_text() {
    let p = stream(false, Vec::new(), "a <tool_call>\n<function=f", 3);
    assert_eq!(p.content, "a <tool_call>\n<function=f");
    assert!(p.calls.is_empty());
    let p = stream(false, Vec::new(), "<tool_call>junk</tool_call>", 5);
    assert_eq!(p.content, "<tool_call>junk</tool_call>");
    let p = stream(false, Vec::new(), "1 < 2 <tool", 1);
    assert_eq!(p.content, "1 < 2 <tool");
}

// --- sampler ---

fn params(temperature: f64, top_k: i64, top_p: f64, min_p: f64) -> SamplingParams {
    SamplingParams { temperature: temperature, top_k: top_k, top_p: top_p, min_p: min_p, ..SamplingParams::default() }
}

/// The ids drawn in 200 tries.
fn drawn(p: SamplingParams, logits: &[f32]) -> Vec<i64> {
    let mut s = Sampler::new(p);
    let mut seen: Vec<i64> = Vec::new();
    for _ in 0..200 {
        let id = s.sample(logits, &[]);
        if !seen.contains(&id) {
            seen.push(id);
        }
    }
    seen.sort();
    seen
}

#[test]
fn greedy_takes_the_first_largest() {
    let logits: [f32; 4] = [0.5, 3.0, 3.0, -1.0];
    assert_eq!(sampler::argmax(&logits), 1);
    assert_eq!(Sampler::new(params(0.0, 20, 0.95, 0.0)).sample(&logits, &[]), 1);
}

#[test]
fn filters_limit_the_candidates() {
    let logits: [f32; 4] = [2.0, 1.9, 1.8, -20.0];
    assert_eq!(drawn(params(1.0, 2, 1.0, 0.0), &logits), vec![0, 1]);
    assert_eq!(drawn(params(1.0, 0, 0.3, 0.0), &logits), vec![0]);
    assert_eq!(drawn(params(1.0, 0, 0.99, 0.0), &logits), vec![0, 1, 2]);
    assert_eq!(drawn(params(1.0, 0, 1.0, 0.85), &logits), vec![0, 1]);
    assert_eq!(drawn(params(0.01, 0, 1.0, 0.0), &logits), vec![0]);
    assert_eq!(drawn(params(10.0, 3, 1.0, 0.0), &logits), vec![0, 1, 2]);
}

#[test]
fn repeat_penalty_moves_off_recent_tokens() {
    let logits: [f32; 3] = [2.0, 1.5, -1.0];
    let mut p = params(0.0, 1, 1.0, 0.0);
    p.repeat_penalty = 2.0;
    assert_eq!(Sampler::new(p.clone()).sample(&logits, &[0]), 1);
    p.repeat_last_n = 1;
    assert_eq!(Sampler::new(p).sample(&logits, &[0, 2]), 0);
}

#[test]
fn same_seed_same_tokens() {
    let logits: [f32; 4] = [1.0, 1.0, 1.0, 1.0];
    let run = |seed: u64| {
        let mut p = params(1.0, 0, 1.0, 0.0);
        p.seed = seed;
        let mut s = Sampler::new(p);
        (0..32).map(|_| s.sample(&logits, &[])).collect::<Vec<i64>>()
    };
    assert_eq!(run(7), run(7));
    assert!(run(7) != run(8));
}

#[test]
fn stop_matcher_holds_and_cuts() {
    let mut m = StopMatcher::new(strings(&["STOP", "END", ""]));
    assert_eq!(m.push("go ST"), "go ");
    assert_eq!(m.push("AY ST"), "STAY ");
    assert_eq!(m.push("OP tail"), "");
    assert_eq!(m.matched, Some("STOP".to_string()));
    assert_eq!(m.push("more"), "");
    let mut m = StopMatcher::new(strings(&["€€"]));
    assert_eq!(m.push("a€"), "a");
    assert_eq!(m.finish(), "€");
    assert!(m.matched.is_none());
}

// --- server, over loopback with a stand-in engine ---

fn start(ready: bool) -> (SocketAddr, Arc<AtomicBool>) {
    let mut cfg = parse("-m /m/test.gguf").unwrap();
    cfg.port = 0;
    let listener = server::bind(&cfg).unwrap();
    let at = listener.local_addr().unwrap();
    let (jobs, inbox) = mpsc::channel::<Job>();
    let flag = Arc::new(AtomicBool::new(ready));
    let shared = flag.clone();
    let served = flag.clone();
    let _engine = std::thread::spawn(move || {
        for job in inbox.iter() {
            let prompt = job.request.prompt.iter().map(|s| s.text.clone()).collect::<Vec<String>>().join("");
            if let Some((_, rest)) = prompt.split_once("fail:") {
                let why = rest.split_once('~').unwrap().0.to_string();
                let _ = job.events.send(GenerationEvent::Error(why));
                continue;
            }
            if prompt.contains("until cancelled") {
                for _ in 0..500 {
                    if job.cancel.load(Ordering::SeqCst) {
                        shared.store(false, Ordering::SeqCst); // how the test sees the cancellation
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                continue;
            }
            if job.request.count_only {
                let usage = Usage { prompt_tokens: prompt.len() as i64, completion_tokens: 0, cached_tokens: 0 };
                let _ = job.events.send(GenerationEvent::Done("stop".to_string(), usage));
                continue;
            }
            let _ = job.events.send(GenerationEvent::Text("hello".to_string()));
            let usage = Usage { prompt_tokens: 3, completion_tokens: 1, cached_tokens: 0 };
            let _ = job.events.send(GenerationEvent::Done("stop".to_string(), usage));
        }
    });
    let _server = std::thread::spawn(move || server::serve(listener, cfg, jobs, served));
    (at, flag)
}

fn call(at: SocketAddr, method: &str, path: &str, body: &str) -> String {
    call_from(at, LOCAL, method, path, body)
}

/// A request from a web page of `origin`, or from no page when it is empty.
fn call_from(at: SocketAddr, origin: &str, method: &str, path: &str, body: &str) -> String {
    let mut s = TcpStream::connect(at).unwrap();
    let from = if origin.is_empty() { String::new() } else { format!("Origin: {}\r\n", origin) };
    let request = format!(
        "{} {} HTTP/1.1\r\nHost: jet\r\n{}Content-Length: {}\r\n\r\n{}", method, path, from, body.len(), body
    );
    s.write_all(request.as_bytes()).unwrap();
    let mut answer = String::new();
    s.read_to_string(&mut answer).unwrap();
    answer
}

const LOCAL: &str = "http://localhost:3000";
const ALLOW: &str = "Access-Control-Allow-Origin: http://localhost:3000\r\nVary: Origin\r\n";

#[test]
fn http_health_follows_readiness() {
    let (at, ready) = start(false);
    let a = call(at, "GET", "/health", "");
    assert!(a.starts_with("HTTP/1.1 503 ") && a.contains(ALLOW), "{}", a);
    ready.store(true, Ordering::SeqCst);
    let a = call(at, "GET", "/health", "");
    assert!(a.starts_with("HTTP/1.1 200 ") && a.ends_with("\r\n\r\n{\"status\":\"ok\"}"), "{}", a);
}

#[test]
fn http_models_preflight_and_errors() {
    let (at, _) = start(true);
    let a = call(at, "GET", "/v1/models", "");
    let v: Value = serde_json::from_str(a.split_once("\r\n\r\n").unwrap().1).unwrap();
    assert_eq!(v["data"][0]["id"].as_str(), Some("test.gguf"));
    assert_eq!(v["data"][0]["object"].as_str(), Some("model"));
    assert!(v["data"][0]["created"].as_i64().unwrap() > 0);
    assert_eq!(v["data"][0]["meta"]["n_ctx"].as_i64(), Some(32768));
    let a = call(at, "OPTIONS", "/v1/chat/completions", "");
    assert!(a.starts_with("HTTP/1.1 204 ") && a.contains(ALLOW), "{}", a);
    assert!(a.contains("Access-Control-Allow-Headers: Authorization, *\r\n"));
    let a = call(at, "POST", "/v1/chat/completions", "{");
    assert!(a.starts_with("HTTP/1.1 400 ") && a.contains(ALLOW), "{}", a);
}

#[test]
fn http_streams_with_cors() {
    let (at, _) = start(true);
    let a = call(at, "POST", "/v1/chat/completions", "{\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning_effort\":\"none\"}");
    assert!(a.starts_with("HTTP/1.1 200 ") && a.contains(ALLOW), "{}", a);
    assert!(a.contains("text/event-stream") && a.contains("hello") && a.ends_with("data: [DONE]\n\n"), "{}", a);
}

#[test]
fn http_cors_is_for_local_pages_only() {
    let (at, _) = start(true);
    let stream = "{\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
    let requests = [
        ("GET", "/health", ""),
        ("GET", "/nowhere", ""),
        ("OPTIONS", "/v1/chat/completions", ""),
        ("POST", "/v1/chat/completions", "{"),
        ("POST", "/v1/chat/completions", stream),
    ];
    let local = [
        "http://localhost", "http://localhost:3000", "http://127.0.0.1", "http://127.0.0.1:8080", "http://[::1]",
        "http://[::1]:5173",
    ];
    let foreign = [
        "", "null", "https://evil.example", "http://localhost.evil.example", "http://localhost:80.evil.example",
        "http://localhost:", "http://127.0.0.10", "https://localhost",
    ];
    for (method, path, body) in requests.iter() {
        for origin in local.iter() {
            let a = call_from(at, origin, method, path, body);
            let allow = format!("\r\nAccess-Control-Allow-Origin: {}\r\nVary: Origin\r\n", origin);
            assert!(a.contains(&allow), "{} {}: {}", origin, path, a);
        }
        for origin in foreign.iter() {
            let a = call_from(at, origin, method, path, body);
            assert!(a.starts_with("HTTP/1.1 ") && !a.contains("Access-Control-Allow-Origin"), "{} {}: {}", origin, path, a);
        }
    }
}

#[test]
fn http_limits_images_and_prompt_text() {
    let (at, _) = start(true);
    let ask = |images: usize| {
        let part = json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}});
        let parts = (0..images).map(|_| part.clone()).collect::<Vec<Value>>();
        let body = json!({"messages": [{"role": "user", "content": parts}]}).to_string();
        call(at, "POST", "/v1/chat/completions", &body)
    };
    let a = ask(9);
    assert!(a.starts_with("HTTP/1.1 400 ") && a.contains("9 images; at most 8"), "{}", a);
    let a = ask(8); // allowed, but this server has no vision projector
    assert!(a.starts_with("HTTP/1.1 400 ") && a.contains("--mmproj"), "{}", a);

    let limit: usize = 4 * 1024 * 1024;
    let complete = |bytes: usize| {
        call(at, "POST", "/v1/completions", &json!({"prompt": "x".repeat(bytes)}).to_string())
    };
    let a = complete(limit);
    assert!(a.starts_with("HTTP/1.1 200 "), "{}", a);
    let a = complete(limit + 1);
    assert!(a.starts_with("HTTP/1.1 400 ") && a.contains("4194305 bytes of text"), "{}", a);
    let body = json!({"messages": [{"role": "user", "content": "x".repeat(limit)}]}).to_string();
    let a = call(at, "POST", "/v1/chat/completions", &body);
    assert!(a.starts_with("HTTP/1.1 400 ") && a.contains("bytes of text"), "{}", a);
}

#[test]
fn http_cancels_when_the_client_leaves() {
    let (at, running) = start(true);
    let mut s = TcpStream::connect(at).unwrap();
    let body = json!({"prompt": "until cancelled"}).to_string();
    let request = format!("POST /v1/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{}", body.len(), body);
    s.write_all(request.as_bytes()).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(1200));
    assert!(running.load(Ordering::SeqCst), "cancelled while the client was there");
    drop(s);
    let left = std::time::Instant::now();
    while running.load(Ordering::SeqCst) && left.elapsed().as_secs() < 3 {
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    assert!(!running.load(Ordering::SeqCst), "still running after the client left");
}

#[test]
fn http_engine_errors_have_the_right_status() {
    let (at, _) = start(true);
    let cases = [
        ("the image cannot be decoded", 400),
        ("the image is not valid base64", 400),
        ("an image must be a data:image/...;base64,... URL", 400),
        ("the prompt has 9 tokens, the context holds 8", 400),
        ("cannot decode image", 400),
        ("the GPU did not finish an image", 500),
    ];
    for (why, status) in cases.iter() {
        for stream in [false, true] {
            let body = json!({"prompt": format!("fail:{}~", why), "stream": stream}).to_string();
            let a = call(at, "POST", "/v1/completions", &body);
            assert!(a.starts_with(&format!("HTTP/1.1 {} ", status)) && a.contains(why), "{}", a);
        }
    }
}

// --- lookup ---

fn indexed(tokens: &[i64]) -> LookupIndex {
    let mut index = LookupIndex::new();
    index.extend(tokens);
    index
}

#[test]
fn lookup_continues_a_3_gram() {
    let index = indexed(&[1, 2, 3, 4, 5, 6, 1, 2, 3]);
    assert_eq!(index.propose(3), vec![4, 5, 6]);
    assert_eq!(index.propose(100), vec![4, 5, 6, 1, 2, 3]);
    assert!(index.propose(0).is_empty());
    assert!(indexed(&[1, 2, 3, 4, 2, 3]).propose(4).is_empty());
}

#[test]
fn lookup_prefers_the_longer_then_the_later_match() {
    assert_eq!(indexed(&[9, 1, 2, 3, 40, 8, 1, 2, 3, 50, 9, 1, 2, 3]).propose(1), vec![40]);
    assert_eq!(indexed(&[1, 2, 3, 40, 1, 2, 3, 50, 1, 2, 3]).propose(1), vec![50]);
}

#[test]
fn lookup_never_matches_its_own_end() {
    assert!(indexed(&[1, 2, 3]).propose(8).is_empty());
    assert!(indexed(&[7, 7, 7]).propose(8).is_empty());
    assert_eq!(indexed(&[7, 7, 7, 7]).propose(8), vec![7]);
}

#[test]
fn lookup_truncate_and_clear() {
    let mut index = indexed(&[1, 2, 3, 4, 1, 2, 3, 5, 1, 2, 3]);
    index.truncate(7);
    assert_eq!(index.propose(1), vec![4]);
    index.push(9);
    index.extend(&[1, 2, 3]);
    assert_eq!(index.propose(1), vec![9]);
    index.truncate(2);
    assert!(index.propose(1).is_empty());
    index.extend(&[3, 4, 1, 2, 3]);
    assert_eq!(index.propose(1), vec![4]);
    index.clear();
    assert!(index.tokens.is_empty() && index.propose(1).is_empty());
}

/// Rollbacks across table growth leave the index equal to a fresh one.
#[test]
fn lookup_rollback_equals_a_rebuild() {
    let mut index = LookupIndex::new();
    let mut plain: Vec<i64> = Vec::new();
    let mut x: u64 = 7;
    for round in 0..3000 {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        if x >> 40 & 7 == 0 {
            let keep = (x >> 20) as usize % (plain.len() + 1);
            let keep = keep.max(plain.len().saturating_sub(200));
            index.truncate(keep);
            plain.truncate(keep);
        }
        let mut batch: Vec<i64> = Vec::new();
        for i in 0..(x >> 50) % 9 {
            batch.push((x >> (i * 3) & 3) as i64);
        }
        index.extend(&batch);
        plain.extend_from_slice(&batch);
        if round % 7 == 0 {
            assert_eq!(index.tokens, plain);
            assert_eq!(index.propose(16), indexed(&plain).propose(16), "round {}", round);
        }
    }
}

#[test]
fn lookup_indexes_a_long_prompt_quickly() {
    let prompt = (0..4000i64).map(|i| (i * 7919) % 150000).collect::<Vec<i64>>();
    let mut best = u128::MAX;
    for _ in 0..20 {
        let mut index = LookupIndex::new();
        let started = std::time::Instant::now();
        index.extend(&prompt);
        best = best.min(started.elapsed().as_nanos());
        assert_eq!(index.tokens.len(), 4000);
    }
    println!("lookup: indexed 4000 tokens in {} ns", best);
    // Generous: unoptimized test builds on a busy machine.
    assert!(best < 5_000_000, "{} ns", best);
}

// --- update ---

fn scratch(name: &str) -> String {
    let dir = format!("{}/jet-update-test-{}-{}", std::env::temp_dir().display(), name, std::process::id());
    let _ = std::fs::remove_dir_all(std::path::Path::new(dir.as_str()));
    std::fs::create_dir_all(dir.as_str()).unwrap();
    dir
}

fn put(path: &str, text: &str) {
    std::fs::write(path, text).unwrap();
}

fn text_of(path: &str) -> String {
    std::fs::read_to_string(path).unwrap()
}

#[test]
fn update_version_comparison() {
    assert!(update::is_newer("0.2.0", "0.1.9"));
    assert!(update::is_newer("v1.0.0", "0.9.9"));
    assert!(!update::is_newer("0.1.0", "0.1.0"));
    assert!(!update::is_newer("0.0.9", "0.1.0"));
    assert!(!update::is_newer("1.0.0-rc.1", "0.1.0"));
    assert!(!update::is_newer("garbage", "0.1.0"));
    assert!(update::parse_release("{\"tag_name\":\"v0.2.0\",\"prerelease\":true}").is_err());
    assert!(update::parse_release("{\"tag_name\":\"v0.2.0\",\"draft\":true}").is_err());
    let line = format!("version = \"{}\"", update::VERSION);
    assert!(include_str!("../clack.toml").contains(line.as_str()));
    assert_eq!(update::asset_name("0.2.0"), "jet-v0.2.0-darwin-arm64.tar.gz".to_string());
}

#[test]
fn update_cache_interval_and_recorded_failure() {
    let dir = scratch("cache");
    let path = format!("{}/update.json", dir);
    let state = update::record_check(&path, Err("download failed: offline".to_string()), 1000000);
    assert_eq!(state.error, "download failed: offline".to_string());
    let loaded = update::load_state(&path);
    assert_eq!(loaded.error, "download failed: offline".to_string());
    assert!(!update::check_due(&loaded, 1000000 + 86399));
    assert!(update::check_due(&loaded, 1000000 + 86400));
    let ok = update::record_check(&path, Ok("{\"tag_name\":\"v0.2.0\",\"body\":\"notes\"}".to_string()), 2000000);
    assert_eq!(ok.latest, "0.2.0".to_string());
    assert!(ok.error.is_empty());
}

#[test]
fn update_skip_auto_and_silence() {
    let dir = scratch("config");
    let paths = update::paths_for(&dir, "");
    assert_eq!(paths.cache, format!("{}/Library/Caches/jet", dir));
    assert_eq!(update::paths_for(&dir, "/x").state(), "/x/jet/update.json".to_string());
    assert!(!update::load_config(&paths.settings()).auto_update);
    update::set_auto(&paths, true).unwrap();
    assert!(update::load_config(&paths.settings()).auto_update);
    std::fs::create_dir_all(paths.cache.as_str()).unwrap();
    put(&paths.log(), "log");
    update::set_auto(&paths, false).unwrap();
    let mut config = update::load_config(&paths.settings());
    assert!(!config.auto_update && config.auto_prompted);
    assert!(!std::path::Path::new(paths.log().as_str()).exists());

    let mut state = update::UpdateState::default();
    state.latest = "9.0.0".to_string();
    let notice = update::notice_for(&state, &config, "0.1.0", 100).unwrap();
    assert!(notice.contains("jet 9.0.0 available (you have 0.1.0)"));
    config.skipped_version = "9.0.0".to_string();
    update::save_config(&paths.settings(), &config).unwrap();
    let config = update::load_config(&paths.settings());
    assert!(update::notice_for(&state, &config, "0.1.0", 100).is_none());
    state.latest = "9.0.1".to_string();
    assert!(update::notice_for(&state, &config, "0.1.0", 100).is_some());
    state.noticed_version = "9.0.1".to_string();
    state.noticed_at = 100;
    assert!(update::notice_for(&state, &config, "0.1.0", 101).is_none());

    assert!(update::notices_allowed("run", true, "", "", false));
    assert!(!update::notices_allowed("run", false, "", "", false));
    assert!(!update::notices_allowed("run", true, "1", "", false));
    assert!(!update::notices_allowed("run", true, "", "1", false));
    assert!(!update::notices_allowed("run", true, "", "", true));
    assert!(!update::notices_allowed("serve", true, "", "", false));

    let log = paths.log();
    std::fs::write(log.as_str(), "x".repeat(update::LOG_LIMIT as usize)).unwrap();
    update::bound_log(&log);
    assert!(!std::path::Path::new(log.as_str()).exists());
}

#[test]
fn update_install_refuses_bad_checksum_and_rolls_back() {
    let dir = scratch("install");
    let release = format!("{}/release", dir);
    let work = format!("{}/work", dir);
    let bin = format!("{}/bin", dir);
    for d in [release.clone(), work.clone(), bin.clone()] {
        std::fs::create_dir_all(d.as_str()).unwrap();
    }
    let exe = format!("{}/jet", bin);
    let lib = format!("{}/jet.metallib", bin);
    put(&exe, "old exe");
    put(&lib, "old lib");
    put(&format!("{}/jet", release), "new exe");
    put(&format!("{}/jet.metallib", release), "new lib");
    let name = update::asset_name("0.2.0");
    let archive = format!("{}/{}", release, name);
    let status = std::process::Command::new("tar")
        .args(["-czf", archive.as_str(), "-C", release.as_str(), "jet", "jet.metallib"])
        .status().unwrap();
    assert!(status.success());
    let sums = format!("{}/SHA256SUMS", release);
    let fetch = |file: &str, out: &str| -> Result<(), String> {
        std::fs::copy(format!("{}/{}", release, file).as_str(), out).map_err(|e| e.to_string())?;
        Ok(())
    };

    put(&sums, &format!("{}  {}\n", "0".repeat(64), name));
    let refused = update::install_release("0.2.0", &exe, &work, fetch).unwrap_err();
    assert!(refused.contains("checksum mismatch"), "{}", refused);
    assert_eq!(text_of(&exe), "old exe".to_string());
    assert_eq!(text_of(&lib), "old lib".to_string());
    assert_eq!(std::fs::read_dir(work.as_str()).unwrap().count(), 0);
    assert!(update::rollback(&exe).is_err());

    put(&sums, &format!("{}  {}\n", std::crypto::sha256::file(archive.as_str()).unwrap(), name));
    update::install_release("0.2.0", &exe, &work, fetch).unwrap();
    // A second install of the same files must keep the real previous version.
    update::install_release("0.2.0", &exe, &work, fetch).unwrap();
    assert_eq!(text_of(&exe), "new exe".to_string());
    assert_eq!(text_of(&lib), "new lib".to_string());
    assert_eq!(std::fs::read_dir(work.as_str()).unwrap().count(), 0);
    update::rollback(&exe).unwrap();
    assert_eq!(text_of(&exe), "old exe".to_string());
    assert_eq!(text_of(&lib), "old lib".to_string());

    let mut state = update::UpdateState::default();
    state.installed_at = 100;
    state.installed_version = "0.2.0".to_string();
    assert!(!update::rollback_expired(&state, "0.2.0", false, 101));
    assert!(!update::rollback_expired(&state, "0.1.0", true, 101));
    assert!(update::rollback_expired(&state, "0.2.0", true, 101));
    assert!(update::rollback_expired(&state, "0.2.0", false, 101 + 7 * 86400));
    let _ = std::fs::remove_dir_all(std::path::Path::new(dir.as_str()));
}

#[test]
fn update_is_neutral() {
    let source = include_str!("../src/update.cl");
    for private in ["/Users/", "/home/", "michael", "berardi"] {
        assert!(!source.contains(private), "{}", private);
    }
    assert!(update::repository().unwrap().ends_with("/jet"));
}


#[test]
fn frequency_and_presence_penalties_adjust_logits() {
    let logits = [5.0_f32, 4.5, 4.2, 1.0];
    let mut p = params(0.0, 20, 1.0, 0.0);
    p.frequency_penalty = 0.6;
    p.presence_penalty = 0.5;
    let mut s = Sampler::new(p);
    assert_eq!(s.sample(&logits, &[0, 1, 0]), 2);
}

#[test]
fn lookup_graft_priority_preempts_weak_leaves() {
    let mut proposals: Vec<i64> = vec![10, 11, 20, 30];
    let mut parents: Vec<i64> = vec![0, 1, 0, 0];
    let mut odds: Vec<f64> = vec![0.9, 0.2, 0.15, 0.10];
    lookup::graft_priority(&mut proposals, &mut parents, &mut odds, &vec![10, 99, 100], 0.88, 0.96, 4);
    assert_eq!(proposals.len(), 4);
    assert!(proposals.contains(&10) && proposals.contains(&99) && proposals.contains(&100));
    assert!(!proposals.contains(&30) && !proposals.contains(&20));
    assert!(parents.iter().enumerate().all(|(i, p)| *p <= i as i64));
    let i10 = proposals.iter().position(|x| *x == 10).unwrap();
    let i99 = proposals.iter().position(|x| *x == 99).unwrap();
    let i100 = proposals.iter().position(|x| *x == 100).unwrap();
    assert_eq!(parents[i10], 0);
    assert_eq!(parents[i99], i10 as i64 + 1);
    assert_eq!(parents[i100], i99 as i64 + 1);
}

#[test]
fn http_count_tokens_and_keep_alive() {
    let (at, _) = start(true);
    let a = call(at, "POST", "/v1/messages/count_tokens", r#"{"model":"qwen4","messages":[{"role":"user","content":"hello world"}]}"#);
    assert!(a.starts_with("HTTP/1.1 200 "), "{}", a);
    let v: Value = serde_json::from_str(a.split_once("\r\n\r\n").unwrap().1).unwrap();
    assert!(v["input_tokens"].as_i64().unwrap_or(0) > 0, "{}", a);

    let a = call(at, "POST", "/tokenize", r#"{"content":"hello"}"#);
    assert!(a.starts_with("HTTP/1.1 200 "), "{}", a);
    let v: Value = serde_json::from_str(a.split_once("\r\n\r\n").unwrap().1).unwrap();
    assert_eq!(v["count"].as_i64(), Some(5));

    let mut s = TcpStream::connect(at).unwrap();
    let req1 = "GET /health HTTP/1.1\r\nHost: jet\r\nConnection: keep-alive\r\nContent-Length: 0\r\n\r\n";
    let req2 = "GET /v1/models HTTP/1.1\r\nHost: jet\r\nConnection: close\r\nContent-Length: 0\r\n\r\n";
    s.write_all(req1.as_bytes()).unwrap();
    s.write_all(req2.as_bytes()).unwrap();
    let mut out = String::new();
    s.read_to_string(&mut out).unwrap();
    assert!(out.contains("Connection: keep-alive\r\n") && out.contains("\"status\":\"ok\""), "{}", out);
    assert!(out.contains("\"object\":\"list\""), "{}", out);
}
