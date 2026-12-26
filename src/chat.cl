// SPDX-License-Identifier: Apache-2.0
// Qwen4 ChatML rendering (following the model's chat template) and a streaming output parser.

use serde_json::{json, Value};
use crate::tokenizer::Segment;

#[derive(Clone, Debug)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// A JSON object as text.
    pub arguments: String,
}

#[derive(Clone, Debug)]
pub struct ContentPart {
    /// "text", "image", "video" or "audio".
    pub kind: String,
    /// The text, or the image's URL / data URI.
    pub data: String,
}

#[derive(Clone, Debug)]
pub struct Message {
    pub role: String,
    pub content: Vec<ContentPart>,
    pub reasoning: String,
    pub tool_calls: Vec<ToolCall>,
    pub tool_call_id: String,
}

#[derive(Clone, Debug)]
pub struct ChatRequest {
    pub messages: Vec<Message>,
    /// Each tool as `{"type":"function","function":{...}}`.
    pub tools: Vec<Value>,
    /// "off", "low", "high" or "xhigh".
    pub effort: String,
    pub preserve_thinking: bool,
}

pub fn text_part(text: &str) -> ContentPart {
    ContentPart { kind: "text".to_string(), data: text.to_string() }
}

/// Resolves the request's thinking settings to "off", "low", "high" or "xhigh".
/// `enable` is -1 when unset, else 0 or 1. "none" is accepted as "off".
pub fn resolve_effort(enable: i64, effort: &str, default_effort: &str, strict: bool) -> Result<String, String> {
    let mut e = effort.to_string();
    if e == "none" {
        e = "off".to_string();
    }
    if e == "minimal" {
        e = "low".to_string();
    }
    if e == "medium" {
        e = "high".to_string();
    }
    if !e.is_empty() && e != "off" && e != "low" && e != "high" && e != "xhigh" {
        return Err(format!("unsupported reasoning effort '{}'; use none, low, high or xhigh", effort));
    }
    if strict && ((enable == 1 && e == "off") || (enable == 0 && !e.is_empty() && e != "off")) {
        return Err(format!("conflicting thinking settings: enable_thinking and reasoning_effort={}", effort));
    }
    if enable == 0 {
        return Ok("off".to_string());
    }
    if e.is_empty() {
        e = if default_effort == "none" { "off".to_string() } else { default_effort.to_string() };
        if enable == 1 && e == "off" {
            e = "high".to_string();
        }
    }
    Ok(e)
}

struct Out {
    parts: Vec<Segment>,
}

impl Out {
    fn control(&mut self, t: &str) {
        self.parts.push(Segment { text: t.to_string(), special: true });
    }
    fn data(&mut self, t: &str) {
        if !t.is_empty() {
            self.parts.push(Segment { text: t.to_string(), special: false });
        }
    }
    fn content(&mut self, parts: &Vec<ContentPart>) {
        for p in parts.iter() {
            match p.kind.as_str() {
                "image" => self.control("<|vision_start|><|image_pad|><|vision_end|>"),
                "video" => self.control("<|vision_start|><|video_pad|><|vision_end|>"),
                "audio" => self.control("<|audio_start|><|audio_pad|><|audio_end|>"),
                _ => self.data(&p.data),
            }
        }
    }
}

/// JSON with a space after `:` and `,`, as the template's `tojson` writes it.
fn spaced_json(v: &Value) -> String {
    if let Some(list) = v.as_array() {
        let items = list.iter().map(|x| spaced_json(x)).collect::<Vec<String>>();
        return format!("[{}]", items.join(", "));
    }
    if let Some(map) = v.as_object() {
        let mut items: Vec<String> = Vec::new();
        for (k, x) in map {
            items.push(format!("{}: {}", json!(k).to_string(), spaced_json(x)));
        }
        return format!("{{{}}}", items.join(", "));
    }
    v.to_string()
}

fn plain_text(parts: &Vec<ContentPart>) -> bool {
    parts.iter().all(|p| p.kind == "text")
}

/// Puts a run of text-only tool results in the order of the calls they answer.
fn ordered(messages: &Vec<Message>) -> Vec<Message> {
    let mut out: Vec<Message> = Vec::new();
    let mut ids: Vec<String> = Vec::new();
    let mut i: usize = 0;
    while i < messages.len() {
        if messages[i].role != "tool" {
            if messages[i].role == "assistant" {
                ids = messages[i].tool_calls.iter().map(|c| c.id.clone()).collect::<Vec<String>>();
            }
            out.push(messages[i].clone());
            i += 1;
            continue;
        }
        let mut j = i;
        let mut run: Vec<(usize, usize)> = Vec::new();
        let mut resolved = true;
        while j < messages.len() && messages[j].role == "tool" {
            let m = &messages[j];
            let mut pos: i64 = -1;
            for (k, id) in ids.iter().enumerate() {
                if !id.is_empty() && *id == m.tool_call_id && pos < 0 {
                    pos = k as i64;
                }
            }
            if pos < 0 || !plain_text(&m.content) {
                resolved = false;
            }
            run.push((if pos < 0 { 0 } else { pos as usize }, j));
            j += 1;
        }
        if resolved {
            run.sort_by(|a, b| a.0.cmp(&b.0));
        }
        for r in run {
            out.push(messages[r.1].clone());
        }
        i = j;
    }
    out
}

fn render_tool_calls(out: &mut Out, calls: &Vec<ToolCall>) -> Result<(), String> {
    for call in calls.iter() {
        out.control("<tool_call>");
        out.data(&format!("\n<function={}>\n", call.name));
        if !call.arguments.trim().is_empty() {
            let args: Value = match serde_json::from_str(&call.arguments) {
                Ok(v) => v,
                Err(e) => return Err(format!("tool call '{}': arguments are not JSON: {}", call.name, e)),
            };
            let map = match args.as_object() {
                Some(m) => m,
                None => return Err(format!("tool call '{}': arguments must be a JSON object", call.name)),
            };
            for (k, v) in map {
                let value = match v.as_str() {
                    Some(s) => s.to_string(),
                    None => spaced_json(v),
                };
                out.data(&format!("<parameter={}>\n{}\n</parameter>\n", k, value));
            }
        }
        out.data("</function>\n");
        out.control("</tool_call>");
    }
    Ok(())
}

/// Renders the prompt, ending with the generation prompt.
pub fn render(req: &ChatRequest) -> Result<Vec<Segment>, String> {
    let mut out = Out { parts: Vec::new() };
    let effort = req.effort.clone();
    out.control("<|im_start|>");
    out.data(&format!("system\nReasoning effort is set to {}.", effort));
    if !req.tools.is_empty() {
        out.data("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for t in req.tools.iter() {
            out.data(&format!("{}\n", spaced_json(t)));
        }
        out.data("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        out.control("<tool_call>");
        out.data("\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
        out.control("</tool_call>");
    }
    out.control("<|im_end|>");
    out.data("\n");
    let messages = ordered(&req.messages);
    let mut last_user: usize = 0;
    if !req.preserve_thinking {
        for (i, m) in messages.iter().enumerate() {
            if m.role == "user" {
                last_user = i;
            }
        }
    }
    for (i, m) in messages.iter().enumerate() {
        let role = if m.role == "developer" { "system" } else { m.role.as_str() };
        match role {
            "system" | "user" => {
                out.control("<|im_start|>");
                out.data(&format!("{}\n", role));
                out.content(&m.content);
                out.control("<|im_end|>");
                out.data("\n");
            }
            "assistant" => {
                let reasoning = if !req.preserve_thinking && i < last_user { "" } else { m.reasoning.trim() };
                out.control("<|im_start|>");
                out.data("assistant\n");
                out.control("<think>");
                out.data(reasoning);
                out.control("</think>");
                let mut body = Out { parts: Vec::new() };
                body.content(&m.content);
                if let Some(first) = body.parts.first_mut() {
                    if !first.special {
                        first.text = first.text.trim_start().to_string();
                    }
                }
                if let Some(last) = body.parts.last_mut() {
                    if !last.special {
                        last.text = last.text.trim_end().to_string();
                    }
                }
                for p in body.parts {
                    out.parts.push(p);
                }
                render_tool_calls(&mut out, &m.tool_calls)?;
                out.control("<|im_end|>");
                out.data("\n");
            }
            "tool" => {
                out.control("<|im_start|>");
                out.data("tool\n");
                out.content(&m.content);
                out.data("\n");
                out.control("<|im_end|>");
                out.data("\n");
            }
            _ => return Err(format!("unexpected message role '{}'", m.role)),
        }
    }
    out.control("<|im_start|>");
    out.data("assistant\n");
    out.control("<think>");
    if effort == "off" {
        out.control("</think>");
    }
    Ok(out.parts)
}

#[derive(Clone, Debug)]
pub enum Delta {
    Content(String),
    Reasoning(String),
    Tool(ToolCall),
}

const IN_THINK: i64 = 0;
const IN_TEXT: i64 = 1;
const IN_TOOL: i64 = 2;

/// Splits generated text into reasoning, answer and tool calls as it arrives.
pub struct StreamParser {
    state: i64,
    buf: String,
    tools: Vec<Value>,
    pub tool_count: i64,
    id_seed: String,
}

/// Bytes at the end of `s` that could be the start of `tag`.
fn partial_tag(s: &str, tag: &str) -> usize {
    let mut n = std::cmp::min(tag.len() - 1, s.len());
    while n > 0 {
        if s.ends_with(&tag[..n]) {
            return n;
        }
        n -= 1;
    }
    0
}

impl StreamParser {
    /// `thinking` is true when the prompt ends inside an open `<think>`.
    pub fn new(thinking: bool, tools: Vec<Value>, id_seed: &str) -> StreamParser {
        StreamParser {
            state: if thinking { IN_THINK } else { IN_TEXT },
            buf: String::new(),
            tools: tools,
            tool_count: 0,
            id_seed: id_seed.to_string(),
        }
    }

    fn declared_string(&self, function: &str, parameter: &str) -> bool {
        for t in self.tools.iter() {
            if t["function"]["name"].as_str() == Some(function) {
                return t["function"]["parameters"]["properties"][parameter]["type"].as_str() == Some("string");
            }
        }
        false
    }

    fn parse_call(&mut self, body: &str) -> Option<ToolCall> {
        let (_, rest) = body.split_once("<function=")?;
        let (name, mut rest) = rest.split_once('>')?;
        let mut args: Value = json!({});
        while let Some((_, after)) = rest.split_once("<parameter=") {
            let (key, after) = after.split_once('>')?;
            let (mut value, after) = after.split_once("</parameter>")?;
            value = value.strip_prefix("\n").unwrap_or(value);
            value = value.strip_suffix("\n").unwrap_or(value);
            let parsed: Value = if self.declared_string(name, key) {
                json!(value)
            } else {
                match serde_json::from_str(value) {
                    Ok(v) => v,
                    Err(_) => json!(value),
                }
            };
            args[key] = parsed;
            rest = after;
        }
        let call = ToolCall {
            id: format!("call_{}_{}", self.id_seed, self.tool_count),
            name: name.to_string(),
            arguments: args.to_string(),
        };
        self.tool_count += 1;
        Some(call)
    }

    pub fn push(&mut self, text: &str) -> Vec<Delta> {
        let mut out: Vec<Delta> = Vec::new();
        self.buf.push_str(text);
        loop {
            let tag = if self.state == IN_THINK {
                "</think>"
            } else if self.state == IN_TEXT {
                "<tool_call>"
            } else {
                "</tool_call>"
            };
            let buf = self.buf.clone();
            match buf.split_once(tag) {
                Some((before, after)) => {
                    if self.state == IN_THINK {
                        if !before.is_empty() {
                            out.push(Delta::Reasoning(before.to_string()));
                        }
                        self.state = IN_TEXT;
                    } else if self.state == IN_TEXT {
                        if !before.trim().is_empty() {
                            out.push(Delta::Content(before.to_string()));
                        }
                        self.state = IN_TOOL;
                    } else {
                        match self.parse_call(before) {
                            Some(c) => out.push(Delta::Tool(c)),
                            None => out.push(Delta::Content(format!("<tool_call>{}</tool_call>", before))),
                        }
                        self.state = IN_TEXT;
                    }
                    self.buf = after.to_string();
                }
                None => {
                    if self.state == IN_TOOL {
                        break;
                    }
                    let keep = partial_tag(&buf, tag);
                    let ready = &buf[..buf.len() - keep];
                    // Whitespace alone waits: it is dropped if a tool call follows.
                    if self.state == IN_TEXT && ready.trim().is_empty() {
                        break;
                    }
                    if !ready.is_empty() {
                        out.push(if self.state == IN_THINK {
                            Delta::Reasoning(ready.to_string())
                        } else {
                            Delta::Content(ready.to_string())
                        });
                    }
                    self.buf = buf[buf.len() - keep..].to_string();
                    break;
                }
            }
        }
        out
    }

    /// Flushes held text at the end; an unfinished tool call comes out as text.
    pub fn finish(&mut self) -> Vec<Delta> {
        let mut out: Vec<Delta> = Vec::new();
        if self.state == IN_TOOL {
            out.push(Delta::Content(format!("<tool_call>{}", self.buf)));
        } else if !self.buf.is_empty() {
            out.push(if self.state == IN_THINK {
                Delta::Reasoning(self.buf.clone())
            } else {
                Delta::Content(self.buf.clone())
            });
        }
        self.buf = String::new();
        out
    }
}
