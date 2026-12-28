// SPDX-License-Identifier: Apache-2.0
// Jet: a native Metal 4 inference server for Apple silicon.

mod config;
mod gguf;
mod tokenizer;
mod chat;
mod sampler;
mod server;
mod ffi;
mod vision;
mod lookup;
mod model_qwen4;
mod scheduler;
mod update;

use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::mpsc;
use std::sync::Arc;
use chat::{ChatRequest, ContentPart, Message};
use config::JetConfig;
use sampler::SamplingParams;
use server::{GenerationEvent, GenerationRequest, Job};
use tokenizer::Segment;

const VERSION: &str = update::VERSION;

fn help() -> String {
    format!(
        "jet {}: LLM inference on Apple silicon

usage:
  jet serve -m MODEL.gguf [options]     HTTP server (OpenAI and Anthropic APIs)
  jet run -m MODEL.gguf -p PROMPT       print one answer
      -n N           at most N tokens (512)
      --temp T       sampling temperature (0)
      --think        let the model reason first
      --raw          use PROMPT as it is, without the chat template
      --image FILE   show the model an image; may be repeated
  jet inspect -m MODEL.gguf             show a model's metadata and tensors
  jet update [--check | --skip | --auto on|off|status | --rollback]
  jet --version, -V

A DFlash2 draft next to the model is used by itself; --no-draft turns it off.
JET_PROFILE=1 jet run ... also prints where the GPU time of each kind of pass went.

{}",
        VERSION,
        config::usage()
    )
}

/// The first GGUF file in the model's folder whose name has `part` in it, or starts with it, or nothing.
fn find_beside(model: &str, part: &str, starts: bool) -> String {
    let dir = match model.rsplit_once('/') {
        Some((d, _)) => d.to_string(),
        None => ".".to_string(),
    };
    let mut found: Vec<String> = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&dir) {
        for entry in entries {
            if let Ok(e) = entry {
                let name = e.file_name().to_string_lossy().to_string();
                if (if starts { name.starts_with(part) } else { name.contains(part) }) && name.ends_with(".gguf") {
                    found.push(format!("{}/{}", dir, name));
                }
            }
        }
    }
    found.sort();
    if found.is_empty() { String::new() } else { found[0].clone() }
}

fn configure(args: &Vec<String>) -> Result<JetConfig, String> {
    let mut cfg = config::parse_args(args)?;
    if cfg.draft_path.is_empty() && !args.iter().any(|a| a == "--no-draft") {
        cfg.draft_path = find_beside(&cfg.model_path, "-DFlash2", false);
        cfg.use_draft = !cfg.draft_path.is_empty();
    }
    if cfg.mmproj_path.is_empty() && !cfg.language_only {
        cfg.mmproj_path = find_beside(&cfg.model_path, "mmproj-", true);
    }
    Ok(cfg)
}

fn serve(args: &Vec<String>) -> Result<(), String> {
    let cfg = configure(args)?;
    let listener = server::bind(&cfg)?;
    let (jobs, inbox) = mpsc::channel::<Job>();
    let ready = Arc::new(AtomicBool::new(false));
    let http_active = Arc::new(AtomicI64::new(0));
    let engine_cfg = cfg.clone();
    let engine_ready = ready.clone();
    let engine_active = http_active.clone();
    let engine = std::thread::spawn(move || scheduler::run_with_active(&engine_cfg, inbox, engine_ready, engine_active));
    // Without its engine the server can only fail requests: whatever way that thread ends, the process ends with it.
    let engine_up = ready.clone();
    let _watcher = std::thread::spawn(move || {
        let why = match engine.join() {
            Ok(Ok(())) => "the engine stopped".to_string(),
            Ok(Err(e)) => e,
            Err(_) => "the engine stopped unexpectedly".to_string(),
        };
        engine_up.store(false, Ordering::SeqCst);
        eprintln!("jet: {}", why);
        std::process::exit(1);
    });
    eprintln!("jet: listening on http://{}:{}", cfg.host, cfg.port);
    server::serve_with_active(listener, cfg, jobs, ready, http_active)
}

/// An image file as the URL that a request would have it in.
fn data_url(path: &str) -> Result<String, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("cannot read {}: {}", path, e))?;
    let digits = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/".as_bytes();
    let mut out: Vec<u8> = Vec::new();
    for group in bytes.chunks(3) {
        let mut bits: usize = 0;
        for i in 0..3 {
            bits = bits << 8 | (if i < group.len() { group[i] as usize } else { 0 });
        }
        for i in 0..4 {
            out.push(if i <= group.len() { digits[bits >> (18 - 6 * i) & 63] } else { b'=' });
        }
    }
    Ok(format!("data:image/unknown;base64,{}", String::from_utf8_lossy(&out)))
}

fn run(args: &Vec<String>) -> Result<(), String> {
    let mut rest: Vec<String> = Vec::new();
    let mut prompt = String::new();
    let mut max_tokens: i64 = 512;
    let mut temperature: f64 = 0.0;
    let mut think = false;
    let mut raw = false;
    let mut images: Vec<String> = Vec::new();
    let mut i: usize = 0;
    while i < args.len() {
        let a = args[i].clone();
        i += 1;
        match a.as_str() {
            "--think" => think = true,
            "--raw" => raw = true,
            "-p" | "--prompt" | "-n" | "--predict" | "--temp" | "--image" => {
                if i >= args.len() {
                    return Err(format!("{} needs a value", a));
                }
                let v = args[i].clone();
                i += 1;
                match a.as_str() {
                    "-p" | "--prompt" => prompt = v,
                    "--image" => images.push(data_url(&v)?),
                    "--temp" => temperature = v.parse::<f64>().map_err(|_| format!("--temp needs a number, not '{}'", v))?,
                    _ => max_tokens = v.parse::<i64>().map_err(|_| format!("{} needs a whole number, not '{}'", a, v))?,
                }
            }
            _ => rest.push(a),
        }
    }
    if prompt.is_empty() {
        return Err("no prompt: pass -p PROMPT".to_string());
    }
    let mut cfg = configure(&rest)?;
    cfg.max_concurrent = 1;
    if images.is_empty() {
        cfg.mmproj_path.clear();
    }
    let mut content = vec![chat::text_part(&prompt)];
    for url in images.iter() {
        content.push(ContentPart { kind: "image".to_string(), data: url.clone() });
    }
    let segments = if raw {
        vec![Segment { text: prompt, special: true }]
    } else {
        chat::render(&ChatRequest {
            messages: vec![Message {
                role: "user".to_string(),
                content: content,
                reasoning: String::new(),
                tool_calls: Vec::new(),
                tool_call_id: String::new(),
            }],
            tools: Vec::new(),
            effort: if think { "high".to_string() } else { "off".to_string() },
            preserve_thinking: false,
        })?
    };
    let (jobs, inbox) = mpsc::channel::<Job>();
    let (events, answers) = mpsc::channel::<GenerationEvent>();
    let job = Job {
        request: GenerationRequest {
            id: "run".to_string(),
            prompt: segments,
            images: images,
            sampling: SamplingParams { temperature: temperature, ..SamplingParams::default() },
            max_tokens: max_tokens,
            count_only: false,
        },
        events: events,
        cancel: Arc::new(AtomicBool::new(false)),
    };
    if jobs.send(job).is_err() {
        return Err("the engine is not running".to_string());
    }
    drop(jobs);
    let engine = std::thread::spawn(move || scheduler::run(&cfg, inbox, Arc::new(AtomicBool::new(false))));
    let mut failure = String::new();
    for event in answers.iter() {
        match event {
            GenerationEvent::Text(t) => {
                print!("{}", t);
                let _ = std::io::stdout().flush();
            }
            GenerationEvent::Done(_, _) => {
                println!();
                break;
            }
            GenerationEvent::Error(e) => {
                failure = e;
                break;
            }
        }
    }
    match engine.join() {
        Ok(Ok(())) => {}
        Ok(Err(e)) => return Err(e),
        Err(_) => return Err("the engine stopped unexpectedly".to_string()),
    }
    if failure.is_empty() { Ok(()) } else { Err(failure) }
}

fn inspect(args: &Vec<String>) -> Result<(), String> {
    let cfg = config::parse_args(args)?;
    let cat = gguf::load(&cfg.model_path)?;
    let mut keys: Vec<String> = cat.meta.keys().map(|k| k.clone()).collect::<Vec<String>>();
    keys.sort();
    for k in keys.iter() {
        if let Some(v) = cat.meta.get(k) {
            let text = format!("{:?}", v);
            let short = text.chars().take(100).collect::<String>();
            println!("{} = {}{}", k, short, if short.len() < text.len() { "..." } else { "" });
        }
    }
    println!();
    for name in cat.order.iter() {
        let t = cat.tensor(name)?;
        println!("{:<44} type {:<3} {:?}", t.name, t.ggml_type, t.dims);
    }
    println!("\n{} tensors in {} file(s)", cat.order.len(), cat.paths.len());
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect::<Vec<String>>();
    let command = if args.is_empty() { "--help".to_string() } else { args[0].clone() };
    let rest: Vec<String> = args.iter().skip(1).map(|a| a.clone()).collect::<Vec<String>>();
    let result = match command.as_str() {
        "-h" | "--help" | "help" => {
            println!("{}", help());
            Ok(())
        }
        "version" | "--version" | "-V" => {
            println!("jet {}", VERSION);
            Ok(())
        }
        "update" => std::process::exit(update::run_update_cli(&rest)),
        "run" => run(&rest),
        "inspect" => inspect(&rest),
        // Anything else is `serve`, or llama-server's flags without a subcommand.
        _ => serve(&args),
    };
    if let Err(e) = result {
        eprintln!("jet: {}", e);
        std::process::exit(1);
    }
    // `serve`, and its flags without the subcommand, never check.
    let finished = match command.as_str() {
        "run" | "inspect" | "version" | "--version" | "-V" | "help" | "--help" | "-h" => command.as_str(),
        _ => "serve",
    };
    if finished != "serve" {
        update::after_command(finished);
    }
}
