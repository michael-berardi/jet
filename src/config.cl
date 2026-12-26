// SPDX-License-Identifier: Apache-2.0
// Server configuration and command line: `jet serve ...` and drop-in `llama-server` flags.

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum KvFormat {
    Bf16,
    Int8,
    Nvfp4,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StateFormat {
    Bf16,
    Fp32,
}

#[derive(Clone, Debug)]
pub struct JetConfig {
    pub model_path: String,
    pub draft_path: String,
    pub mmproj_path: String,
    pub language_only: bool,
    pub host: String,
    pub port: i64,
    pub max_ctx: i64,
    pub max_concurrent: i64,
    pub kv_format: KvFormat,
    pub state_format: StateFormat,
    pub ple_cache_mb: i64,
    pub idle_release_sec: i64,
    pub served_model_names: Vec<String>,
    pub no_webui: bool,
    pub strict_thinking: bool,
    pub default_reasoning_effort: String,
    pub use_draft: bool,
    pub draft_block_size: i64,
    pub draft_nodes: i64,
    pub draft_min_prob: f64,
}

impl Default for JetConfig {
    fn default() -> JetConfig {
        JetConfig {
            model_path: String::new(),
            draft_path: String::new(),
            mmproj_path: String::new(),
            language_only: false,
            host: "127.0.0.1".to_string(),
            port: 8080,
            max_ctx: 32768,
            max_concurrent: 8,
            kv_format: KvFormat::Int8,
            state_format: StateFormat::Bf16,
            ple_cache_mb: 512,
            idle_release_sec: 0,
            served_model_names: Vec::new(),
            no_webui: false,
            strict_thinking: false,
            default_reasoning_effort: "high".to_string(),
            use_draft: true,
            draft_block_size: 16,
            draft_nodes: 16,
            draft_min_prob: 0.08,
        }
    }
}

pub fn usage() -> String {
    "usage: jet serve -m MODEL.gguf [options]\n\
  -m, --model PATH                 target model (GGUF; splits are found automatically)\n\
  --draft-model, -md PATH          DFlash2 draft model\n\
  --mmproj PATH                    vision projector\n\
  --language-only                  no images: leaves the vision projector next to the model alone\n\
  --host HOST (127.0.0.1)          --port PORT (8080)\n\
  -c, --ctx-size N (32768)         -np, --parallel N (8)\n\
  --kv-format bf16|int8|nvfp4      --state-format bf16|fp32\n\
  --ple-cache-mb N, --cache-ram N  PLE row cache in MiB\n\
  --idle-release-sec N             --alias, -a NAME[,NAME]\n\
  --reasoning-effort none|low|high|xhigh   --strict-thinking\n\
  --no-draft                       --draft-block-size N (16)\n\
  --draft-nodes N (16)             most tokens checked in a pass for a sequence\n\
  --draft-min-prob P (0.08)        least probability of a drafted token to be checked\n\
  --no-webui"
        .to_string()
}

fn number(flag: &str, text: &str, min: i64, max: i64) -> Result<i64, String> {
    match text.parse::<i64>() {
        Ok(n) if n >= min && n <= max => Ok(n),
        _ => Err(format!("{} needs a whole number from {} to {}, not '{}'", flag, min, max, text)),
    }
}

/// Parses the arguments after the program name. A leading `serve` is optional.
pub fn parse_args(args: &Vec<String>) -> Result<JetConfig, String> {
    let mut c = JetConfig::default();
    let mut i: usize = 0;
    if args.len() > 0 && args[0] == "serve" {
        i = 1;
    }
    while i < args.len() {
        let mut flag = args[i].clone();
        let mut inline: Option<String> = None;
        if flag.starts_with("--") {
            if let Some((a, b)) = args[i].split_once('=') {
                flag = a.to_string();
                inline = Some(b.to_string());
            }
        }
        i += 1;
        match flag.as_str() {
            "--no-webui" => {
                c.no_webui = true;
                continue;
            }
            "--strict-thinking" => {
                c.strict_thinking = true;
                continue;
            }
            "--language-only" => {
                c.language_only = true;
                continue;
            }
            "--no-draft" => {
                c.use_draft = false;
                continue;
            }
            "-h" | "--help" => return Err(usage()),
            _ => {}
        }
        let known = [
            "-m", "--model", "-md", "--draft-model", "--model-draft", "--mmproj", "--host", "--port", "-c",
            "--ctx-size", "-np", "--parallel", "--kv-format", "--state-format", "--ple-cache-mb", "--cache-ram",
            "--idle-release-sec", "-a", "--alias", "--reasoning-effort", "--draft-block-size", "--draft-nodes",
            "--draft-min-prob",
        ];
        if !known.contains(&flag.as_str()) {
            return Err(format!("unknown argument '{}'\n{}", flag, usage()));
        }
        let v = match inline {
            Some(v) => v,
            None => {
                if i >= args.len() {
                    return Err(format!("{} needs a value", flag));
                }
                i += 1;
                args[i - 1].clone()
            }
        };
        let f = flag.as_str();
        match f {
            "-m" | "--model" => c.model_path = v,
            "-md" | "--draft-model" | "--model-draft" => c.draft_path = v,
            "--mmproj" => c.mmproj_path = v,
            "--host" => c.host = v,
            "--port" => c.port = number(f, &v, 1, 65535)?,
            "-c" | "--ctx-size" => c.max_ctx = number(f, &v, 0, 1048576)?,
            "-np" | "--parallel" => c.max_concurrent = number(f, &v, 1, 256)?,
            "--kv-format" => {
                c.kv_format = match v.as_str() {
                    "bf16" => KvFormat::Bf16,
                    "int8" => KvFormat::Int8,
                    "nvfp4" => KvFormat::Nvfp4,
                    _ => return Err(format!("--kv-format is bf16, int8 or nvfp4, not '{}'", v)),
                }
            }
            "--state-format" => {
                c.state_format = match v.as_str() {
                    "bf16" => StateFormat::Bf16,
                    "fp32" => StateFormat::Fp32,
                    _ => return Err(format!("--state-format is bf16 or fp32, not '{}'", v)),
                }
            }
            "--ple-cache-mb" | "--cache-ram" => c.ple_cache_mb = number(f, &v, 0, 1048576)?,
            "--idle-release-sec" => c.idle_release_sec = number(f, &v, 0, 86400)?,
            "-a" | "--alias" => {
                for n in v.split(',') {
                    if !n.trim().is_empty() {
                        c.served_model_names.push(n.trim().to_string());
                    }
                }
            }
            "--reasoning-effort" => {
                match v.as_str() {
                    "none" | "low" | "high" | "xhigh" => {}
                    _ => return Err(format!("--reasoning-effort is none, low, high or xhigh, not '{}'", v)),
                }
                c.default_reasoning_effort = v;
            }
            "--draft-block-size" => c.draft_block_size = number(f, &v, 1, 16)?,
            "--draft-nodes" => c.draft_nodes = number(f, &v, 1, 16)?,
            "--draft-min-prob" => {
                c.draft_min_prob = match v.parse::<f64>() {
                    Ok(p) if p >= 0.0 && p <= 1.0 => p,
                    _ => return Err(format!("--draft-min-prob needs a number from 0 to 1, not '{}'", v)),
                }
            }
            _ => return Err(format!("unknown argument '{}'", f)),
        }
    }
    if c.model_path.is_empty() {
        return Err(format!("no model: pass -m MODEL.gguf\n{}", usage()));
    }
    // llama-server takes 0 as "the model's own context length".
    if c.max_ctx == 0 {
        c.max_ctx = 1048576;
    }
    if c.draft_path.is_empty() {
        c.use_draft = false;
    }
    if c.language_only && !c.mmproj_path.is_empty() {
        return Err("--language-only and --mmproj exclude each other".to_string());
    }
    if c.served_model_names.is_empty() {
        let file = match c.model_path.rsplit_once('/') {
            Some((_, f)) => f.to_string(),
            None => c.model_path.clone(),
        };
        c.served_model_names.push(file);
    }
    Ok(c)
}
