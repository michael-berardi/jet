// SPDX-License-Identifier: Apache-2.0
// Update contract v1: anonymous daily check, verified download, two-file swap with one rollback.

use std::io::{IsTerminal, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::CommandExt;
use std::process::{Command, Stdio};

/// Matches `clack.toml`; a unit test holds the two together.
pub const VERSION: &str = "0.4.1";

const AGENT: &str = "jet-update-check";
const METALLIB: &str = "jet.metallib";
const DAY: u64 = 86400;
const ROLLBACK_DAYS: u64 = 7;
pub const LOG_LIMIT: u64 = 262144;

/// What the last check and install found, shared by every `jet` on this machine.
#[derive(Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct UpdateState {
    pub checked_at: u64,
    pub latest: String,
    pub notes: String,
    pub error: String,
    pub install_error: String,
    pub noticed_at: u64,
    pub noticed_version: String,
    pub installed_at: u64,
    pub installed_version: String,
}

#[derive(Clone, Default)]
pub struct UpdateConfig {
    pub auto_update: bool,
    pub skipped_version: String,
    pub auto_prompted: bool,
    pub check_disabled: bool,
}

#[derive(Clone)]
pub struct Paths {
    pub cache: String,
    pub config: String,
}

impl Paths {
    pub fn state(&self) -> String {
        format!("{}/update.json", self.cache)
    }
    pub fn settings(&self) -> String {
        format!("{}/update.conf", self.config)
    }
    pub fn log(&self) -> String {
        format!("{}/update.log", self.cache)
    }
}

fn env_or_empty(name: &str) -> String {
    std::env::var(name).unwrap_or(String::new())
}

pub fn paths_for(home: &str, xdg_cache: &str) -> Paths {
    let cache = if xdg_cache.is_empty() {
        format!("{}/Library/Caches/jet", home)
    } else {
        format!("{}/jet", xdg_cache)
    };
    Paths { cache: cache, config: format!("{}/.config/jet", home) }
}

fn paths() -> Result<Paths, String> {
    let home = env_or_empty("HOME");
    if home.is_empty() {
        return Err("HOME is not set".to_string());
    }
    Ok(paths_for(&home, &env_or_empty("XDG_CACHE_HOME")))
}

fn now() -> u64 {
    match std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
        Ok(d) => d.as_secs(),
        Err(_) => 0,
    }
}

fn exists(path: &str) -> bool {
    std::path::Path::new(path).exists()
}

fn write_private(path: &str, text: &str) -> Result<(), String> {
    if let Some((dir, _)) = path.rsplit_once('/') {
        std::fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {}", dir, e))?;
    }
    let tmp = format!("{}.{}.tmp", path, std::process::id());
    let written = std::fs::write(tmp.as_str(), text)
        .and_then(|_| std::fs::set_permissions(tmp.as_str(), std::fs::Permissions::from_mode(0o600)))
        .and_then(|_| std::fs::rename(tmp.as_str(), path));
    match written {
        Ok(_) => Ok(()),
        Err(e) => {
            let _ = std::fs::remove_file(tmp.as_str());
            Err(format!("cannot write {}: {}", path, e))
        }
    }
}

pub fn load_state(path: &str) -> UpdateState {
    let text = std::fs::read_to_string(path).unwrap_or(String::new());
    serde_json::from_str(text.as_str()).unwrap_or(UpdateState::default())
}

pub fn save_state(path: &str, state: &UpdateState) -> Result<(), String> {
    let text = serde_json::to_string(state).map_err(|e| format!("cannot encode the update state: {}", e))?;
    write_private(path, &text)
}

fn keep_state(path: &str, state: &UpdateState) {
    if let Err(e) = save_state(path, state) {
        eprintln!("jet: {}", e);
    }
}

pub fn load_config(path: &str) -> UpdateConfig {
    let mut config = UpdateConfig::default();
    let text = std::fs::read_to_string(path).unwrap_or(String::new());
    for line in text.lines() {
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        let value = value.trim();
        match key.trim() {
            "auto_update" => config.auto_update = value == "on",
            "skipped_version" => config.skipped_version = value.to_string(),
            "auto_prompted" => config.auto_prompted = value == "yes",
            "check" => config.check_disabled = value == "off",
            _ => {}
        }
    }
    config
}

pub fn save_config(path: &str, config: &UpdateConfig) -> Result<(), String> {
    let text = format!(
        "auto_update={}\nskipped_version={}\nauto_prompted={}\ncheck={}\n",
        if config.auto_update { "on" } else { "off" },
        config.skipped_version,
        if config.auto_prompted { "yes" } else { "no" },
        if config.check_disabled { "off" } else { "on" }
    );
    write_private(path, &text)
}

/// Turns automatic updates on or off; off also removes the background log.
pub fn set_auto(paths: &Paths, on: bool) -> Result<(), String> {
    let mut config = load_config(&paths.settings());
    config.auto_update = on;
    config.auto_prompted = true;
    save_config(&paths.settings(), &config)?;
    if !on {
        let _ = std::fs::remove_file(paths.log().as_str());
    }
    Ok(())
}

/// Strict stable `x.y.z` (an optional leading `v`); anything else is None.
pub fn parse_version(text: &str) -> Option<(u64, u64, u64)> {
    let t = text.trim();
    let t = if t.starts_with("v") { &t[1..] } else { t };
    let parts: Vec<String> = t.split('.').map(|p| p.to_string()).collect();
    if parts.len() != 3 {
        return None;
    }
    let mut nums: Vec<u64> = Vec::new();
    for p in &parts {
        if p.is_empty() || !p.chars().all(|c| c.is_ascii_digit()) {
            return None;
        }
        nums.push(p.parse::<u64>().ok()?);
    }
    Some((nums[0], nums[1], nums[2]))
}

pub fn is_newer(candidate: &str, current: &str) -> bool {
    match (parse_version(candidate), parse_version(current)) {
        (Some(a), Some(b)) => a > b,
        _ => false,
    }
}

/// `owner/name` from the `repository` line of the package manifest.
pub fn repo_from_manifest(manifest: &str) -> Option<String> {
    for line in manifest.lines() {
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        if key.trim() != "repository" {
            continue;
        }
        let url = value.trim().trim_matches('"');
        let slug = url.strip_prefix("https://github.com/")?.trim_end_matches('/').trim_end_matches(".git").to_string();
        let ok = slug.split('/').count() == 2
            && slug.chars().all(|c| c.is_ascii_alphanumeric() || c == '/' || c == '-' || c == '_' || c == '.');
        return if ok { Some(slug) } else { None };
    }
    None
}

pub fn repository() -> Result<String, String> {
    repo_from_manifest(include_str!("../clack.toml"))
        .ok_or("this build has no release repository configured".to_string())
}

fn curl(url: &str, seconds: u64, out: &str) -> Result<String, String> {
    let mut cmd = Command::new("curl");
    cmd.args(["--fail", "--silent", "--show-error", "--location", "--proto", "=https", "--proto-redir", "=https", "--tlsv1.2", "--user-agent", AGENT]);
    cmd.arg("--max-time").arg(format!("{}", seconds));
    if !out.is_empty() {
        cmd.arg("--output").arg(out);
    }
    cmd.arg(url);
    match cmd.output() {
        Ok(o) => {
            if o.status.success() {
                Ok(String::from_utf8_lossy(&o.stdout).to_string())
            } else {
                Err(format!("download failed: {}", String::from_utf8_lossy(&o.stderr).to_string().trim()))
            }
        }
        Err(e) => Err(format!("cannot run curl: {}", e)),
    }
}

/// The version and notes of a "latest release" record; drafts and prereleases are refused.
pub fn parse_release(body: &str) -> Result<(String, String), String> {
    let parsed: Result<serde_json::Value, serde_json::Error> = serde_json::from_str(body);
    let Ok(v) = parsed else {
        return Err("release record is not valid JSON".to_string());
    };
    if v["draft"].as_bool() == Some(true) || v["prerelease"].as_bool() == Some(true) {
        return Err("latest release is a draft or prerelease".to_string());
    }
    let tag = v["tag_name"].as_str().unwrap_or("").to_string();
    if parse_version(&tag).is_none() {
        return Err(format!("release tag is not a stable version: {}", tag));
    }
    // Control characters are dropped so release notes cannot drive the terminal.
    let notes = v["body"].as_str().unwrap_or("").chars().filter(|c| *c == '\n' || !c.is_control()).take(2000).collect::<String>();
    Ok((tag.trim_start_matches('v').to_string(), notes))
}

/// Writes the outcome of one request into the shared state, including the cause of a failure.
pub fn record_check(path: &str, fetched: Result<String, String>, at: u64) -> UpdateState {
    let mut state = load_state(path);
    state.checked_at = at;
    match fetched.and_then(|body| parse_release(&body)) {
        Ok((latest, notes)) => {
            state.latest = latest;
            state.notes = notes;
            state.error = String::new();
        }
        Err(e) => state.error = e,
    }
    keep_state(path, &state);
    state
}

/// The one anonymous request.
fn check_now(paths: &Paths) -> UpdateState {
    let fetched = repository()
        .and_then(|repo| curl(&format!("https://api.github.com/repos/{}/releases/latest", repo), 4, ""));
    record_check(&paths.state(), fetched, now())
}

/// A check, successful or not, is good for a day.
pub fn check_due(state: &UpdateState, at: u64) -> bool {
    at >= state.checked_at + DAY
}

pub fn asset_name(version: &str) -> String {
    format!("jet-v{}-darwin-arm64.tar.gz", version)
}

/// The digest listed for `name` in a `SHA256SUMS` file.
pub fn expected_sum(sums: &str, name: &str) -> Option<String> {
    for line in sums.lines() {
        let fields: Vec<String> = line.split_whitespace().map(|f| f.to_string()).collect();
        if fields.len() == 2 && fields[1].trim_start_matches('*') == name && fields[0].len() == 64 {
            return Some(fields[0].to_lowercase());
        }
    }
    None
}

/// Refuses a download whose digest is not the one listed in `SHA256SUMS`.
pub fn verify_download(downloaded: &str, sums: &str, name: &str) -> Result<(), String> {
    let Some(expected) = expected_sum(sums, name) else {
        return Err(format!("SHA256SUMS has no entry for {}", name));
    };
    if std::crypto::sha256::file(downloaded)? != expected {
        return Err("checksum mismatch; nothing was installed".to_string());
    }
    Ok(())
}

/// The kernel library that goes with `exe`: beside it, or in `../lib/jet`.
pub fn metallib_for(exe: &str) -> String {
    let dir = match exe.rsplit_once('/') {
        Some((d, _)) => d.to_string(),
        None => ".".to_string(),
    };
    let beside = format!("{}/{}", dir, METALLIB);
    let lib = format!("{}/../lib/jet/{}", dir, METALLIB);
    if !exists(&beside) && exists(&lib) { lib } else { beside }
}

fn copy_mode(from: &str, to: &str, mode: u32) -> Result<(), String> {
    let _ = std::fs::remove_file(to);
    std::fs::copy(from, to)
        .and_then(|_| std::fs::set_permissions(to, std::fs::Permissions::from_mode(mode)))
        .map_err(|e| format!("cannot write {}: {}", to, e))
}

fn rename(from: &str, to: &str) -> Result<(), String> {
    std::fs::rename(from, to).map_err(|e| format!("cannot replace {}: {}", to, e))
}

fn same_file(a: &str, b: &str) -> bool {
    let Ok(x) = std::crypto::sha256::file(a) else {
        return false;
    };
    let Ok(y) = std::crypto::sha256::file(b) else {
        return false;
    };
    x == y
}

/// Swaps in the new executable and kernel library, keeping both old files as `<file>.previous`.
pub fn swap_pair(fresh_exe: &str, fresh_lib: &str, exe: &str) -> Result<(), String> {
    let lib = metallib_for(exe);
    // Another `jet` got here first: keep its rollback copies.
    if same_file(fresh_exe, exe) && same_file(fresh_lib, &lib) {
        return Ok(());
    }
    let pid = std::process::id();
    let staged_exe = format!("{}.new.{}", exe, pid);
    let staged_lib = format!("{}.new.{}", lib, pid);
    let previous_exe = format!("{}.previous", exe);
    let previous_lib = format!("{}.previous", lib);
    let had_lib = exists(&lib);
    let result = copy_mode(fresh_exe, &staged_exe, 0o755)
        .and_then(|_| copy_mode(fresh_lib, &staged_lib, 0o644))
        .and_then(|_| copy_mode(exe, &previous_exe, 0o755))
        .and_then(|_| if had_lib { copy_mode(&lib, &previous_lib, 0o644) } else { Ok(()) })
        .and_then(|_| rename(&staged_lib, &lib))
        .and_then(|_| {
            let swapped = rename(&staged_exe, exe);
            if swapped.is_err() && had_lib {
                let _ = std::fs::copy(previous_lib.as_str(), lib.as_str());
            }
            swapped
        });
    let _ = std::fs::remove_file(staged_exe.as_str());
    let _ = std::fs::remove_file(staged_lib.as_str());
    result
}

/// Puts both previous files back.
pub fn rollback(exe: &str) -> Result<(), String> {
    let lib = metallib_for(exe);
    let previous_exe = format!("{}.previous", exe);
    let previous_lib = format!("{}.previous", lib);
    if !exists(&previous_exe) || !exists(&previous_lib) {
        return Err("there is no previous version to restore".to_string());
    }
    rename(&previous_lib, &lib)?;
    rename(&previous_exe, exe)
}

pub fn remove_rollback(exe: &str) {
    let _ = std::fs::remove_file(format!("{}.previous", exe).as_str());
    let _ = std::fs::remove_file(format!("{}.previous", metallib_for(exe)).as_str());
}

/// The rollback goes once the installed version has run a model, or after seven days.
pub fn rollback_expired(state: &UpdateState, running: &str, ran_model: bool, at: u64) -> bool {
    if state.installed_at == 0 {
        return false;
    }
    (ran_model && state.installed_version == running) || at > state.installed_at + ROLLBACK_DAYS * DAY
}

fn unpack(archive: &str, dir: &str) -> Result<(), String> {
    match Command::new("tar").args(["-xzf", archive, "-C", dir]).status() {
        Ok(s) => if s.success() { Ok(()) } else { Err("cannot unpack the release archive".to_string()) },
        Err(e) => Err(format!("cannot run tar: {}", e)),
    }
}

fn fetch_and_swap<F: Fn(&str, &str) -> Result<(), String>>(version: &str, exe: &str, dir: &str, fetch: F) -> Result<(), String> {
    let name = asset_name(version);
    let sums_file = format!("{}/SHA256SUMS", dir);
    let archive = format!("{}/{}", dir, name);
    fetch("SHA256SUMS", &sums_file)?;
    fetch(&name, &archive)?;
    let sums = std::fs::read_to_string(sums_file.as_str()).map_err(|e| format!("cannot read SHA256SUMS: {}", e))?;
    verify_download(&archive, &sums, &name)?;
    unpack(&archive, dir)?;
    // The files sit at the top of the archive or in one folder named after it.
    let mut root = dir.to_string();
    if !exists(&format!("{}/jet", root)) {
        root = format!("{}/{}", dir, name.trim_end_matches(".tar.gz"));
    }
    let fresh_exe = format!("{}/jet", root);
    let fresh_lib = format!("{}/{}", root, METALLIB);
    if !exists(&fresh_exe) || !exists(&fresh_lib) {
        return Err(format!("the release archive lacks jet or {}", METALLIB));
    }
    swap_pair(&fresh_exe, &fresh_lib, exe)
}

/// Downloads, verifies and installs a release; the temporary folder is removed either way.
pub fn install_release<F: Fn(&str, &str) -> Result<(), String>>(version: &str, exe: &str, work: &str, fetch: F) -> Result<(), String> {
    let dir = format!("{}/download-{}-{}", work, std::process::id(), now());
    std::fs::create_dir_all(dir.as_str()).map_err(|e| format!("cannot create {}: {}", dir, e))?;
    let result = fetch_and_swap(version, exe, &dir, fetch);
    let _ = std::fs::remove_dir_all(std::path::Path::new(dir.as_str()));
    result
}

fn current_exe() -> Result<String, String> {
    let path = std::env::current_exe().map_err(|e| format!("cannot locate the running program: {}", e))?;
    let shown = path.display().to_string();
    Ok(match std::fs::canonicalize(shown.as_str()) {
        Ok(p) => p.display().to_string(),
        Err(_) => shown,
    })
}

fn download_and_install(paths: &Paths, version: &str) -> Result<(), String> {
    let exe = current_exe()?;
    let repo = repository()?;
    let base = format!("https://github.com/{}/releases/download/v{}", repo, version);
    install_release(version, &exe, &paths.cache, |name: &str, out: &str| {
        curl(&format!("{}/{}", base, name), 600, out)?;
        Ok(())
    })?;
    let mut state = load_state(&paths.state());
    state.installed_at = now();
    state.installed_version = version.to_string();
    state.install_error = String::new();
    keep_state(&paths.state(), &state);
    Ok(())
}

/// The first answer from the terminal; None when input has ended.
fn ask(question: &str) -> Option<String> {
    print!("{}", question);
    let _ = std::io::stdout().flush();
    let mut line = String::new();
    match std::io::stdin().read_line(&mut line) {
        Ok(0) => None,
        Ok(_) => Some(line.trim().to_lowercase()),
        Err(_) => None,
    }
}

fn run_brew() -> Result<(), String> {
    match Command::new("brew").args(["upgrade", "jet"]).status() {
        Ok(s) => if s.success() { Ok(()) } else { Err("brew upgrade jet failed".to_string()) },
        Err(e) => Err(format!("cannot run brew: {}", e)),
    }
}

fn update(paths: &Paths, args: &Vec<String>) -> Result<i32, String> {
    let first = if args.is_empty() { String::new() } else { args[0].clone() };
    let mode = if args.len() > 1 { args[1].clone() } else { "status".to_string() };
    let usage = "usage: jet update [--check | --skip | --auto on|off|status | --rollback]";
    match first.as_str() {
        "--auto" if args.len() <= 2 => {
            match mode.as_str() {
                "on" => set_auto(paths, true)?,
                "off" => set_auto(paths, false)?,
                "status" => {}
                _ => {
                    eprintln!("{}", usage);
                    return Ok(2);
                }
            }
            let auto = load_config(&paths.settings()).auto_update;
            println!("automatic updates: {}", if auto { "on" } else { "off" });
            return Ok(0);
        }
        "--rollback" if args.len() == 1 => {
            rollback(&current_exe()?)?;
            // Auto-update must not put the version just rolled back straight in again.
            let mut config = load_config(&paths.settings());
            config.skipped_version = load_state(&paths.state()).installed_version;
            save_config(&paths.settings(), &config)?;
            println!("restored the previous version");
            return Ok(0);
        }
        // `--cached` is how the background update reuses the check that started it.
        "" | "--check" | "--skip" | "--cached" if args.len() <= 1 => {}
        _ => {
            eprintln!("{}", usage);
            return Ok(2);
        }
    }
    let background = first == "--cached";
    let cached = load_state(&paths.state());
    let mut state = if background && !check_due(&cached, now()) { cached } else { check_now(paths) };
    if !state.error.is_empty() {
        return Err(format!("update check failed: {}", state.error));
    }
    let newer = is_newer(&state.latest, VERSION);
    let mut config = load_config(&paths.settings());
    if first == "--check" {
        if !state.install_error.is_empty() {
            eprintln!("jet: last install failed: {}", state.install_error);
        }
        if newer {
            println!("jet {} available (you have {})", state.latest, VERSION);
            return Ok(10);
        }
        println!("jet {} is current", VERSION);
        return Ok(0);
    }
    if !newer {
        println!("jet {} is current", VERSION);
        return Ok(0);
    }
    if first == "--skip" {
        config.skipped_version = state.latest.clone();
        save_config(&paths.settings(), &config)?;
        println!("skipping {}", state.latest);
        return Ok(0);
    }
    if background && (!config.auto_update || config.skipped_version == state.latest) {
        return Ok(0);
    }
    println!("jet {} -> {}", VERSION, state.latest);
    for line in state.notes.lines().take(10) {
        println!("  {}", line);
    }
    let brew = current_exe()?.contains("/Cellar/");
    let interactive = !background && std::io::stdin().is_terminal() && std::io::stdout().is_terminal();
    if brew {
        println!("installed by Homebrew; the command is: brew upgrade jet");
    }
    if interactive {
        let answer = ask(&format!("Install {} now? [Y/n] ", state.latest));
        let yes = match answer {
            Some(a) => a.is_empty() || a == "y" || a == "yes",
            None => false,
        };
        if !yes {
            return Ok(0);
        }
    }
    let installed = if brew { run_brew() } else { download_and_install(paths, &state.latest) };
    if let Err(e) = installed {
        state.install_error = e.clone();
        keep_state(&paths.state(), &state);
        return Err(format!("update failed: {}", e));
    }
    println!("installed {}", state.latest);
    if interactive && !config.auto_update && !config.auto_prompted {
        let answer = ask("Install future updates automatically? [y/N] ").unwrap_or(String::new());
        set_auto(paths, answer == "y" || answer == "yes")?;
    }
    Ok(0)
}

/// `jet update ...`; returns the exit code.
pub fn run_update_cli(args: &Vec<String>) -> i32 {
    match paths().and_then(|p| update(&p, args)) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("jet: {}", e);
            1
        }
    }
}

/// Whether background checks and notices are allowed for this command.
pub fn notices_allowed(command: &str, tty: bool, ci: &str, opt_out: &str, disabled: bool) -> bool {
    command != "serve" && command != "update" && tty && ci.is_empty() && opt_out != "1" && !disabled
}

/// The notice to show now, if any: newer, not skipped, at most once a day per version.
pub fn notice_for(state: &UpdateState, config: &UpdateConfig, current: &str, at: u64) -> Option<String> {
    if !is_newer(&state.latest, current) || config.skipped_version == state.latest {
        return None;
    }
    if state.noticed_version == state.latest && at < state.noticed_at + DAY {
        return None;
    }
    Some(format!(
        "jet {} available (you have {}) · run: jet update\n\x1b[2mturn on automatic updates: jet update --auto on · skip: jet update --skip\x1b[0m",
        state.latest, current
    ))
}

/// Starts the background log again rather than letting it pass its limit.
pub fn bound_log(path: &str) {
    let size = match std::fs::metadata(path) {
        Ok(m) => m.len(),
        Err(_) => 0,
    };
    // Room is left for the few lines that one install writes.
    if size > LOG_LIMIT - 8192 {
        let _ = std::fs::remove_file(path);
    }
}

fn start_auto_update(paths: &Paths) -> Result<(), String> {
    let exe = current_exe()?;
    let log = paths.log();
    bound_log(&log);
    let out = std::fs::OpenOptions::new().create(true).append(true).open(log.as_str())
        .map_err(|e| format!("cannot open {}: {}", log, e))?;
    let err = out.try_clone().map_err(|e| format!("cannot open {}: {}", log, e))?;
    let mut cmd = Command::new("nice");
    cmd.arg(exe.as_str()).arg("update").arg("--cached");
    cmd.stdin(Stdio::null()).stdout(Stdio::from(out)).stderr(Stdio::from(err)).process_group(0);
    cmd.spawn().map_err(|e| format!("cannot start the background update: {}", e))?;
    Ok(())
}

/// Called after a command has finished well. Checks and speaks only when a person is at the terminal.
pub fn after_command(command: &str) {
    if command == "update" {
        return;
    }
    let Ok(paths) = paths() else {
        return;
    };
    let mut state = load_state(&paths.state());
    if let Ok(exe) = current_exe() {
        if rollback_expired(&state, VERSION, command == "run", now()) {
            remove_rollback(&exe);
            state.installed_at = 0;
            keep_state(&paths.state(), &state);
        }
    }
    let config = load_config(&paths.settings());
    let tty = std::io::stdout().is_terminal() && std::io::stderr().is_terminal();
    if !notices_allowed(command, tty, &env_or_empty("CI"), &env_or_empty("JET_NO_UPDATE_CHECK"), config.check_disabled) {
        return;
    }
    if check_due(&state, now()) {
        state = check_now(&paths);
        if config.auto_update && is_newer(&state.latest, VERSION) && config.skipped_version != state.latest {
            match start_auto_update(&paths) {
                Ok(_) => return,
                Err(e) => {
                    state.install_error = e;
                }
            }
        }
    }
    if let Some(text) = notice_for(&state, &config, VERSION, now()) {
        eprintln!("{}", text);
        state.noticed_at = now();
        state.noticed_version = state.latest.clone();
        keep_state(&paths.state(), &state);
    }
}
