// SPDX-License-Identifier: Apache-2.0
// Continuous batching: one thread owns the engine, takes jobs from the server and gives each a slot.
// Prompts are read together, a chunk at a time between decode steps, so running answers keep moving.

use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::mpsc;
use std::sync::Arc;
use std::time::{Duration, Instant};
use crate::config::JetConfig;
use crate::gguf;
use crate::model_qwen4;
use crate::model_qwen4::{Engine, Picture};
use crate::sampler;
use crate::server::{GenerationEvent, Job, Usage};
use crate::tokenizer;
use crate::tokenizer::{Detokenizer, Tokenizer};
use crate::vision;

struct Active {
    job: Job,
    slot: usize,
    prompt_tokens: i64,
    cached: i64,
    completion: i64,
    decode_passes: i64,
    limit: i64,
    decoding: bool,
    text: Detokenizer,
    started: Instant,
    first: Option<Instant>,
}

struct Scheduler {
    cfg: JetConfig,
    tok: Tokenizer,
    stops: Vec<i64>,
    engine: Option<Engine>,
    active: Vec<Active>,
    waiting: Vec<Job>,
}

/// Runs until every sender of `inbox` is gone and all jobs are answered.
pub fn run(cfg: &JetConfig, inbox: mpsc::Receiver<Job>, ready: Arc<AtomicBool>) -> Result<(), String> {
    run_with_active(cfg, inbox, ready, Arc::new(AtomicI64::new(0)))
}

pub fn run_with_active(cfg: &JetConfig, inbox: mpsc::Receiver<Job>, ready: Arc<AtomicBool>, http_active: Arc<AtomicI64>) -> Result<(), String> {
    let cat = gguf::load(&cfg.model_path)?;
    let tok = tokenizer::from_gguf(&cat)?;
    let mut stops: Vec<i64> = Vec::new();
    for id in [
        cat.get_int("tokenizer.ggml.eos_token_id", -1), tok.id_of("<|im_end|>"), tok.id_of("<|endoftext|>"),
    ] {
        if id >= 0 && !stops.contains(&id) {
            stops.push(id);
        }
    }
    let engine = Engine::load(cfg)?;
    let mut s = Scheduler {
        cfg: cfg.clone(),
        tok: tok,
        stops: stops,
        engine: Some(engine),
        active: Vec::new(),
        waiting: Vec::new(),
    };
    ready.store(true, Ordering::SeqCst);
    let mut open = true;
    while open || !s.active.is_empty() || !s.waiting.is_empty() {
        let woke_idle = s.active.is_empty() && s.waiting.is_empty();
        if woke_idle {
            match s.wait(&inbox) {
                Some(job) => s.waiting.push(job),
                None => {
                    open = false;
                    continue;
                }
            }
        }
        while open {
            match inbox.try_recv() {
                Ok(job) => s.waiting.push(job),
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => open = false,
            }
        }
        // Coalesce simultaneous burst arrivals into one prefill_batch (0 us wait for 1-stream).
        if woke_idle && open {
            let target = std::cmp::min(http_active.load(Ordering::SeqCst), cfg.max_concurrent) as usize;
            if s.waiting.len() < target {
                let deadline = Instant::now() + Duration::from_millis(2);
                while s.waiting.len() < target && open && Instant::now() < deadline {
                    std::thread::sleep(Duration::from_micros(150));
                    while open {
                        match inbox.try_recv() {
                            Ok(job) => s.waiting.push(job),
                            Err(mpsc::TryRecvError::Empty) => break,
                            Err(mpsc::TryRecvError::Disconnected) => open = false,
                        }
                    }
                }
            }
        }
        if let Err(e) = s.turn() {
            // The engine's state is unknown after a failure: answer everyone and start afresh.
            for a in s.active.iter() {
                let _ = a.job.events.send(GenerationEvent::Error(e.clone()));
            }
            s.active.clear();
            s.unload();
        }
    }
    s.unload();
    Ok(())
}

impl Scheduler {
    /// Blocks for the next job; frees the model's memory when none comes for the configured time.
    fn wait(&mut self, inbox: &mpsc::Receiver<Job>) -> Option<Job> {
        if self.cfg.idle_release_sec > 0 && self.engine.is_some() {
            match inbox.recv_timeout(Duration::from_secs(self.cfg.idle_release_sec as u64)) {
                Ok(job) => return Some(job),
                Err(mpsc::RecvTimeoutError::Disconnected) => return None,
                Err(mpsc::RecvTimeoutError::Timeout) => self.unload(),
            }
        }
        inbox.recv().ok()
    }

    fn unload(&mut self) {
        if let Some(engine) = self.engine.take() {
            engine.close();
        }
    }

    /// Admits waiting jobs, reads one chunk of their prompts, then advances every running answer.
    fn turn(&mut self) -> Result<(), String> {
        self.drop_cancelled();
        let mut keep: Vec<Job> = Vec::new();
        for job in self.waiting.drain(..) {
            if job.request.count_only {
                match self.read(&job) {
                    Ok(Ok((prompt, _))) => {
                        let _ = job.events.send(GenerationEvent::Done(
                            "stop".to_string(),
                            Usage { prompt_tokens: prompt.len() as i64, completion_tokens: 0, cached_tokens: 0 },
                        ));
                    }
                    Ok(Err(e)) | Err(e) => {
                        let _ = job.events.send(GenerationEvent::Error(e));
                    }
                }
            } else {
                keep.push(job);
            }
        }
        self.waiting = keep;
        while !self.waiting.is_empty() && self.active.len() < self.cfg.max_concurrent as usize {
            let job = self.waiting.remove(0);
            self.admit(job)?;
        }
        let prompts: Vec<usize> = self.active.iter().filter(|a| !a.decoding).map(|a| a.slot).collect::<Vec<usize>>();
        if !prompts.is_empty() {
            let busy = prompts.len() < self.active.len();
            let read = self.engine()?.prefill_batch(&prompts, busy)?;
            for (slot, first) in read.iter() {
                if let Some(token) = first {
                    if let Some(i) = self.active.iter().position(|a| a.slot == *slot) {
                        self.active[i].decoding = true;
                        self.active[i].first = Some(Instant::now());
                    }
                    self.deliver(*slot, &vec![*token]);
                }
            }
        }
        let slots: Vec<usize> = self.active.iter().filter(|a| a.decoding).map(|a| a.slot).collect::<Vec<usize>>();
        if slots.is_empty() {
            return Ok(());
        }
        let width = self.engine()?.lanes();
        let mut from: usize = 0;
        while from < slots.len() {
            let to = std::cmp::min(slots.len(), from + width);
            let lanes = slots[from..to].to_vec();
            let fresh = self.engine()?.step(&lanes)?;
            for (i, tokens) in fresh.iter().enumerate() {
                self.deliver(lanes[i], tokens);
            }
            from = to;
        }
        Ok(())
    }

    fn engine(&mut self) -> Result<&mut Engine, String> {
        if self.engine.is_none() {
            self.engine = Some(Engine::load(&self.cfg)?);
        }
        match self.engine.as_mut() {
            Some(e) => Ok(e),
            None => Err("the engine is not loaded".to_string()),
        }
    }

    fn drop_cancelled(&mut self) {
        self.waiting.retain(|j| !j.cancel.load(Ordering::SeqCst));
        self.active.retain(|a| !a.job.cancel.load(Ordering::SeqCst));
    }

    /// The tokens of a request's prompt, with those of its images, and the images. The inner error is the request's own
    /// fault.
    fn read(&mut self, job: &Job) -> Result<Result<(Vec<i64>, Vec<Picture>), String>, String> {
        let prompt = self.tok.encode_segments(&job.request.prompt);
        let mut pictures: Vec<Picture> = Vec::new();
        if job.request.images.is_empty() {
            return Ok(Ok((prompt, pictures)));
        }
        let engine = self.engine()?;
        for url in job.request.images.iter() {
            match vision::decode_data_url(url).and_then(|bytes| engine.look(bytes)) {
                Ok(p) => pictures.push(p),
                Err(e) => return Ok(Err(e)),
            }
        }
        Ok(model_qwen4::with_pictures(&prompt, &mut pictures).map(|tokens| (tokens, pictures)))
    }

    fn admit(&mut self, job: Job) -> Result<(), String> {
        let (prompt, pictures) = match self.read(&job)? {
            Ok(x) => x,
            Err(e) => {
                let _ = job.events.send(GenerationEvent::Error(e));
                return Ok(());
            }
        };
        let room = self.engine()?.max_ctx() - prompt.len() as i64;
        if prompt.is_empty() || room < 1 {
            let _ = job.events.send(GenerationEvent::Error(format!(
                "the prompt has {} tokens; the context holds {}", prompt.len(), self.cfg.max_ctx
            )));
            return Ok(());
        }
        // The free slot that already holds most of the prompt, else the one that loses least.
        let mut best: usize = 0;
        let mut best_reuse: i64 = -1;
        for slot in 0..self.cfg.max_concurrent as usize {
            if self.active.iter().any(|a| a.slot == slot) {
                continue;
            }
            let reuse = self.engine()?.reusable(slot, &prompt, &pictures) as i64;
            if reuse > best_reuse {
                best = slot;
                best_reuse = reuse;
            }
        }
        let wanted = job.request.max_tokens;
        let n = prompt.len() as i64;
        let limit = if wanted < 0 || wanted > room { room } else { wanted };
        let cached = self.engine()?.start_with_limit(best, prompt, pictures, job.request.sampling.clone(), limit)?;
        self.active.push(Active {
            job: job,
            slot: best,
            prompt_tokens: n,
            cached: cached,
            completion: 0,
            decode_passes: 0,
            limit: limit,
            decoding: false,
            text: Detokenizer::new(),
            started: Instant::now(),
            first: None,
        });
        Ok(())
    }

    /// Sends new tokens of a slot's answer and ends it at a stop token or its length limit.
    fn deliver(&mut self, slot: usize, tokens: &Vec<i64>) {
        let i = match self.active.iter().position(|a| a.slot == slot) {
            Some(i) => i,
            None => return,
        };
        let mut reason = String::new();
        let mut text = String::new();
        let a = &mut self.active[i];
        if a.completion > 0 { a.decode_passes += 1; }
        for t in tokens.iter() {
            if a.completion >= a.limit {
                reason = "length".to_string();
                break;
            }
            a.completion += 1;
            if sampler::is_stop_token(*t, &self.stops) {
                reason = "stop".to_string();
                break;
            }
            text.push_str(&a.text.push(&self.tok, *t));
        }
        if reason.is_empty() && a.completion >= a.limit {
            reason = "length".to_string();
        }
        if !reason.is_empty() {
            text.push_str(&a.text.finish());
        }
        let mut gone = !text.is_empty() && a.job.events.send(GenerationEvent::Text(text)).is_err();
        if !reason.is_empty() {
            let usage = Usage { prompt_tokens: a.prompt_tokens, completion_tokens: a.completion, cached_tokens: a.cached };
            let _ = a.job.events.send(GenerationEvent::Done(reason, usage));
            gone = true;
        }
        if gone {
            let a = self.active.remove(i);
            self.report(&a);
        }
    }

    fn report(&self, a: &Active) {
        let first = match a.first {
            Some(t) => t,
            None => return,
        };
        let prompt = first.duration_since(a.started).as_secs_f64();
        let decode = first.elapsed().as_secs_f64();
        let speed = if decode > 0.0 { (a.completion - 1) as f64 / decode } else { 0.0 };
        let fresh = (a.prompt_tokens - a.cached) as f64;
        let mut line = format!(
            "jet: {}: prompt {} ({} cached) in {:.0} ms, {:.0} tok/s; output {} at {:.1} tok/s",
            a.job.request.id, a.prompt_tokens, a.cached, prompt * 1000.0, fresh / prompt, a.completion, speed
        );
        if let Some(e) = &self.engine {
            if e.drafting() && a.decode_passes > 0 {
                line.push_str(&format!(
                    "; {:.2} tokens per pass", (a.completion - 1) as f64 / a.decode_passes as f64
                ));
            }
        }
        eprintln!("{}", line);
    }
}
