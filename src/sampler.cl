// SPDX-License-Identifier: Apache-2.0
// Token sampling: greedy, temperature, top-k, top-p, min-p, repetition penalty and stop matching.

#[derive(Clone, Debug)]
pub struct SamplingParams {
    pub temperature: f64,
    pub top_k: i64,
    pub top_p: f64,
    pub min_p: f64,
    pub repeat_penalty: f64,
    pub frequency_penalty: f64,
    pub presence_penalty: f64,
    pub repeat_last_n: i64,
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> SamplingParams {
        SamplingParams {
            temperature: 1.0,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
            repeat_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            repeat_last_n: 64,
            seed: 1,
        }
    }
}

impl SamplingParams {
    pub fn has_penalties(&self) -> bool {
        (self.repeat_penalty != 1.0 && self.repeat_penalty > 0.0)
            || self.frequency_penalty != 0.0
            || self.presence_penalty != 0.0
    }
}

/// xorshift64*: the same seed gives the same tokens.
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng { state: if seed == 0 { 0x9E3779B97F4A7C15 } else { seed } }
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }

    /// Uniform in [0, 1).
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / 9007199254740992.0
    }
}

pub struct Sampler {
    pub params: SamplingParams,
    rng: Rng,
}

/// Index of the largest logit; the first one wins a tie.
pub fn argmax(logits: &[f32]) -> i64 {
    let mut best: i64 = 0;
    let mut top = f32::NEG_INFINITY;
    for i in 0..logits.len() {
        if logits[i] > top {
            top = logits[i];
            best = i as i64;
        }
    }
    best
}

fn less(a: (f64, i64), b: (f64, i64)) -> bool {
    // Min-heap order: the weakest candidate first; a later id is weaker on a tie.
    a.0 < b.0 || (a.0 == b.0 && a.1 > b.1)
}

fn sift_down(h: &mut Vec<(f64, i64)>, mut i: usize) {
    let n = h.len();
    loop {
        let mut m = i;
        let l = 2 * i + 1;
        if l < n && less(h[l], h[m]) {
            m = l;
        }
        if l + 1 < n && less(h[l + 1], h[m]) {
            m = l + 1;
        }
        if m == i {
            return;
        }
        h.swap(m, i);
        i = m;
    }
}

impl Sampler {
    pub fn new(params: SamplingParams) -> Sampler {
        let rng = Rng::new(params.seed);
        Sampler { params: params, rng: rng }
    }

    /// `recent` holds the generated ids so far, newest last.
    pub fn sample(&mut self, logits: &[f32], recent: &[i64]) -> i64 {
        let n = logits.len();
        let penalty = self.params.repeat_penalty;
        let freq = self.params.frequency_penalty;
        let pres = self.params.presence_penalty;
        let has_rp = penalty != 1.0 && penalty > 0.0;
        let has_fp = freq != 0.0 || pres != 0.0;
        let mut counts: std::collections::HashMap<i64, i64> = std::collections::HashMap::new();
        if has_rp || has_fp {
            let window = if self.params.repeat_last_n < 0 { recent.len() } else { self.params.repeat_last_n as usize };
            let from = if recent.len() > window { recent.len() - window } else { 0 };
            for i in from..recent.len() {
                let c = counts.get(&recent[i]).copied().unwrap_or(0);
                counts.insert(recent[i], c + 1);
            }
        }
        let greedy = self.params.temperature <= 0.0;
        // Top-k of 0 means no limit; 4096 candidates cover any practical top-p.
        let k: usize = if greedy {
            1
        } else if self.params.top_k <= 0 {
            std::cmp::min(n, 4096)
        } else {
            std::cmp::min(n, self.params.top_k as usize)
        };
        let mut heap: Vec<(f64, i64)> = Vec::new();
        for i in 0..n {
            let mut v = logits[i] as f64;
            if let Some(&cnt) = counts.get(&(i as i64)) {
                if has_rp {
                    v = if v > 0.0 { v / penalty } else { v * penalty };
                }
                if has_fp {
                    v -= freq * (cnt as f64) + pres;
                }
            }
            if heap.len() < k {
                heap.push((v, i as i64));
                if heap.len() == k {
                    let mut j = k / 2 + 1;
                    while j > 0 {
                        j -= 1;
                        sift_down(&mut heap, j);
                    }
                }
            } else if v > heap[0].0 {
                heap[0] = (v, i as i64);
                sift_down(&mut heap, 0);
            }
        }
        if heap.is_empty() {
            return 0;
        }
        heap.sort_by(|a, b| {
            if less(*a, *b) {
                std::cmp::Ordering::Greater
            } else if less(*b, *a) {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        });
        if greedy {
            return heap[0].1;
        }
        let top = heap[0].0;
        let t = self.params.temperature;
        let mut probs: Vec<f64> = Vec::new();
        let mut sum: f64 = 0.0;
        for c in heap.iter() {
            let p = ((c.0 - top) / t).exp();
            probs.push(p);
            sum += p;
        }
        let mut keep: usize = probs.len();
        if self.params.top_p < 1.0 {
            let mut acc: f64 = 0.0;
            for i in 0..probs.len() {
                acc += probs[i] / sum;
                if acc >= self.params.top_p {
                    keep = i + 1;
                    break;
                }
            }
        }
        if self.params.min_p > 0.0 {
            // probs[0] is 1, so min-p compares directly.
            while keep > 1 && probs[keep - 1] < self.params.min_p {
                keep -= 1;
            }
        }
        let mut total: f64 = 0.0;
        for i in 0..keep {
            total += probs[i];
        }
        let mut r = self.rng.next_f64() * total;
        for i in 0..keep {
            r -= probs[i];
            if r <= 0.0 {
                return heap[i].1;
            }
        }
        heap[keep - 1].1
    }
}

/// Holds back text that could begin a stop sequence and cuts at the first match.
pub struct StopMatcher {
    stops: Vec<String>,
    pending: String,
    pub matched: Option<String>,
}

impl StopMatcher {
    pub fn new(stops: Vec<String>) -> StopMatcher {
        let stops = stops.into_iter().filter(|s| !s.is_empty()).collect::<Vec<String>>();
        StopMatcher { stops: stops, pending: String::new(), matched: None }
    }

    /// Returns the text that is safe to send.
    pub fn push(&mut self, text: &str) -> String {
        if self.matched.is_some() {
            return String::new();
        }
        self.pending.push_str(text);
        let mut cut: Option<usize> = None;
        for s in self.stops.iter() {
            if let Some((before, _)) = self.pending.split_once(s.as_str()) {
                let at = before.len();
                let earlier = match cut {
                    Some(c) => at < c,
                    None => true,
                };
                if earlier {
                    cut = Some(at);
                    self.matched = Some(s.clone());
                }
            }
        }
        if let Some(at) = cut {
            let out = self.pending[..at].to_string();
            self.pending = String::new();
            return out;
        }
        let mut hold: usize = 0;
        for s in self.stops.iter() {
            let mut n = std::cmp::min(s.len() - 1, self.pending.len());
            while n > hold {
                if s.is_char_boundary(n) && self.pending.ends_with(&s[..n]) {
                    hold = n;
                    break;
                }
                n -= 1;
            }
        }
        let at = self.pending.len() - hold;
        let out = self.pending[..at].to_string();
        self.pending = self.pending[at..].to_string();
        out
    }

    pub fn finish(&mut self) -> String {
        let out = self.pending.clone();
        self.pending = String::new();
        out
    }
}

pub fn is_stop_token(id: i64, stop_ids: &Vec<i64>) -> bool {
    stop_ids.contains(&id)
}
