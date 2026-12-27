// SPDX-License-Identifier: Apache-2.0
// N-gram suffix lookup: proposes the tokens that followed the latest earlier occurrence of the
// sequence's tail. An open-addressed table maps each 3-gram to the last position it ends at, and
// `prev` chains the older ones, so tokens can be rolled back exactly when a prefix is reused.

/// Shortest and longest tail a proposal is matched on.
const GRAM: usize = 3;
const LONGEST: usize = 8;
/// Earlier occurrences of the trailing 3-gram that are compared.
const RECENT: usize = 16;
const MIN_SLOTS: usize = 256;

/// One request's tokens, indexed by 3-gram. Positions in `table` and `prev` are stored plus one; 0 is none.
/// Holds fewer than 2^32 tokens.
pub struct LookupIndex {
    pub tokens: Vec<i64>,
    table: Vec<u32>,
    prev: Vec<u32>,
    /// Occupied slots; the table stays at most half full.
    keys: usize,
}

impl LookupIndex {
    pub fn new() -> LookupIndex {
        LookupIndex { tokens: Vec::new(), table: vec![0u32; MIN_SLOTS], prev: Vec::new(), keys: 0 }
    }

    pub fn clear(&mut self) {
        self.tokens.clear();
        self.prev.clear();
        self.table = vec![0u32; MIN_SLOTS];
        self.keys = 0;
    }

    /// The slot of the 3-gram ending at `pos`.
    fn slot(&self, pos: usize) -> usize {
        self.slot_of(self.tokens[pos - 2], self.tokens[pos - 1], self.tokens[pos])
    }

    /// The slot of a 3-gram: the one that holds it, else the empty one it goes to.
    fn slot_of(&self, a: i64, b: i64, c: i64) -> usize {
        let mut h = (a as u64).wrapping_mul(0x9E3779B97F4A7C15)
            ^ (b as u64).wrapping_mul(0xBF58476D1CE4E5B9)
            ^ (c as u64).wrapping_mul(0x94D049BB133111EB);
        h ^= h >> 32;
        let mask = self.table.len() - 1;
        let mut at = h as usize & mask;
        loop {
            let head = self.table[at] as usize;
            if head == 0 {
                return at;
            }
            let p = head - 1;
            if self.tokens[p] == c && self.tokens[p - 1] == b && self.tokens[p - 2] == a {
                return at;
            }
            at = (at + 1) & mask;
        }
    }

    fn index(&mut self, pos: usize) {
        let at = self.slot(pos);
        let head = self.table[at];
        if head == 0 {
            self.keys += 1;
        }
        self.prev[pos] = head;
        self.table[at] = pos as u32 + 1;
    }

    /// Makes room for `len` tokens. Re-indexing in position order keeps keys inserted in order of
    /// first occurrence, which `truncate` relies on.
    fn grow(&mut self, len: usize) {
        let mut slots = self.table.len();
        while slots < len * 2 {
            slots *= 2;
        }
        if slots == self.table.len() {
            return;
        }
        self.table = vec![0u32; slots];
        self.keys = 0;
        for pos in (GRAM - 1)..self.prev.len() {
            self.index(pos);
        }
    }

    /// Appends a token and indexes the 3-gram that ends with it.
    pub fn push(&mut self, token: i64) {
        if (self.keys + 1) * 2 > self.table.len() {
            self.grow(self.tokens.len() + 1);
        }
        let pos = self.tokens.len();
        self.tokens.push(token);
        self.prev.push(0);
        if pos >= GRAM - 1 {
            self.index(pos);
        }
    }

    /// Appends a prompt or an accepted batch.
    pub fn extend(&mut self, toks: &[i64]) {
        self.tokens.reserve(toks.len());
        self.prev.reserve(toks.len());
        self.grow(self.tokens.len() + toks.len());
        for t in toks {
            self.push(*t);
        }
    }

    /// Forgets the tokens from `len` on.
    pub fn truncate(&mut self, len: usize) {
        if len >= self.tokens.len() {
            return;
        }
        // Newest first: emptying a slot then never cuts the probe path of an older key.
        let mut pos = self.tokens.len();
        while pos > len && pos >= GRAM {
            pos -= 1;
            let at = self.slot(pos);
            self.table[at] = self.prev[pos];
            if self.prev[pos] == 0 {
                self.keys -= 1;
            }
        }
        self.tokens.truncate(len);
        self.prev.truncate(len);
    }

    /// Up to `max_len` tokens that followed the best earlier match of the tail: the longest suffix (3 to 8
    /// tokens) among the recent occurrences of the last 3-gram, the latest on a tie. Empty without one.
    pub fn propose(&self, max_len: usize) -> Vec<i64> {
        let n = self.tokens.len();
        if n < GRAM {
            return Vec::new();
        }
        self.follow(self.prev[n - 1], n, self.tokens[n - 1], max_len)
    }

    /// What `propose` would give after `push(next)`, without changing the index.
    pub fn propose_with_next(&self, next: i64, max_len: usize) -> Vec<i64> {
        self.propose_with_next_match(next, max_len).0
    }

    /// Like `propose_with_next`, also returning the matched suffix length (0 when none matched).
    pub fn propose_with_next_match(&self, next: i64, max_len: usize) -> (Vec<i64>, usize) {
        let n = self.tokens.len();
        if n + 1 < GRAM {
            return (Vec::new(), 0);
        }
        let at = self.slot_of(self.tokens[n - 2], self.tokens[n - 1], next);
        self.follow_match(self.table[at], n + 1, next, max_len)
    }

    fn follow(&self, head: u32, n: usize, last: i64, max_len: usize) -> Vec<i64> {
        self.follow_match(head, n, last, max_len).0
    }

    /// The proposals for a sequence of `n` tokens that ends with `last`, the ones before it being the first of `tokens`.
    /// `head` is the latest earlier occurrence of its last 3-gram, as `table` has it.
    fn follow_match(&self, head: u32, n: usize, last: i64, max_len: usize) -> (Vec<i64>, usize) {
        let end = n - 1;
        let mut next = head as usize;
        let mut best: usize = 0;
        let mut best_len: usize = 0;
        for _ in 0..RECENT {
            if next == 0 {
                break;
            }
            let p = next - 1;
            let mut len = GRAM;
            while len < LONGEST && len <= p && self.tokens[p - len] == self.tokens[end - len] {
                len += 1;
            }
            if len > best_len {
                best = p;
                best_len = len;
                if len == LONGEST {
                    break;
                }
            }
            next = self.prev[p] as usize;
        }
        if best_len == 0 {
            return (Vec::new(), 0);
        }
        let from = best + 1;
        let to = from + max_len.min(n - from);
        let mut out = self.tokens[from..to.min(end)].to_vec();
        if to == n && to > from {
            out.push(last);
        }
        (out, best_len)
    }
}

/// Adds a chain of tokens to a tree of proposals, along the rows that already have them, up to `most` proposals. Parents
/// count from 1; 0 is the token before the first proposal.
pub fn graft(proposals: &mut Vec<i64>, parents: &mut Vec<i64>, chain: &Vec<i64>, most: usize) {
    let mut parent: i64 = 0;
    for token in chain.iter() {
        match (0..proposals.len()).find(|i| parents[*i] == parent && proposals[*i] == *token) {
            Some(i) => parent = i as i64 + 1,
            None => {
                if proposals.len() >= most {
                    return;
                }
                proposals.push(*token);
                parents.push(parent);
                parent = proposals.len() as i64;
            }
        }
    }
}

/// Like `graft`, but when the tree is already at `most` proposals and a chain token has higher calibrated
/// probability than the weakest leaf in the tree, evicts that leaf (keeping parents before children) so
/// strong n-gram matches are not starved by low-probability draft leaves.
pub fn graft_priority(
    proposals: &mut Vec<i64>,
    parents: &mut Vec<i64>,
    odds: &mut Vec<f64>,
    chain: &Vec<i64>,
    base_prob: f64,
    decay: f64,
    most: usize,
) {
    while odds.len() < proposals.len() {
        odds.push(0.0);
    }
    let mut parent: i64 = 0;
    let mut prob = base_prob;
    for token in chain.iter() {
        match (0..proposals.len()).find(|i| parents[*i] == parent && proposals[*i] == *token) {
            Some(i) => {
                if prob > odds[i] {
                    odds[i] = prob;
                }
                parent = i as i64 + 1;
            }
            None => {
                if proposals.len() >= most {
                    let n = proposals.len();
                    let mut has_child = vec![false; n];
                    for p in parents.iter() {
                        if *p > 0 && (*p as usize) <= n {
                            has_child[*p as usize - 1] = true;
                        }
                    }
                    let mut victim: Option<usize> = None;
                    let mut worst = prob;
                    for i in 0..n {
                        if !has_child[i] && (i as i64 + 1) != parent && odds[i] < worst {
                            worst = odds[i];
                            victim = Some(i);
                        }
                    }
                    match victim {
                        Some(v) => {
                            let removed_id = v as i64 + 1;
                            proposals.remove(v);
                            parents.remove(v);
                            odds.remove(v);
                            for p in parents.iter_mut() {
                                if *p > removed_id {
                                    *p -= 1;
                                }
                            }
                            if parent > removed_id {
                                parent -= 1;
                            }
                        }
                        None => return,
                    }
                }
                proposals.push(*token);
                parents.push(parent);
                odds.push(prob);
                parent = proposals.len() as i64;
            }
        }
        prob *= decay;
    }
}

#[cfg(test)]
mod tests {
    use super::{graft, LookupIndex};

    #[test]
    fn propose_with_next_equals_push_then_propose() {
        let mut index = LookupIndex::new();
        assert!(index.propose_with_next(1, 8).is_empty());
        let mut x: u64 = 11;
        let mut found = 0;
        for _ in 0..2000 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let next = (x >> 40 & 3) as i64;
            let max_len = (x >> 50) as usize % 10;
            let ahead = index.propose_with_next(next, max_len);
            let before = index.tokens.len();
            index.push(next);
            assert_eq!(before + 1, index.tokens.len());
            assert_eq!(ahead, index.propose(max_len));
            found += ahead.len();
        }
        assert!(found > 0);
    }

    #[test]
    fn propose_with_next_may_end_with_next() {
        let mut index = LookupIndex::new();
        index.extend(&[7, 7, 7]);
        assert_eq!(index.propose_with_next(7, 8), vec![7]);
        assert_eq!(index.tokens, vec![7, 7, 7]);
    }

    #[test]
    fn graft_shares_rows_and_keeps_parents_first() {
        // 0 -> 5 -> 6, 0 -> 8
        let mut proposals: Vec<i64> = vec![5, 6, 8];
        let mut parents: Vec<i64> = vec![0, 1, 0];
        graft(&mut proposals, &mut parents, &vec![5, 9, 6], 15);
        assert_eq!(proposals, vec![5, 6, 8, 9, 6]);
        assert_eq!(parents, vec![0, 1, 0, 1, 4]);
        // All there already, then no room.
        graft(&mut proposals, &mut parents, &vec![5, 9, 6], 5);
        graft(&mut proposals, &mut parents, &vec![8, 1], 5);
        assert_eq!(proposals.len(), 5);
        assert!(parents.iter().enumerate().all(|x| *x.1 <= x.0 as i64));
        // Without a draft it is a chain.
        let mut proposals: Vec<i64> = Vec::new();
        let mut parents: Vec<i64> = Vec::new();
        graft(&mut proposals, &mut parents, &vec![1, 2, 3, 4], 3);
        assert_eq!(proposals, vec![1, 2, 3]);
        assert_eq!(parents, vec![0, 1, 2]);
    }
}
