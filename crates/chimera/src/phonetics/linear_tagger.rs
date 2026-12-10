//! A tiny averaged-perceptron sequence tagger shared by every language front end.
//!
//! The weight table is the same layout as the English POS model (`CPOS`) and the character
//! taggers (`LTAG`): a 12-byte header and one sorted record per feature, `hash: u64` then `n_tags`
//! of `i8` weights. Argmax ignores the global scale. The bytes may be compiled in
//! (`from_static`) or loaded at runtime (`parse`) from `public/data/nlp-*.bin.gz`, so a language
//! the page is not speaking does not sit in the wasm module.
//!
//! Character features (Chinese and Japanese segmentation) are hashed the same way in
//! `tools/train_seq_tagger.py`. English keeps its own word features and only shares the table.

/// FNV-1a 64, the same function the trainers hash feature strings with.
pub const FNV_OFFSET: u64 = 14695981039346656037;
pub const FNV_PRIME: u64 = 1099511628211;

pub fn fnv_hash(s: &str) -> u64 {
    fnv_feed(FNV_OFFSET, s.as_bytes())
}

pub fn fnv_feed(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

fn hash_kv(key: &str, val: &str) -> u64 {
    fnv_feed(fnv_feed(FNV_OFFSET, key.as_bytes()), val.as_bytes())
}

fn hash_bi(key: &str, a: &str, b: &str) -> u64 {
    let mut h = fnv_feed(FNV_OFFSET, key.as_bytes());
    h = fnv_feed(h, a.as_bytes());
    h = fnv_feed(h, b"|");
    fnv_feed(h, b.as_bytes())
}

enum Store {
    Static(&'static [u8]),
    Owned(Vec<u8>),
}

pub struct LinearModel {
    store: Store,
    n_tags: usize,
    n_features: usize,
}

impl LinearModel {
    pub fn from_static(bytes: &'static [u8]) -> Result<Self, String> {
        let (n_tags, n_features) = validate(bytes)?;
        Ok(Self { store: Store::Static(bytes), n_tags, n_features })
    }

    pub fn parse(bytes: Vec<u8>) -> Result<Self, String> {
        let (n_tags, n_features) = validate(&bytes)?;
        Ok(Self { store: Store::Owned(bytes), n_tags, n_features })
    }

    pub fn n_tags(&self) -> usize {
        self.n_tags
    }

    pub fn n_features(&self) -> usize {
        self.n_features
    }

    pub fn scale(&self) -> f32 {
        let b = self.bytes();
        f32::from_le_bytes([b[8], b[9], b[10], b[11]])
    }

    fn bytes(&self) -> &[u8] {
        match &self.store {
            Store::Static(s) => s,
            Store::Owned(v) => v,
        }
    }

    pub fn add(&self, scores: &mut [i32], hash: u64) {
        let Some(w) = self.weights(hash) else { return };
        let n = self.n_tags.min(scores.len());
        for t in 0..n {
            scores[t] += w[t] as i8 as i32;
        }
    }

    pub fn argmax(&self, hashes: &[u64]) -> usize {
        let mut scores = vec![0i32; self.n_tags];
        for h in hashes {
            self.add(&mut scores, *h);
        }
        let mut best = 0usize;
        let mut bv = scores.first().copied().unwrap_or(0);
        for (t, s) in scores.iter().enumerate().skip(1) {
            if *s > bv {
                best = t;
                bv = *s;
            }
        }
        best
    }

    fn weights(&self, hash: u64) -> Option<&[u8]> {
        let b = self.bytes();
        let rec = 8 + self.n_tags;
        let mut lo = 0usize;
        let mut hi = self.n_features;
        while lo < hi {
            let mid = (lo + hi) / 2;
            let off = 12 + mid * rec;
            let h = u64::from_le_bytes(b[off..off + 8].try_into().unwrap());
            match h.cmp(&hash) {
                std::cmp::Ordering::Equal => return Some(&b[off + 8..off + rec]),
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
            }
        }
        None
    }
}

fn validate(bytes: &[u8]) -> Result<(usize, usize), String> {
    if bytes.len() < 12 {
        return Err("tagger model is shorter than its header".into());
    }
    if &bytes[..4] != b"CPOS" && &bytes[..4] != b"LTAG" {
        return Err("tagger model has an unknown header".into());
    }
    if bytes[4] != 1 {
        return Err("tagger model version is not 1".into());
    }
    let n_tags = bytes[5] as usize;
    let n_features = u16::from_le_bytes([bytes[6], bytes[7]]) as usize;
    if n_tags == 0 || n_tags > 64 {
        return Err(format!("tagger model has {n_tags} tags"));
    }
    let need = 12 + n_features * (8 + n_tags);
    if bytes.len() != need {
        return Err(format!("tagger model is {} bytes, the header says {need}", bytes.len()));
    }
    Ok((n_tags, n_features))
}

fn ctype(c: char) -> &'static str {
    let u = c as u32;
    if matches!(u, 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF) {
        "C"
    } else if (0x3040..=0x309F).contains(&u) {
        "H"
    } else if (0x30A0..=0x30FF).contains(&u) || (0xFF66..=0xFF9D).contains(&u) {
        "K"
    } else if c.is_ascii_digit() {
        "D"
    } else if c.is_ascii_alphabetic() {
        "A"
    } else {
        "O"
    }
}

fn at<'a>(toks: &'a [String], i: usize, end: &'a str) -> &'a str {
    if i < toks.len() { toks[i].as_str() } else { end }
}

fn char_feats(toks: &[String], i: usize, prev: &str, prev2: &str) -> Vec<u64> {
    let c = at(toks, i, "</s>");
    let p1 = if i > 0 { at(toks, i - 1, "<s>") } else { "<s>" };
    let p2 = if i > 1 { at(toks, i - 2, "<s>") } else { "<s>" };
    let n1 = at(toks, i + 1, "</s>");
    let n2 = at(toks, i + 2, "</s>");
    let ty = if i < toks.len() { ctype(toks[i].chars().next().unwrap_or('\0')) } else { "X" };
    let pty = if i > 0 { ctype(toks[i - 1].chars().next().unwrap_or('\0')) } else { "X" };
    let nty = if i + 1 < toks.len() { ctype(toks[i + 1].chars().next().unwrap_or('\0')) } else { "X" };
    vec![
        fnv_hash("bias"),
        hash_kv("c=", c),
        hash_kv("p1=", p1),
        hash_kv("p2=", p2),
        hash_kv("n1=", n1),
        hash_kv("n2=", n2),
        hash_bi("pp=", p1, c),
        hash_bi("nn=", c, n1),
        hash_kv("ty=", ty),
        hash_kv("pty=", pty),
        hash_kv("nty=", nty),
        hash_kv("pt=", prev),
        hash_kv("pt2=", prev2),
    ]
}

/// Greedy left-to-right tags. `names` is the tag column order the model was trained with.
pub fn tag_chars(model: &LinearModel, chars: &[char], names: &[&str]) -> Vec<usize> {
    let toks: Vec<String> = chars.iter().map(|c| c.to_string()).collect();
    let mut tags = Vec::with_capacity(toks.len());
    let mut prev = "NONE";
    let mut prev2 = "NONE";
    for i in 0..toks.len() {
        let feats = char_feats(&toks, i, prev, prev2);
        let mut best = model.argmax(&feats);
        if best >= names.len() {
            best = 0;
        }
        tags.push(best);
        prev2 = prev;
        prev = names[best];
    }
    tags
}

/// Last character of each word. `b` begins a word, `e` ends one, `s` is a one-character word.
/// A stray tag is its own word, and the last character is always an end.
pub fn word_ends(tags: &[usize], b: usize, e: usize, s: usize) -> Vec<bool> {
    let n = tags.len();
    let mut ends = vec![false; n];
    let mut i = 0;
    while i < n {
        let t = tags[i];
        if t == s {
            ends[i] = true;
            i += 1;
            continue;
        }
        if t == b {
            let mut j = i;
            while j + 1 < n {
                let nt = tags[j + 1];
                if nt == b || nt == s {
                    break;
                }
                j += 1;
                if tags[j] == e {
                    break;
                }
            }
            ends[j] = true;
            i = j + 1;
            continue;
        }
        ends[i] = true;
        i += 1;
    }
    if n > 0 {
        ends[n - 1] = true;
    }
    ends
}
