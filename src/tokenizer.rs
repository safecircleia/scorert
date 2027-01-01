//! Byte-fallback BPE, matching Hugging Face `tokenizers` for the Gemma 3 and mmBERT vocabularies.
//! Every table is a sorted slice of the model file, searched in place.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::container::{Container, View};
use crate::{Error, Result};

const SPECIAL: u8 = 1;
const LSTRIP: u8 = 2;
const RSTRIP: u8 = 4;
const SPACE: &str = "▁";
/// A byte with no `<0xXX>` token.
const NO_TOKEN: u32 = u32::MAX;
/// The longest added token accepted; it bounds the work done at each position of the text.
const MAX_ADDED: usize = 256;

pub struct Tokenizer {
    offsets: View<u32>,
    bytes: View<u8>,
    sorted: View<u32>,
    merges: View<u32>,
    byte_ids: View<u32>,
    unk: u32,
    added: View<u32>,
    added_flags: View<u8>,
    /// First bytes that can start an added token.
    added_first: [bool; 256],
    max_added: usize,
    metaspace: bool,
}

fn bad() -> Error {
    Error::new("not a valid scorert model: inconsistent tokenizer tables")
}

impl Tokenizer {
    pub fn load(c: &Container) -> Result<Self> {
        let settings = &c.meta["tokenizer"];
        let metaspace = settings["metaspace"].as_bool().ok_or_else(bad)?;
        let unk = settings["unk"].as_u64().and_then(|u| u32::try_from(u).ok()).ok_or_else(bad)?;
        let vocab = c.rows("tok.str_offsets")?.checked_sub(1).ok_or_else(bad)?;
        let offsets = c.view::<u32>("tok.str_offsets", &[vocab + 1])?;
        let bytes = c.view::<u8>("tok.str_bytes", &[c.rows("tok.str_bytes")?])?;
        let sorted = c.view::<u32>("tok.sorted", &[c.rows("tok.sorted")?])?;
        let merges = c.view::<u32>("tok.merges", &[c.rows("tok.merges")?, 4])?;
        let byte_ids = c.view::<u32>("tok.byte_ids", &[256])?;
        let added_len = c.rows("tok.added")?;
        let added = c.view::<u32>("tok.added", &[added_len])?;
        let added_flags = c.view::<u8>("tok.added_flags", &[added_len])?;

        let in_vocab = |id: &u32| (*id as usize) < vocab;
        let monotonic = offsets.windows(2).all(|w| w[0] <= w[1]) && offsets[vocab] as usize <= bytes.len();
        if !monotonic
            || !sorted.iter().all(in_vocab)
            || !byte_ids.iter().all(|id| *id == NO_TOKEN || in_vocab(id))
            || !added.iter().all(in_vocab)
            || !merges.as_chunks::<4>().0.iter().all(|m| in_vocab(&m[3]))
            || !in_vocab(&unk)
        {
            return Err(bad());
        }
        let mut tokenizer = Tokenizer {
            offsets,
            bytes,
            sorted,
            merges,
            byte_ids,
            unk,
            added,
            added_flags,
            added_first: [false; 256],
            max_added: 0,
            metaspace,
        };
        for i in 0..tokenizer.added.len() {
            let token = tokenizer.token_bytes(tokenizer.added[i]);
            // Added tokens are matched byte for byte, so each must be whole characters: a partial one
            // would split the text in the middle of a character.
            if token.len() > MAX_ADDED || std::str::from_utf8(token).is_err() {
                return Err(bad());
            }
            let (first, len) = (token.first().copied().ok_or_else(bad)?, token.len());
            tokenizer.added_first[first as usize] = true;
            tokenizer.max_added = tokenizer.max_added.max(len);
        }
        Ok(tokenizer)
    }

    pub fn vocab_size(&self) -> usize {
        self.offsets.len() - 1
    }

    pub fn token_bytes(&self, id: u32) -> &[u8] {
        match self.offsets.get(id as usize..id as usize + 2) {
            Some(&[a, b]) => &self.bytes[a as usize..b as usize],
            _ => &[],
        }
    }

    fn id(&self, token: &[u8]) -> Option<u32> {
        let i = self.sorted.binary_search_by(|&id| self.token_bytes(id).cmp(token)).ok()?;
        Some(self.sorted[i])
    }

    /// The added token that is exactly `token`, with its flags.
    fn added_token(&self, token: &[u8]) -> Option<(u32, u8)> {
        let i = self.added.binary_search_by(|&id| self.token_bytes(id).cmp(token)).ok()?;
        Some((self.added[i], self.added_flags[i]))
    }

    fn merge(&self, left: u32, right: u32) -> Option<(u32, u32)> {
        let (rows, _) = self.merges.as_chunks::<4>();
        let i = rows.binary_search_by(|m| (m[0], m[1]).cmp(&(left, right))).ok()?;
        Some((rows[i][2], rows[i][3]))
    }

    /// Longest added token starting at byte `at`, skipping control tokens when they are not allowed.
    fn match_added(&self, text: &str, at: usize, allow_special: bool) -> Option<(u32, u8, usize)> {
        let rest = &text.as_bytes()[at..];
        if !self.added_first[rest[0] as usize] {
            return None;
        }
        (1..=self.max_added.min(rest.len())).rev().find_map(|len| {
            let (id, flags) = self.added_token(&rest[..len])?;
            (allow_special || flags & SPECIAL == 0).then_some((id, flags, len))
        })
    }

    /// Token ids of `text`, with no BOS or EOS added. With `allow_special` off, control tokens such as
    /// `<end_of_turn>` typed inside `text` are tokenized as ordinary characters.
    pub fn encode(&self, text: &str, allow_special: bool) -> Vec<u32> {
        let mut ids = Vec::new();
        let mut done = 0;
        let mut at = 0;
        while at < text.len() {
            let Some((id, flags, len)) =
                text.is_char_boundary(at).then(|| self.match_added(text, at, allow_special)).flatten()
            else {
                at += 1;
                continue;
            };
            let mut before = &text[done..at];
            if flags & LSTRIP != 0 {
                before = before.trim_end();
            }
            self.encode_segment(before, &mut ids);
            ids.push(id);
            at += len;
            if flags & RSTRIP != 0 {
                at = text.len() - text[at..].trim_start().len();
            }
            done = at;
        }
        self.encode_segment(&text[done..], &mut ids);
        ids
    }

    fn encode_segment(&self, segment: &str, ids: &mut Vec<u32>) {
        if segment.is_empty() {
            return;
        }
        let mut text = segment.replace(' ', SPACE);
        if !self.metaspace {
            self.bpe(&text, ids);
            return;
        }
        if !text.starts_with(SPACE) {
            text.insert_str(0, SPACE);
        }
        let mut start = 0;
        for (i, _) in text.match_indices(SPACE).skip(1) {
            self.bpe(&text[start..i], ids);
            start = i;
        }
        self.bpe(&text[start..], ids);
    }

    /// Merges the lowest-ranked adjacent pair first, leftmost on ties.
    fn bpe(&self, word: &str, ids: &mut Vec<u32>) {
        const NONE: usize = usize::MAX;
        let mut symbols = Vec::with_capacity(word.len());
        for c in word.chars() {
            let mut buf = [0; 4];
            let piece = c.encode_utf8(&mut buf).as_bytes();
            if let Some(id) = self.id(piece) {
                symbols.push(id);
            } else if piece.iter().all(|&b| self.byte_ids[b as usize] != NO_TOKEN) {
                symbols.extend(piece.iter().map(|&b| self.byte_ids[b as usize]));
            } else if symbols.last() != Some(&self.unk) {
                symbols.push(self.unk); // unknown characters fuse into one <unk>
            }
        }
        let n = symbols.len();
        let mut prev: Vec<usize> = (0..n).map(|i| if i == 0 { NONE } else { i - 1 }).collect();
        let mut next: Vec<usize> = (0..n).map(|i| if i + 1 == n { NONE } else { i + 1 }).collect();
        let mut alive = vec![true; n];
        let mut heap = BinaryHeap::new();
        let push = |heap: &mut BinaryHeap<_>, symbols: &[u32], left: usize, right: usize| {
            if let Some((rank, _)) = self.merge(symbols[left], symbols[right]) {
                heap.push(Reverse((rank, left)));
            }
        };
        for i in 0..n.saturating_sub(1) {
            push(&mut heap, &symbols, i, i + 1);
        }
        while let Some(Reverse((rank, left))) = heap.pop() {
            let right = next[left];
            if !alive[left] || right == NONE {
                continue;
            }
            // The entry is stale if the pair at `left` changed since it was pushed (ranks are unique).
            let Some((current, merged)) = self.merge(symbols[left], symbols[right]) else { continue };
            if current != rank {
                continue;
            }
            symbols[left] = merged;
            alive[right] = false;
            next[left] = next[right];
            if next[left] != NONE {
                prev[next[left]] = left;
                push(&mut heap, &symbols, left, next[left]);
            }
            if prev[left] != NONE {
                push(&mut heap, &symbols, prev[left], left);
            }
        }
        ids.extend((0..n).filter(|&i| alive[i]).map(|i| symbols[i]));
    }

    /// Text of generated tokens. Control tokens are dropped.
    pub fn decode(&self, ids: &[u32]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids)).into_owned()
    }

    /// The bytes of `ids` without control tokens; they may end inside a multi-byte character.
    pub fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        let mut out = Vec::new();
        for &id in ids {
            let token = self.token_bytes(id);
            if self.added_token(token).is_some_and(|(_, flags)| flags & SPECIAL != 0) {
                continue;
            }
            if let Some(byte) = self.byte_ids.iter().position(|&b| b == id) {
                out.push(byte as u8);
            } else {
                let text = String::from_utf8_lossy(token).replace(SPACE, " ");
                out.extend_from_slice(text.as_bytes());
            }
        }
        out
    }
}
