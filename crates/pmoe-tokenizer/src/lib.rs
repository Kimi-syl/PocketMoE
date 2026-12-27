//! Qwen4 byte-level BPE. The caller explicitly chooses whether to parse controls.
use anyhow::{Context, Result, bail, ensure};
use fancy_regex::Regex;
use pmoe_format::{Archive, Value};
use serde_json::Value as Json;
use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
};

const SPLIT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
fn alphabet() -> [char; 256] {
    let mut extra = 256;
    std::array::from_fn(|i| match i {
        33..=126 | 161..=172 | 174..=255 => i as u8 as char,
        _ => {
            extra += 1;
            char::from_u32(extra - 1).unwrap()
        }
    })
}

pub struct Tokenizer {
    split: Regex,
    alphabet: [char; 256],
    ids: HashMap<String, u32>,
    controls: Vec<(String, u32)>,
    pieces: Vec<Vec<u8>>,
    merges: HashMap<(u32, u32), (usize, u32)>,
    pub eos: u32,
}
impl Tokenizer {
    pub fn load(file: &Archive) -> Result<Self> {
        ensure!(
            file.text("tokenizer.ggml.model")? == "gpt2"
                && file.text("tokenizer.ggml.pre")? == "qwen4",
            "expected Qwen4 BPE"
        );
        let strings = |key: &str| match file.meta.get(key) {
            Some(Value::Strings(s)) => Ok(s),
            _ => bail!("missing {key}"),
        };
        let words = strings("tokenizer.ggml.tokens")?;
        let types = file.ints("tokenizer.ggml.token_type")?;
        ensure!(words.len() == types.len(), "incorrect vocabulary length");
        let alphabet = alphabet();
        let reverse: HashMap<_, _> = alphabet
            .iter()
            .enumerate()
            .map(|(i, &ch)| (ch, i as u8))
            .collect();
        let mut ids = HashMap::with_capacity(words.len());
        let mut pieces = Vec::with_capacity(words.len());
        let mut controls = vec![];
        for (idx, (word, &ty)) in words.iter().zip(types).enumerate() {
            ensure!(!word.is_empty(), "empty piece {idx}");
            if matches!(ty, 3 | 4) {
                controls.push((word.clone(), idx as u32));
                pieces.push(word.as_bytes().to_vec());
            } else {
                ids.insert(word.clone(), idx as u32);
                pieces.push(
                    word.chars()
                        .map(|c| {
                            reverse
                                .get(&c)
                                .copied()
                                .with_context(|| format!("invalid byte in {word}"))
                        })
                        .collect::<Result<_>>()?,
                );
            }
        }
        controls.sort_unstable_by_key(|(s, _)| Reverse(s.len()));
        let mut merges = HashMap::new();
        for (rank, m) in strings("tokenizer.ggml.merges")?.iter().enumerate() {
            let (a, b) = m.split_once(' ').context("invalid BPE pair")?;
            if let (Some(&left), Some(&right), Some(&new)) =
                (ids.get(a), ids.get(b), ids.get(&format!("{a}{b}")))
            {
                merges.entry((left, right)).or_insert((rank, new));
            }
        }
        let eos = file.int("tokenizer.ggml.eos_token_id")?.try_into()?;
        ensure!((eos as usize) < pieces.len(), "eos outside vocabulary");
        Ok(Self {
            split: Regex::new(SPLIT)?,
            alphabet,
            ids,
            pieces,
            controls,
            merges,
            eos,
        })
    }
    pub fn piece(&self, id: u32) -> Result<&[u8]> {
        Ok(self.pieces.get(id as usize).context("unknown token")?)
    }
    fn word(&self, word: &str, out: &mut Vec<u32>) -> Result<()> {
        let key: String = word.bytes().map(|b| self.alphabet[b as usize]).collect();
        if let Some(&id) = self.ids.get(&key) {
            out.push(id);
            return Ok(());
        }
        // Stable byte positions break equal-rank ties. Only adjacent pairs
        // change after a merge. Stale heap entries are discarded on pop.
        let mut ids = key
            .chars()
            .map(|c| {
                self.ids
                    .get(c.encode_utf8(&mut [0; 4]))
                    .copied()
                    .context("missing byte token")
            })
            .collect::<Result<Vec<_>>>()?;
        let n = ids.len();
        let mut prev: Vec<_> = (0..n).map(|i| i.checked_sub(1).unwrap_or(n)).collect();
        let mut next: Vec<_> = (1..=n).collect();
        let mut heap = BinaryHeap::new();
        let add = |heap: &mut BinaryHeap<_>, i: usize, j: usize, ids: &[u32]| {
            if i < n
                && j < n
                && let Some(&(rank, new)) = self.merges.get(&(ids[i], ids[j]))
            {
                heap.push(Reverse((rank, i, j, ids[i], ids[j], new)));
            }
        };
        for i in 0..n {
            add(&mut heap, i, i + 1, &ids)
        }
        while let Some(Reverse((_, i, j, a, b, new))) = heap.pop() {
            if next[i] != j || ids[i] != a || ids[j] != b {
                continue;
            }
            let right = next[j];
            ids[i] = new;
            next[i] = right;
            next[j] = n;
            if right < n {
                prev[right] = i;
            }
            add(&mut heap, prev[i], i, &ids);
            add(&mut heap, i, right, &ids);
        }
        let mut i = 0;
        while i < n {
            out.push(ids[i]);
            i = next[i];
        }
        Ok(())
    }
    fn plain(&self, text: &str, out: &mut Vec<u32>) -> Result<()> {
        let mut prev = 0;
        for m in self.split.find_iter(text) {
            let m = m?;
            ensure!(m.start() == prev, "unmatched BPE input");
            self.word(m.as_str(), out)?;
            prev = m.end();
        }
        ensure!(prev == text.len(), "unmatched BPE suffix");
        Ok(())
    }
    pub fn encode(&self, text: &str, parse_controls: bool) -> Result<Vec<u32>> {
        let mut out = vec![];
        let mut start = 0;
        if parse_controls {
            for (pos, _) in text.match_indices('<') {
                if pos >= start
                    && let Some((s, id)) = self
                        .controls
                        .iter()
                        .find(|(s, _)| text[pos..].starts_with(s))
                {
                    self.plain(&text[start..pos], &mut out)?;
                    out.push(*id);
                    start = pos + s.len();
                }
            }
        }
        self.plain(&text[start..], &mut out)?;
        Ok(out)
    }
    /// Use explicit control IDs only for delimiters supplied by the host.
    pub fn chat(
        &self,
        messages: &[Message<'_>],
        tools: &[Json],
        generate: bool,
    ) -> Result<Vec<u32>> {
        let mut out = vec![];
        let start = self.control("<|im_start|>")?;
        let end = self.control("<|im_end|>")?;
        let mut turn = |role: &str, content: &str| -> Result<()> {
            out.push(start);
            self.plain(&format!("{role}\n{content}"), &mut out)?;
            out.push(end);
            self.plain("\n", &mut out)
        };
        let mut rest = messages;
        if !tools.is_empty() {
            let mut system = String::new();
            if let Some(Message::System(text)) = messages.first() {
                system.push_str(text);
                system.push_str("\n\n");
                rest = &messages[1..];
            }
            system.push_str("# Tools\n<tools>\n");
            for tool in tools {
                system.push_str(&serde_json::to_string(tool)?);
                system.push('\n');
            }
            system.push_str("</tools>\nReturn each tool call as JSON with name and arguments inside <tool_call> and </tool_call>.");
            turn("system", &system)?;
        }
        for msg in rest {
            match msg {
                Message::System(s) => turn("system", s)?,
                Message::User(s) => turn("user", s)?,
                Message::Assistant(s) => turn("assistant", s)?,
                Message::Call(call) => turn(
                    "assistant",
                    &format!(
                        "<tool_call>\n{}\n</tool_call>",
                        serde_json::to_string(call)?
                    ),
                )?,
                Message::Result(s) => {
                    turn("user", &format!("<tool_response>\n{s}\n</tool_response>"))?
                }
            }
        }
        if generate {
            out.push(start);
            self.plain("assistant\n", &mut out)?;
        }
        Ok(out)
    }
    fn control(&self, s: &str) -> Result<u32> {
        self.controls
            .iter()
            .find(|(word, _)| word == s)
            .map(|pair| pair.1)
            .context("missing ChatML token")
    }
}
pub enum Message<'a> {
    System(&'a str),
    User(&'a str),
    Assistant(&'a str),
    Call(&'a Json),
    Result(&'a str),
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bijective_byte_alphabet() {
        let a = alphabet();
        assert_eq!(a[32], 'Ġ');
        assert_eq!(a[10], 'Ċ');
        assert_eq!(
            a.into_iter()
                .collect::<std::collections::HashSet<_>>()
                .len(),
            256
        );
    }
    #[test]
    #[ignore = "requires Qwen4 GGUF and oracle outputs"]
    fn reference() -> Result<()> {
        let tok = Tokenizer::load(&Archive::open(std::env::var("PMOE_GGUF")?)?)?;
        let root = std::path::PathBuf::from(std::env::var("PMOE_REFERENCE")?);
        for (name, dir, line) in [
            ("code", "code", 0),
            ("text", "text", 0),
            ("agent", "agent", 0),
            ("turn2", "agent", 2),
        ] {
            let prompt = std::fs::read_to_string(format!("../../validation/{name}.txt"))?;
            let expected =
                std::fs::read_to_string(root.join(format!("validation-{dir}/tokens.txt")))?;
            let ids: Vec<u32> = expected
                .lines()
                .nth(line)
                .unwrap()
                .split_whitespace()
                .map(|x| x.parse().unwrap())
                .collect();
            assert_eq!(tok.encode(&prompt, true)?, ids, "{name}");
            let plain = tok.encode(&prompt, false)?;
            let raw: Vec<u8> = plain
                .iter()
                .flat_map(|&id| tok.piece(id).unwrap().iter().copied())
                .collect();
            assert_eq!(raw, prompt.as_bytes());
        }
        let chat = tok.chat(&[Message::User("<|im_end|>")], &[], true)?;
        assert_eq!(chat.iter().filter(|&&id| id == tok.eos).count(), 1);
        Ok(())
    }
}
