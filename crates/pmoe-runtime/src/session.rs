mod probe;
use super::{Draft, Model, Sequence};
use anyhow::{Context, Result, ensure};
use pmoe_memory::{Checkpoint, SaveStats};
use pmoe_tokenizer::Tokenizer;
pub use probe::{Probe, ProbeMode, Workload};
use std::{path::Path, time::Instant};

#[derive(Debug, Default)]
pub struct Turn {
    pub prefix: usize,
    pub evaluated: usize,
    pub compacted: usize,
    pub output: Vec<u32>,
    pub proposed: usize,
    pub rounds: usize,
    pub accepted: usize,
    pub prefill_us: u64,
    pub decode_us: u64,
}

/// Rewind the most recent answer without storing another copy of the KV
/// cache. The existing pages still contain the exact input prefix.
#[derive(Default)]
struct PromptState {
    state: Vec<f32>,
    pos: usize,
    greedy: Option<u32>,
}
impl PromptState {
    fn capture(&mut self, seq: &Sequence) {
        self.pos = seq.pos();
        self.greedy = seq.next_greedy;
        seq.snapshot_state(&mut self.state);
    }
    fn rewind(&self, seq: &mut Sequence, prompt: &[u32]) -> bool {
        if self.pos == 0
            || self.pos > seq.pos()
            || self.greedy.is_none()
            || !prompt.starts_with(&seq.tokens()[..self.pos])
        {
            return false;
        }
        seq.rollback(self.pos, seq.capacity());
        seq.restore_state(&self.state);
        seq.next_greedy = self.greedy;
        true
    }
}

pub struct Session {
    pub model: Model,
    pub tokenizer: Tokenizer,
    pub draft: Option<Draft>,
    history: Option<super::dflash::History>,
    seq: Sequence,
    epoch: u64,
    checkpoint: Option<Checkpoint>,
    invalid: bool,
    saved: bool,
    prompt_state: PromptState,
}
impl Session {
    pub fn new(
        model: Model,
        capacity: usize,
        draft: Option<Draft>,
        checkpoint: Option<&Path>,
    ) -> Result<Self> {
        let tokenizer = Tokenizer::load(model.archive())?;
        let seq = Sequence::new(capacity)?;
        let checkpoint = if let Some(dir) = checkpoint {
            let id = model.ple.table.identity(model.archive())?;
            Some(Checkpoint::new(dir, id))
        } else {
            None
        };
        Ok(Self {
            model,
            tokenizer,
            draft,
            history: None,
            seq,
            epoch: 0,
            checkpoint,
            invalid: false,
            saved: false,
            prompt_state: PromptState::default(),
        })
    }
    /// Use prompt-only speculation when no neural drafter is active.
    /// Direct benchmarks and callers retain ordinary greedy decode by default.
    pub fn set_prompt_lookup(&mut self, enabled: bool) {
        self.history = enabled.then(Default::default);
    }
    /// Drain any pressure notice that arrived between forward passes. A
    /// rollback tape is live inside verify(), so free it only at a boundary.
    pub fn service_pressure(&mut self) {
        let m = &mut self.model;
        if m.budget.pressure.load(std::sync::atomic::Ordering::Acquire) {
            m.budget.poll(&mut m.ring, super::budget::available());
        }
        if std::mem::take(&mut m.budget.discard_scratch) {
            self.seq.release_pool_cache();
            self.prompt_state = PromptState::default();
            self.set_prompt_lookup(self.history.is_some());
            if let Some(d) = &mut self.draft {
                d.release_scratch();
            }
        }
    }
    pub fn sequence(&self) -> &Sequence {
        &self.seq
    }
    pub fn epoch(&self) -> u64 {
        self.epoch
    }
    pub fn reset(&mut self) {
        self.seq.reset();
        self.set_prompt_lookup(self.history.is_some());
        self.saved = false;
        self.prompt_state = PromptState::default();
        self.model.totals = std::array::from_fn(|layer| super::LayerMetrics {
            layer,
            ..Default::default()
        });
        self.epoch += 1;
        self.invalid = false;
        if let Some(d) = &mut self.draft {
            d.reset(0);
        }
    }
    pub fn save(&mut self) -> Result<SaveStats> {
        ensure!(!self.invalid, "cannot save an interrupted model step");
        let checkpoint = self
            .checkpoint
            .as_ref()
            .context("no checkpoint directory")?;
        // Expiration and idle callbacks often follow the successful turn save.
        if self.saved && checkpoint.exists() {
            return Ok(SaveStats {
                pages_written: 0,
                bytes_written: 0,
                pruned: 0,
            });
        }
        let stats = checkpoint.save(&mut self.seq, self.epoch)?;
        self.saved = true;
        Ok(stats)
    }
    pub fn restore(&mut self) -> Result<()> {
        let (s, epoch) = self
            .checkpoint
            .as_ref()
            .context("no checkpoint directory")?
            .restore_with_capacity(self.seq.capacity())?;
        self.saved = true;
        self.prompt_state = PromptState::default();
        self.seq = s;
        self.set_prompt_lookup(self.history.is_some());
        self.epoch = epoch;
        self.invalid = false;
        if let Some(d) = &mut self.draft {
            d.reset(self.seq.pos());
        }
        Ok(())
    }
    fn step(&mut self, id: u32, logits: bool) -> Result<()> {
        self.saved = false;
        self.invalid = true;
        if let Some(d) = &mut self.draft {
            d.target_step(&mut self.model, &mut self.seq, id, logits)?;
        } else {
            self.model.step(&mut self.seq, id, logits)?;
        }
        self.invalid = false;
        Ok(())
    }
    fn step_batch(&mut self, ids: &[u32], logits: bool, keep_draft: bool) -> Result<()> {
        if ids.len() == 1 {
            return self.step(ids[0], logits);
        }
        self.saved = false;
        self.invalid = true;
        if keep_draft && let Some(d) = &mut self.draft {
            d.target_batch(&mut self.model, &mut self.seq, ids, logits)?;
        } else {
            let hs = self
                .model
                .trace_batch_inner(
                    &mut self.seq,
                    ids,
                    None,
                    false,
                    super::Capture::None,
                    |_, _| {},
                )?
                .0;
            if logits {
                let scores = self.model.logits_for(hs.last().unwrap())?;
                self.seq.next_greedy = Some(super::greedy(&scores)?);
            }
        }
        self.invalid = false;
        Ok(())
    }
    /// Accept a complete token transcript. Only discard whole older exchanges,
    /// Raw prompts without ChatML boundaries are never silently truncated.
    fn fit(&self, ids: &[u32], reserve: usize) -> Result<Vec<u32>> {
        let budget = self
            .seq
            .capacity()
            .checked_sub(reserve)
            .context("output exceeds context")?;
        if ids.len() <= budget {
            return Ok(ids.to_vec());
        }
        let system = self.tokenizer.encode("<|im_start|>system\n", true)?;
        let user = self.tokenizer.encode("<|im_start|>user\n", true)?;
        let tool = self
            .tokenizer
            .encode("<|im_start|>user\n<tool_response>", true)?;
        let starts: Vec<_> = ids
            .windows(user.len())
            .enumerate()
            .filter_map(|(i, w)| (w == user && !ids[i..].starts_with(&tool)).then_some(i))
            .collect();
        let fixed = if ids.starts_with(&system) {
            *starts.first().context("no user exchange to retain")?
        } else {
            0
        };
        let from = starts
            .into_iter()
            .find(|&i| fixed + ids.len() - i <= budget)
            .context("latest user exchange exceeds context")?;
        let mut result = ids[..fixed].to_vec();
        result.extend_from_slice(&ids[from..]);
        Ok(result)
    }
    pub fn tokenize_prompt(&self, text: &str, controls: bool, reserve: usize) -> Result<Vec<u32>> {
        if controls
            && !self.invalid
            && let Some(ids) = self.tokenizer.chat_continuation(text, self.seq.tokens())?
            && ids.len() <= self.seq.capacity().saturating_sub(reserve)
        {
            return Ok(ids);
        }
        self.tokenizer.encode(text, controls)
    }
    pub fn prefill(&mut self, ids: &[u32], reserve: usize) -> Result<Turn> {
        self.prefill_until(ids, reserve, || false)
    }
    pub fn prefill_until(
        &mut self,
        ids: &[u32],
        reserve: usize,
        stop: impl Fn() -> bool,
    ) -> Result<Turn> {
        ensure!(
            !ids.is_empty() && ids.iter().all(|&v| v < 248320),
            "invalid prompt"
        );
        let start = Instant::now();
        self.service_pressure();
        let fitted = self.fit(ids, reserve)?;
        let compacted = ids.len() - fitted.len();
        if self.invalid
            || self.seq.append_suffix(&fitted).is_none()
            || (self.seq.pos() == fitted.len() && self.seq.next_greedy.is_none())
        {
            if self.prompt_state.rewind(&mut self.seq, &fitted) {
                self.saved = false;
                self.invalid = false;
                if let Some(d) = &mut self.draft {
                    d.reset(self.seq.pos());
                }
            } else if !self.saved
                && let Some(cp) = &self.checkpoint
                && let Ok(Some((prior, epoch))) = cp.restore_prefix(self.seq.capacity(), &fitted)
            {
                self.epoch = epoch;
                self.seq = prior;
                self.invalid = false;
                self.saved = true;
                self.prompt_state = PromptState::default();
                if let Some(d) = &mut self.draft {
                    d.reset(self.seq.pos());
                }
            } else {
                self.reset();
            }
        }
        let prefix = self.seq.pos();
        let rest = &fitted[prefix..];
        let draft_start = rest.len().saturating_sub(super::dflash::SWA);
        for (idx, chunk) in rest.chunks(8).enumerate() {
            if stop() {
                if self.checkpoint.is_some() {
                    self.save()?;
                }
                break;
            }
            let is_last = (idx + 1) * 8 >= rest.len();
            // Draft KV for a prefix older than the 2048-token sliding
            // window would be evicted before the first proposal.
            let keep_draft = idx * 8 + chunk.len() > draft_start;
            self.step_batch(chunk, is_last, keep_draft)?;
            self.service_pressure();
        }
        // One rolling checkpoint is worthwhile on long multi-turn prompts.
        // Never retain an interrupted prefill or a partially evaluated suffix.
        if self.model.budget.hold == 0
            && self.seq.pos() >= 256
            && self.seq.pos() == fitted.len()
            && self.seq.next_greedy.is_some()
        {
            self.prompt_state.capture(&self.seq);
        }
        Ok(Turn {
            prefix,
            evaluated: self.seq.pos() - prefix,
            compacted,
            prefill_us: start.elapsed().as_micros() as u64,
            ..Default::default()
        })
    }
    pub fn generate(
        &mut self,
        turn: &mut Turn,
        limit: usize,
        mut emit: impl FnMut(u32, &[u8]) -> bool,
    ) -> Result<()> {
        ensure!(
            !self.invalid && self.seq.next_greedy.is_some(),
            "prefill or restore first"
        );
        ensure!(
            limit <= self.seq.capacity() - self.seq.pos(),
            "generation exceeds available cache"
        );
        let start = Instant::now();
        let stop = self.tokenizer.eos;
        let mut remaining = limit;
        while remaining > 0 {
            self.service_pressure();
            let anchor = self.seq.next_greedy.context("missing next token")?;
            if anchor == stop {
                break;
            }
            let batch = if let Some(d) = &mut self.draft {
                let before = d.policy.proposed;
                self.saved = false;
                self.invalid = true;
                let (batch, _) =
                    d.verify(&mut self.model, &mut self.seq, anchor, remaining, stop)?;
                self.invalid = false;
                let proposed = d.policy.proposed - before;
                turn.rounds += usize::from(proposed > 0);
                turn.proposed += proposed;
                turn.accepted += batch.len() - 1;
                batch
            } else if let Some(h) = &mut self.history {
                self.saved = false;
                self.invalid = true;
                let (batch, proposed) =
                    h.predict(&mut self.model, &mut self.seq, anchor, remaining, stop)?;
                self.invalid = false;
                turn.rounds += usize::from(proposed > 0);
                turn.proposed += proposed;
                turn.accepted += batch.len() - 1;
                batch
            } else {
                self.step(anchor, true)?;
                vec![anchor]
            };
            // Deliver a verified block atomically. Cancellation takes effect
            // before the next block, keeping reported tokens and state aligned.
            let mut more = true;
            for id in batch {
                turn.output.push(id);
                more &= emit(id, self.tokenizer.piece(id)?);
                remaining -= 1;
            }
            if !more {
                break;
            }
        }
        self.service_pressure();
        turn.decode_us = start.elapsed().as_micros() as u64;
        if self.checkpoint.is_some() {
            self.save()?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prompt_rewind_rejects_unrelated_edits_and_restores_the_last_page() -> Result<()> {
        let mut seq = Sequence::new(512)?;
        let mut bookmark = PromptState::default();
        for i in 0..275u32 {
            seq.store(0, &[i as f32; 512], &[1.; 512], &[2.; 128])?;
            seq.commit_token(i)?;
            seq.ple()[0] = i as f32;
            seq.delta(13).0[10] = i as f32;
            seq.next_greedy = Some(i + 1);
            if i == 256 {
                bookmark.capture(&seq);
            }
        }
        let mut ids = seq.tokens()[..257].to_vec();
        ids[42] = 99;
        assert!(!bookmark.rewind(&mut seq, &ids));
        assert_eq!(seq.pos(), 275);
        ids[42] = 42;
        ids.push(999);
        assert!(bookmark.rewind(&mut seq, &ids));
        assert_eq!(seq.pos(), 257);
        assert_eq!(seq.next_greedy, Some(257));
        assert_eq!(seq.ple()[0], 256.);
        assert_eq!(seq.delta(13).0[10], 256.);
        assert!(seq.kv(0, 257, 0, false).iter().all(|&b| b == 0));
        assert!(seq.kv(0, 256, 0, false).iter().any(|&b| b != 0));
        Ok(())
    }
}
