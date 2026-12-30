use super::{Draft, Model, Sequence};
use anyhow::{Context, Result, ensure};
use pmoe_memory::{Checkpoint, SaveStats};
use pmoe_tokenizer::Tokenizer;
use std::{path::Path, time::Instant};

#[derive(Debug, Default)]
pub struct Turn {
    pub prefix: usize,
    pub evaluated: usize,
    pub compacted: usize,
    pub output: Vec<u32>,
    pub proposed: usize,
    pub accepted: usize,
    pub prefill_us: u64,
    pub decode_us: u64,
}

pub struct Session {
    pub model: Model,
    pub tokenizer: Tokenizer,
    pub draft: Option<Draft>,
    seq: Sequence,
    epoch: u64,
    checkpoint: Option<Checkpoint>,
    invalid: bool,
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
            seq,
            epoch: 0,
            checkpoint,
            invalid: false,
        })
    }
    pub fn sequence(&self) -> &Sequence {
        &self.seq
    }
    pub fn epoch(&self) -> u64 {
        self.epoch
    }
    pub fn reset(&mut self) {
        self.seq.reset();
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
        self.checkpoint
            .as_ref()
            .context("no checkpoint directory")?
            .save(&mut self.seq, self.epoch)
    }
    pub fn restore(&mut self) -> Result<()> {
        let (s, epoch) = self
            .checkpoint
            .as_ref()
            .context("no checkpoint directory")?
            .restore()?;
        ensure!(
            s.capacity() == self.seq.capacity(),
            "different context capacity"
        );
        self.seq = s;
        self.epoch = epoch;
        self.invalid = false;
        if let Some(d) = &mut self.draft {
            d.reset(self.seq.pos());
        }
        Ok(())
    }
    fn step(&mut self, id: u32, logits: bool) -> Result<()> {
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
        let fitted = self.fit(ids, reserve)?;
        let compacted = ids.len() - fitted.len();
        if self.invalid
            || self.seq.append_suffix(&fitted).is_none()
            || (self.seq.pos() == fitted.len() && self.seq.next_greedy.is_none())
        {
            // DeltaNet cannot rewind like plain KV. Recover a saved prefix if
            // possible, otherwise reconstruct the new epoch from its tokens.
            let mut matched = false;
            if let Some(cp) = &self.checkpoint
                && let Ok((prior, epoch)) = cp.restore()
                && prior.capacity() == self.seq.capacity()
                && fitted.starts_with(prior.tokens())
                && (prior.pos() < fitted.len() || prior.next_greedy.is_some())
            {
                self.epoch = epoch;
                self.seq = prior;
                self.invalid = false;
                matched = true;
                if let Some(d) = &mut self.draft {
                    d.reset(self.seq.pos());
                }
            }
            if !matched {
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
            let anchor = self.seq.next_greedy.context("missing next token")?;
            if anchor == stop {
                break;
            }
            let batch = if let Some(d) = &mut self.draft {
                let before = d.policy.proposed;
                self.invalid = true;
                let (batch, _) =
                    d.verify(&mut self.model, &mut self.seq, anchor, remaining, stop)?;
                self.invalid = false;
                turn.proposed += d.policy.proposed - before;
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
        turn.decode_us = start.elapsed().as_micros() as u64;
        if self.checkpoint.is_some() {
            self.save()?;
        }
        Ok(())
    }
}
