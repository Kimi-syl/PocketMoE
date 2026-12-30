//! Run the same public workloads as the pipeline checks, using the normal
//! prefill and generation paths. The expert ring warms across trials. Live
//! sequence pages, draft history and checkpoint files stay out of the trial.
use super::{Checkpoint, Draft, PromptState, Sequence, Session, Turn};
use crate::{GpuCounters, LayerMetrics, dflash::DraftContext};
use anyhow::{Result, ensure};
use std::{mem, time::Instant};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ProbeMode {
    Direct,
    Adaptive,
    History,
}
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Workload {
    Agent,
    Copy,
}

pub struct Probe {
    pub turn: Turn,
    pub first_token_us: u64,
    pub prefill: GpuCounters,
    pub decode: GpuCounters,
    pub layers: [LayerMetrics; 40],
    pub lookup_accepted: usize,
    pub lookup_proposed: usize,
    pub stopped: bool,
}

// Restore on errors, cancellation and unwinding. Never copy a 96K KV cache.
struct Trial<'a> {
    session: &'a mut Session,
    seq: Sequence,
    checkpoint: Option<Checkpoint>,
    prompt: PromptState,
    epoch: u64,
    saved: bool,
    invalid: bool,
    draft: Option<Draft>,
    context: Option<DraftContext>,
    history: Option<crate::dflash::History>,
    metrics: Vec<LayerMetrics>,
    totals: [LayerMetrics; 40],
    chained: bool,
}

fn empty_metrics() -> [LayerMetrics; 40] {
    std::array::from_fn(|layer| LayerMetrics {
        layer,
        ..Default::default()
    })
}

impl<'a> Trial<'a> {
    fn new(s: &'a mut Session, mode: ProbeMode) -> Result<Self> {
        ensure!(
            mode != ProbeMode::Adaptive || s.draft.is_some(),
            "adaptive trial needs DFlash2"
        );
        // A fresh recurrent state plus verification tape can exceed 128 MiB.
        ensure!(
            crate::budget::available().is_none_or(|n| n >= 256 << 20),
            "not enough memory for an isolated benchmark"
        );
        let scratch = Sequence::new(512)?;
        let mut trial = Self {
            seq: mem::replace(&mut s.seq, scratch),
            checkpoint: s.checkpoint.take(),
            prompt: mem::take(&mut s.prompt_state),
            epoch: s.epoch,
            saved: mem::take(&mut s.saved),
            invalid: mem::take(&mut s.invalid),
            draft: None,
            context: None,
            history: s.history.take(),
            metrics: mem::take(&mut s.model.metrics),
            totals: mem::replace(&mut s.model.totals, empty_metrics()),
            chained: mem::replace(&mut s.model.chained, true),
            session: s,
        };
        trial.session.set_prompt_lookup(mode == ProbeMode::History);
        if mode != ProbeMode::Adaptive {
            trial.draft = trial.session.draft.take();
        } else if let Some(d) = &mut trial.session.draft {
            let mut context = DraftContext::default();
            d.swap_context(&mut context);
            trial.context = Some(context);
        }
        Ok(trial)
    }
}

impl Drop for Trial<'_> {
    fn drop(&mut self) {
        let s = &mut *self.session;
        mem::swap(&mut self.seq, &mut s.seq);
        s.checkpoint = self.checkpoint.take();
        if s.model.budget.hold == 0 {
            s.prompt_state = mem::take(&mut self.prompt);
            s.history = self.history.take();
        } else {
            s.set_prompt_lookup(self.history.is_some());
            s.seq.release_pool_cache();
        }
        s.epoch = self.epoch;
        s.saved = self.saved;
        s.invalid = self.invalid;
        if let Some(ctx) = &mut self.context {
            if let Some(d) = &mut s.draft {
                d.swap_context(ctx);
            }
        } else {
            s.draft = self.draft.take();
        }
        if s.model.budget.hold > 0
            && let Some(d) = &mut s.draft
        {
            d.release_scratch();
        }
        mem::swap(&mut self.totals, &mut s.model.totals);
        s.model.metrics = mem::take(&mut self.metrics);
        s.model.chained = self.chained;
    }
}

impl Session {
    pub fn probe(
        &mut self,
        mode: ProbeMode,
        task: Workload,
        stopped: impl Fn() -> bool,
    ) -> Result<Probe> {
        self.service_pressure();
        let (ids, limit) = match task {
            Workload::Agent => (
                self.tokenizer.encode(
                    include_str!("../../../../validation/agent.txt")
                        .replace("\r\n", "\n")
                        .as_str(),
                    true,
                )?,
                16,
            ),
            Workload::Copy => {
                let object = r#"{"name":"weather","arguments":{"city":"Hong Kong","units":"celsius","days":3}}"#;
                let prompt = format!(
                    "<|im_start|>user\nCopy this JSON exactly.\n{object}<|im_end|>\n<|im_start|>assistant\n<think></think>\n{object}"
                );
                let mut ids = self.tokenizer.encode(&prompt, true)?;
                ensure!(ids.len() > 12, "unexpected copy tokenization");
                ids.truncate(ids.len() - 12);
                (ids, 12)
            }
        };
        let trial = Trial::new(self, mode)?;
        let s = &mut *trial.session;
        let cancelled = || stopped() || (pmoe_metal::active() && !pmoe_metal::can_dispatch());
        let start = Instant::now();
        let before = GpuCounters::read();
        let mut turn = s.prefill_until(&ids, limit, cancelled)?;
        let prefilled = GpuCounters::read();
        s.model.totals = empty_metrics();
        let mut first_token_us = 0;
        // Never resume a partial prefill if the foreground status changes.
        let mut interrupted = turn.evaluated != ids.len() || cancelled();
        if !interrupted {
            s.generate(&mut turn, limit, |_, _| {
                if first_token_us == 0 {
                    first_token_us = start.elapsed().as_micros() as u64;
                }
                interrupted |= cancelled();
                !interrupted
            })?;
        }
        let decode = GpuCounters::read().since(prefilled);
        let (lookup_accepted, lookup_proposed) = s
            .draft
            .as_ref()
            .map_or((turn.accepted, turn.proposed), |d| {
                (d.policy.lookup_accepted, d.policy.lookup_proposed)
            });
        Ok(Probe {
            turn,
            first_token_us,
            prefill: prefilled.since(before),
            decode,
            layers: s.model.totals.clone(),
            lookup_accepted,
            lookup_proposed,
            stopped: interrupted || cancelled(),
        })
    }
}
