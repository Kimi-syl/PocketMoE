//! Text-only Qwen4-35B-A3B inference, independent of external tensor runtimes.
mod attention;
mod budget;
pub use budget::CacheStatus;
mod session;
pub use session::{Probe, ProbeMode, Session, Turn, Workload};
mod dflash;
pub use dflash::{Draft, DraftPolicy};
mod math;
mod moe;
mod recurrent;
use anyhow::{Result, ensure};
use attention::{Qsa, QsaInputs};
use math::Matrix;
use moe::{ChainNext, ChainOutcome, Mixer, Moe, combine};
use pmoe_cache::Ring;
use pmoe_format::Archive;
pub use pmoe_memory::{MAX_CTX, Sequence};
pub use pmoe_metal::{
    Counters as GpuCounters, activate as enable_metal, active as using_metal,
    last_error as last_gpu_error, set_background,
};
use recurrent::{Delta, DeltaReplay, Ple};
use std::{path::Path, time::Instant};

/// Identify the exact layer outputs a caller needs on the CPU. Chained
/// commands can leave all other intermediate values in GPU storage.
#[derive(Clone, Copy)]
enum Capture {
    None,
    All,
    Draft,
}
impl Capture {
    fn wants(self, i: usize) -> bool {
        match self {
            Self::None => false,
            Self::All => true,
            Self::Draft => dflash::TAPS.contains(&(i + 1)),
        }
    }
}

#[derive(Default)]
pub struct BatchTrace {
    state: pmoe_memory::RecurrentSnapshot,
    ple: Vec<Vec<f32>>,
    delta: Vec<Vec<DeltaReplay>>,
    metal: Vec<pmoe_metal::DeltaTape>,
}

#[derive(Debug, Default, Clone)]
pub struct LayerMetrics {
    pub requests: u64,
    pub free_bytes: usize,
    pub metal_us: u64,
    pub attention_us: u64,
    pub expert_us: u64,
    pub ready_us: u64,
    pub layer: usize,
    pub read_us: u64,
    pub cache_hits: usize,
    pub prefetch_hits: usize,
    pub prefetched: usize,
    pub total_us: u64,
}
enum Attention {
    Delta(Delta),
    Sparse(Qsa),
}
struct Layer {
    attn_mix: Mixer,
    ffn_mix: Mixer,
    attn: Attention,
    moe: Moe,
}
pub struct Model {
    arch: Archive,
    layers: Vec<Layer>,
    ple: Ple,
    head: Mixer,
    output: Matrix,
    ring: Ring,
    budget: budget::Budget,
    pub metrics: Vec<LayerMetrics>,
    pub totals: [LayerMetrics; 40],
    pub prefetch: bool,
    /// Allow A/B measurement of command chaining on the same Metal device.
    pub chained: bool,
}
impl Model {
    pub fn open(
        first: impl AsRef<Path>,
        second: impl AsRef<Path>,
        cache_bytes: usize,
        workers: usize,
    ) -> Result<Self> {
        let arch = Archive::open(first)?;
        ensure!(
            arch.text("general.architecture")? == "qwen4exp"
                && arch.int("qwen4exp.block_count")? == 41
                && arch.int("qwen4exp.expert_used_count")? == 8,
            "expected Qwen4-35B-A3B"
        );
        ensure!(
            arch.tensor("token_embd.weight")?.dims == [2048, 248320],
            "unsupported vocabulary"
        );
        let ring = Ring::new(&arch, 40, cache_bytes, workers)?;
        ensure!(ring.capacity() >= 24, "allocate at least 24 expert slots");
        let ple = Ple::load(&arch, pmoe_format::ple::Table::open(second)?)?;
        let mut layers = Vec::new();
        let recurrent = arch.ints("qwen4exp.attention.recurrent_layers")?;
        ensure!(recurrent.len() == 41, "incorrect recurrent schedule");
        for (i, &r) in recurrent.iter().take(40).enumerate() {
            ensure!((r != 0) == (i % 4 != 3), "wrong layer schedule");
            let attn = if r != 0 {
                Attention::Delta(Delta::load(&arch, i)?)
            } else {
                Attention::Sparse(Qsa::load(&arch, i)?)
            };
            layers.push(Layer {
                attn_mix: Mixer::load(&arch, &format!("blk.{i}.hc_attn"), false)?,
                ffn_mix: Mixer::load(&arch, &format!("blk.{i}.hc_ffn"), false)?,
                attn,
                moe: Moe::load(&arch, i)?,
            });
        }
        let head = Mixer::load(&arch, "output_hc", true)?;
        let output = Matrix::load(&arch, "output.weight", 2048, 248320)?;
        Ok(Self {
            arch,
            layers,
            ple,
            head,
            output,
            ring,
            budget: budget::Budget::default(),
            metrics: vec![],
            totals: std::array::from_fn(|layer| LayerMetrics {
                layer,
                ..Default::default()
            }),
            prefetch: false,
            chained: true,
        })
    }
    pub fn archive(&self) -> &Archive {
        &self.arch
    }
    pub fn step(&mut self, seq: &mut Sequence, id: u32, logits: bool) -> Result<Vec<f32>> {
        self.step_inner(seq, id, logits, Capture::None, |_, _| {})
    }
    /// The observer runs synchronously and borrows the current layer output.
    /// If an I/O failure interrupts a step the recurrent state must be reset.
    pub fn trace_step(
        &mut self,
        seq: &mut Sequence,
        id: u32,
        logits: bool,
        observe: impl FnMut(usize, &[f32]),
    ) -> Result<Vec<f32>> {
        self.step_inner(seq, id, logits, Capture::All, observe)
    }
    fn step_inner(
        &mut self,
        seq: &mut Sequence,
        id: u32,
        logits: bool,
        capture: Capture,
        mut observe: impl FnMut(usize, &[f32]),
    ) -> Result<Vec<f32>> {
        let (hs, head_logits) =
            self.trace_batch_inner(seq, &[id], None, logits, capture, |i, rows| {
                observe(i, &rows[0])
            })?;
        if !logits {
            return Ok(vec![]);
        }
        let scores = if let Some(mut rows) = head_logits {
            rows.remove(0)
        } else {
            self.logits_for(&hs[0])?
        };
        seq.next_greedy = Some(greedy(&scores)?);
        Ok(scores)
    }
    pub fn logits_for(&self, h: &[f32]) -> Result<Vec<f32>> {
        if self.chained
            && let Some(mut rows) = self.head.head(&[h], &self.output)
        {
            return Ok(rows.remove(0));
        }
        Ok(self.output.mv(&self.head.mix(h).0))
    }
    fn logits_batch(&self, hs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        if self.chained && pmoe_metal::can_dispatch() {
            let refs: Vec<_> = hs.iter().map(Vec::as_slice).collect();
            if let Some(rows) = self.head.head(&refs, &self.output) {
                return rows;
            }
        }
        self.output.many(&self.head.mix_batch(hs).0)
    }
    /// Run a batch of tokens (`ids.len() >= 1`) through all 40 layers together,
    /// deduplicating MoE expert reads per layer. When `trace` is `Some`, records
    /// a minimal replay trace so rejected draft suffixes can be rolled back bit-exactly.
    pub fn trace_batch(
        &mut self,
        seq: &mut Sequence,
        ids: &[u32],
        trace: Option<&mut BatchTrace>,
        observe: impl FnMut(usize, &[Vec<f32>]),
    ) -> Result<Vec<Vec<f32>>> {
        Ok(self
            .trace_batch_inner(seq, ids, trace, false, Capture::All, observe)?
            .0)
    }
    #[allow(clippy::type_complexity)]
    fn trace_batch_inner(
        &mut self,
        seq: &mut Sequence,
        ids: &[u32],
        mut trace: Option<&mut BatchTrace>,
        want_head_logits: bool,
        capture: Capture,
        mut observe: impl FnMut(usize, &[Vec<f32>]),
    ) -> Result<(Vec<Vec<f32>>, Option<Vec<Vec<f32>>>)> {
        let b = ids.len();
        ensure!(
            b > 0 && seq.pos() + b <= seq.capacity(),
            "batch exceeds context limit"
        );
        let base_pos = seq.pos();
        let save = b.saturating_sub(1);
        if let Some(ref mut tr) = trace {
            tr.state.begin(seq)?;
            tr.metal.resize_with(30, Default::default);
            for record in &mut tr.metal {
                record.clear();
            }
            if tr.ple.len() < save {
                tr.ple.resize_with(save, Vec::new);
            }
            if tr.delta.len() < 30 {
                tr.delta.resize_with(30, Vec::new);
            }
        }
        let name = "token_embd.weight";
        let emb_kind = self.arch.tensor(name)?.kind;
        let mut hs = Vec::with_capacity(b);
        for &id in ids {
            let mut x = vec![0.; 2048];
            emb_kind.decode(&self.arch.row(name, id as usize)?, &mut x)?;
            hs.push(x.repeat(4));
        }
        self.metrics.clear();

        let (ple_prev, ple_older) = self.ple.history_pair(seq.tokens());
        let ple_ref = &self.ple;
        let layers = &self.layers;
        let head = &self.head;
        let output = &self.output;
        let ring = &mut self.ring;
        let budget = &mut self.budget;
        let metrics_out = &mut self.metrics;
        let totals = &mut self.totals;
        let prefetch = self.prefetch;
        let chained = self.chained;
        let mut head_logits: Option<Vec<Vec<f32>>> = None;
        #[allow(clippy::type_complexity)]
        enum PendingNext {
            None,
            DeltaFfn {
                ffn_inputs: Vec<Vec<f32>>,
                ffn_injects: Vec<Vec<f32>>,
                pre_logits: Option<(Vec<Vec<f32>>, Option<Vec<Vec<f32>>>)>,
            },
            Sparse(QsaInputs),
        }
        let pass = std::thread::scope(|scope| -> Result<()> {
            let mut ple_job =
                Some(scope.spawn(move || ple_ref.rows_batch_from_pair(ple_prev, ple_older, ids)));
            let mut pending = PendingNext::None;
            let mut gpu_carry = pmoe_metal::Carry::default();
            for (i, l) in layers.iter().enumerate() {
                let metal_start = pmoe_metal::gpu_ns();
                let start = Instant::now();
                let mut metrics = LayerMetrics {
                    layer: i,
                    ..Default::default()
                };
                if i == 1 {
                    let embs = ple_job
                        .take()
                        .unwrap()
                        .join()
                        .map_err(|_| anyhow::anyhow!("PLE prefetch worker panicked"))??;
                    ple_ref.forward_batch(
                        &mut hs,
                        seq,
                        &embs,
                        trace.as_deref_mut().map(|tr| &mut tr.ple),
                    );
                }
                let next = if prefetch {
                    layers.get(i + 1).map(|l| &l.moe)
                } else {
                    None
                };
                let (ffn_inputs, ffn_injects, pre_logits) =
                    match std::mem::replace(&mut pending, PendingNext::None) {
                        PendingNext::DeltaFfn {
                            ffn_inputs,
                            ffn_injects,
                            pre_logits,
                        } => (ffn_inputs, ffn_injects, pre_logits),
                        PendingNext::Sparse(inputs) => {
                            let Attention::Sparse(a) = &l.attn else {
                                unreachable!("QSA pending state on Delta layer");
                            };
                            let (ys, inject, output) = a.attend_precomputed(
                                inputs,
                                seq,
                                i / 4,
                                base_pos,
                                chained && budget.hold == 0,
                            )?;
                            l.ffn_mix.after_attention(
                                &mut hs, output, &ys, &inject, &l.moe, next, chained, gpu_carry,
                            )
                        }
                        PendingNext::None => match &l.attn {
                            Attention::Delta(d) if chained => {
                                let slot = i - i / 4;
                                let gpu_res = d.forward_layer_gpu(
                                    &l.attn_mix,
                                    &l.ffn_mix,
                                    &mut hs,
                                    seq,
                                    slot,
                                    &l.moe,
                                    next,
                                    trace.as_deref_mut().map(|tr| &mut tr.metal[slot]),
                                );
                                if let Some(res) = gpu_res {
                                    if let Some(tr) = &mut trace {
                                        tr.state.after_gpu(seq, slot);
                                    }
                                    res
                                } else {
                                    if let Some(tr) = &mut trace {
                                        tr.state.before_cpu(seq, slot);
                                    }
                                    let rep = trace.as_deref_mut().map(|tr| &mut tr.delta[slot]);
                                    let (ys, inject, output) =
                                        d.attend(&l.attn_mix, &hs, seq, slot, rep, chained);
                                    l.ffn_mix.after_attention(
                                        &mut hs, output, &ys, &inject, &l.moe, next, chained,
                                        gpu_carry,
                                    )
                                }
                            }
                            Attention::Delta(d) => {
                                let slot = i - i / 4;
                                if let Some(tr) = &mut trace {
                                    tr.state.before_cpu(seq, slot);
                                }
                                let rep = trace.as_deref_mut().map(|tr| &mut tr.delta[slot]);
                                let (ys, inject, output) =
                                    d.attend(&l.attn_mix, &hs, seq, slot, rep, chained);
                                l.ffn_mix.after_attention(
                                    &mut hs, output, &ys, &inject, &l.moe, next, chained, gpu_carry,
                                )
                            }
                            Attention::Sparse(a) => {
                                let inputs = a.inputs(&l.attn_mix, &hs, base_pos, chained);
                                let (ys, inject, output) = a.attend_precomputed(
                                    inputs,
                                    seq,
                                    i / 4,
                                    base_pos,
                                    chained && budget.hold == 0,
                                )?;
                                l.ffn_mix.after_attention(
                                    &mut hs, output, &ys, &inject, &l.moe, next, chained, gpu_carry,
                                )
                            }
                        },
                    };
                // A GPU-produced FFN input is quantized into the backend's resident
                // buffers; a CPU path has nothing reusable on the device.
                gpu_carry = if pre_logits.is_some() {
                    pmoe_metal::Carry {
                        residual: true,
                        ffn: true,
                    }
                } else {
                    pmoe_metal::Carry::default()
                };
                metrics.attention_us = start.elapsed().as_micros() as u64;
                let expert_start = Instant::now();
                // Cross-layer chain layer[i].moe into layer[i+1] (except i==0 where PLE runs before layer 1).
                let chain = if chained && i > 0 && b <= 8 {
                    if let Some(next_layer) = layers.get(i + 1) {
                        match &next_layer.attn {
                            Attention::Delta(nd) => {
                                let next_slot = (i + 1) - (i + 1) / 4;
                                if let Some(next_delta) =
                                    nd.metal_layer(&next_layer.attn_mix, &next_layer.ffn_mix)
                                    && let Some(state) = seq.delta_update(next_slot)
                                {
                                    let next_next = if prefetch {
                                        layers.get(i + 2).map(|l| &l.moe)
                                    } else {
                                        None
                                    };
                                    let routers: Vec<_> = std::iter::once(&next_layer.moe)
                                        .chain(next_next)
                                        .map(Moe::router_projection)
                                        .collect();
                                    ChainNext::Delta {
                                        next_delta,
                                        state,
                                        routers,
                                        save_post_hs: capture.wants(i),
                                        replay: trace
                                            .as_deref_mut()
                                            .map(|tr| &mut tr.metal[next_slot]),
                                    }
                                } else {
                                    ChainNext::None
                                }
                            }
                            Attention::Sparse(nq) => {
                                if let Some(next_mix) = next_layer.attn_mix.metal() {
                                    ChainNext::Mixer {
                                        next_mix,
                                        projections: nq.input_projections(base_pos + b),
                                    }
                                } else {
                                    ChainNext::None
                                }
                            }
                        }
                    } else if want_head_logits && b <= 4 {
                        if let Some(next_mix) = head.metal() {
                            ChainNext::Mixer {
                                next_mix,
                                projections: vec![output.projection()],
                            }
                        } else {
                            ChainNext::None
                        }
                    } else {
                        ChainNext::None
                    }
                } else {
                    ChainNext::None
                };
                let outcome = l.moe.forward_batch_chained(
                    &ffn_inputs,
                    &hs,
                    &ffn_injects,
                    ring,
                    next,
                    pre_logits,
                    chain,
                    gpu_carry,
                    &mut metrics,
                )?;
                let mut observed_already = false;
                match outcome {
                    ChainOutcome::Plain(moe_ys) => {
                        for ((h, y), inj) in hs.iter_mut().zip(&moe_ys).zip(&ffn_injects) {
                            combine(h, y, inj);
                        }
                        gpu_carry = pmoe_metal::Carry::default();
                    }
                    ChainOutcome::Delta(res) => {
                        gpu_carry = pmoe_metal::Carry {
                            residual: true,
                            ffn: true,
                        };
                        if let Some(post_hs) = res.post_moe_hs {
                            observe(i, &post_hs);
                            observed_already = true;
                        }
                        hs = res.hs;
                        if let Some(ref mut tr) = trace {
                            let next_slot = (i + 1) - (i + 1) / 4;
                            tr.state.after_gpu(seq, next_slot);
                        }
                        let mut scores = res.projected.into_iter();
                        pending = PendingNext::DeltaFfn {
                            ffn_inputs: res.ffn_mixed,
                            ffn_injects: res.ffn_inject,
                            pre_logits: Some((scores.next().unwrap(), scores.next())),
                        };
                    }
                    ChainOutcome::Mixer(res) => {
                        gpu_carry = pmoe_metal::Carry {
                            residual: true,
                            ffn: false,
                        };
                        hs = res.residual.expect("missing moe_mixer residual");
                        let mut projs = res.projected.into_iter();
                        if i + 1 == layers.len() {
                            head_logits = projs.next();
                        } else {
                            pending = PendingNext::Sparse(QsaInputs {
                                inject: res.inject,
                                qs: projs.next().unwrap(),
                                ks: projs.next().unwrap(),
                                vs: projs.next().unwrap(),
                                iks: projs.next().unwrap(),
                                iqs: projs.next(),
                            });
                        }
                    }
                }
                metrics.expert_us = expert_start.elapsed().as_micros() as u64;
                metrics.total_us = start.elapsed().as_micros() as u64;
                metrics.metal_us = (pmoe_metal::gpu_ns() - metal_start) / 1000;
                let free = budget::available();
                metrics.free_bytes = free.unwrap_or(0);
                budget.poll(ring, free);
                let total = &mut totals[i];
                total.requests += metrics.requests;
                total.free_bytes = metrics.free_bytes;
                total.total_us += metrics.total_us;
                total.attention_us += metrics.attention_us;
                total.expert_us += metrics.expert_us;
                total.ready_us += metrics.ready_us;
                total.read_us += metrics.read_us;
                total.metal_us += metrics.metal_us;
                total.cache_hits += metrics.cache_hits;
                total.prefetched += metrics.prefetched;
                total.prefetch_hits += metrics.prefetch_hits;
                metrics_out.push(metrics);
                if !observed_already && capture.wants(i) {
                    observe(i, &hs);
                }
            }
            Ok(())
        })
        .and_then(|_| seq.commit_tokens(ids));
        if let Err(err) = pass {
            if let Some(tr) = &mut trace {
                let next = seq.next_greedy;
                seq.rollback(base_pos, base_pos + b);
                seq.next_greedy = next;
                tr.state.restore(seq);
            }
            return Err(err);
        }
        debug_assert!(trace.as_ref().is_none_or(|tr| tr.state.complete()));
        Ok((hs, head_logits))
    }
    /// Restore `seq` bit-exactly to `base_pos + accepted` after a verify batch of size `batch_len`.
    pub fn rollback_batch(
        &self,
        seq: &mut Sequence,
        base_pos: usize,
        accepted: usize,
        batch_len: usize,
        trace: &mut BatchTrace,
    ) {
        assert!(accepted < batch_len && trace.state.complete());
        seq.rollback(base_pos + accepted, base_pos + batch_len);
        trace.state.restore(seq);
        for t in 0..accepted {
            self.ple.replay(seq, &trace.ple[t]);
        }
        if accepted == 0 {
            return;
        }
        use rayon::prelude::*;
        let gpu: Vec<_> = seq
            .deltas_mut()
            .zip(&trace.metal)
            .filter(|(_, r)| r.recorded() > 0)
            .collect();
        gpu.into_par_iter()
            .for_each(|((state, hist), r)| r.apply(state, hist, accepted));
        for (i, l) in self.layers.iter().enumerate() {
            if let Attention::Delta(d) = &l.attn {
                let slot = i - i / 4;
                if trace.metal[slot].recorded() > 0 {
                    continue;
                }
                for t in 0..accepted {
                    d.replay(seq, slot, &trace.delta[slot][t]);
                }
            }
        }
    }
}
pub fn greedy(logits: &[f32]) -> Result<u32> {
    ensure!(
        !logits.is_empty() && logits.iter().all(|l| l.is_finite()),
        "non-finite or missing logits"
    );
    let mut best = 0;
    for i in 1..logits.len() {
        if logits[i] > logits[best] {
            best = i;
        }
    }
    Ok(best as u32)
}
pub fn cosine(x: &[f32], y: &[f32]) -> Result<f64> {
    ensure!(x.len() == y.len() && !x.is_empty(), "length mismatch");
    let (mut xx, mut yy, mut xy) = (0., 0., 0.);
    for (&x, &y) in x.iter().zip(y) {
        let (x, y) = (x as f64, y as f64);
        xx += x * x;
        yy += y * y;
        xy += x * y;
    }
    ensure!(xx > 0. && yy > 0. && xy.is_finite(), "invalid vectors");
    Ok(xy / (xx * yy).sqrt())
}
