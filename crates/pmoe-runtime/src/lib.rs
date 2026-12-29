//! Text-only Qwen4-35B-A3B inference, independent of external tensor runtimes.
mod attention;
mod session;
pub use session::{Session, Turn};
mod dflash;
pub use dflash::{Draft, DraftPolicy};
mod math;
mod moe;
mod recurrent;
use anyhow::{Result, ensure};
use attention::Qsa;
use math::Matrix;
use moe::{Mixer, Moe, combine};
use pmoe_cache::Ring;
use pmoe_format::Archive;
pub use pmoe_memory::{MAX_CTX, Sequence};
pub use pmoe_metal::{
    Counters as GpuCounters, activate as enable_metal, active as using_metal,
    last_error as last_gpu_error, set_background,
};
use recurrent::{Delta, DeltaReplay, Ple};
use std::{path::Path, time::Instant};

#[derive(Default)]
pub struct BatchTrace {
    state: Vec<f32>,
    ple: Vec<Vec<f32>>,
    delta: Vec<Vec<DeltaReplay>>,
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
    pub metrics: Vec<LayerMetrics>,
    pub totals: [LayerMetrics; 40],
    pub prefetch: bool,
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
            metrics: vec![],
            totals: std::array::from_fn(|layer| LayerMetrics {
                layer,
                ..Default::default()
            }),
            prefetch: false,
        })
    }
    pub fn archive(&self) -> &Archive {
        &self.arch
    }
    pub fn step(&mut self, seq: &mut Sequence, id: u32, logits: bool) -> Result<Vec<f32>> {
        self.trace_step(seq, id, logits, |_, _| {})
    }
    /// The observer runs synchronously and borrows the current layer output.
    /// If an I/O failure interrupts a step the recurrent state must be reset.
    pub fn trace_step(
        &mut self,
        seq: &mut Sequence,
        id: u32,
        logits: bool,
        mut observe: impl FnMut(usize, &[f32]),
    ) -> Result<Vec<f32>> {
        ensure!(seq.pos() < seq.capacity(), "context limit reached");
        let mut x = vec![0.; 2048];
        let name = "token_embd.weight";
        self.arch
            .tensor(name)?
            .kind
            .decode(&self.arch.row(name, id as usize)?, &mut x)?;
        let mut h = x.repeat(4);
        self.metrics.clear();

        let (ple_prev, ple_older) = self.ple.history_pair(seq.tokens());
        let ple_ref = &self.ple;
        let layers = &self.layers;
        let ring = &mut self.ring;
        let metrics_out = &mut self.metrics;
        let totals = &mut self.totals;
        let prefetch = self.prefetch;
        std::thread::scope(|scope| -> Result<()> {
            let mut ple_job =
                Some(scope.spawn(move || ple_ref.rows_from_pair(ple_prev, ple_older, id)));
            for (i, l) in layers.iter().enumerate() {
                let metal_start = pmoe_metal::gpu_ns();
                let start = Instant::now();
                let mut metrics = LayerMetrics {
                    layer: i,
                    ..Default::default()
                };
                if i == 1 {
                    let emb = ple_job
                        .take()
                        .unwrap()
                        .join()
                        .map_err(|_| anyhow::anyhow!("PLE prefetch worker panicked"))??;
                    ple_ref.forward(&mut h, seq, &emb);
                }
                let (mixed, inject) = l.attn_mix.mix(&h);
                let y = match &l.attn {
                    Attention::Delta(d) => d.forward(&mixed, seq, i - i / 4),
                    Attention::Sparse(a) => a.forward(&mixed, seq, i / 4)?,
                };
                combine(&mut h, &y, &inject);
                metrics.attention_us = start.elapsed().as_micros() as u64;
                let next = if prefetch {
                    layers.get(i + 1).map(|l| &l.moe)
                } else {
                    None
                };
                let (input, inject, pre_logits) = l.ffn_mix.mix_for_moe(&h, &l.moe, next);
                let expert_start = Instant::now();
                let y = l
                    .moe
                    .forward_with_logits(&input, ring, next, pre_logits, &mut metrics)?;
                combine(&mut h, &y, &inject);
                metrics.expert_us = expert_start.elapsed().as_micros() as u64;
                metrics.total_us = start.elapsed().as_micros() as u64;
                metrics.metal_us = (pmoe_metal::gpu_ns() - metal_start) / 1000;
                #[cfg(target_os = "ios")]
                {
                    unsafe extern "C" {
                        fn os_proc_available_memory() -> usize;
                    }
                    // SAFETY: Apple's process memory query has no arguments.
                    metrics.free_bytes = unsafe { os_proc_available_memory() };
                }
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
                observe(i, &h);
            }
            Ok(())
        })?;

        seq.commit_token(id)?;
        if !logits {
            return Ok(vec![]);
        }
        let scores = self.logits_for(&h)?;
        seq.next_greedy = Some(greedy(&scores)?);
        Ok(scores)
    }
    pub fn logits_for(&self, h: &[f32]) -> Result<Vec<f32>> {
        Ok(self.output.mv(&self.head.mix(h).0))
    }
    /// Run a batch of tokens (`ids.len() >= 1`) through all 40 layers together,
    /// deduplicating MoE expert reads per layer. When `trace` is `Some`, records
    /// a minimal replay trace so rejected draft suffixes can be rolled back bit-exactly.
    pub fn trace_batch(
        &mut self,
        seq: &mut Sequence,
        ids: &[u32],
        mut trace: Option<&mut BatchTrace>,
        mut observe: impl FnMut(usize, &[Vec<f32>]),
    ) -> Result<Vec<Vec<f32>>> {
        let b = ids.len();
        ensure!(
            b > 0 && seq.pos() + b <= seq.capacity(),
            "batch exceeds context limit"
        );
        let base_pos = seq.pos();
        let save = b.saturating_sub(1);
        if let Some(ref mut tr) = trace {
            seq.snapshot_state(&mut tr.state);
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
        let ring = &mut self.ring;
        let metrics_out = &mut self.metrics;
        let totals = &mut self.totals;
        let prefetch = self.prefetch;
        std::thread::scope(|scope| -> Result<()> {
            let mut ple_job =
                Some(scope.spawn(move || ple_ref.rows_batch_from_pair(ple_prev, ple_older, ids)));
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
                let (mixed, attn_injects) = l.attn_mix.mix_batch(&hs);
                let attn_ys = match &l.attn {
                    Attention::Delta(d) => {
                        let slot = i - i / 4;
                        let rep = trace.as_deref_mut().map(|tr| &mut tr.delta[slot]);
                        d.forward_batch(&mixed, seq, slot, rep)
                    }
                    Attention::Sparse(a) => a.forward_batch(&mixed, seq, i / 4, base_pos)?,
                };
                for ((h, y), inj) in hs.iter_mut().zip(&attn_ys).zip(&attn_injects) {
                    combine(h, y, inj);
                }
                metrics.attention_us = start.elapsed().as_micros() as u64;
                let next = if prefetch {
                    layers.get(i + 1).map(|l| &l.moe)
                } else {
                    None
                };
                let (ffn_inputs, ffn_injects, pre_logits) =
                    l.ffn_mix.mix_for_moe_batch(&hs, &l.moe, next);
                let expert_start = Instant::now();
                let moe_ys = l.moe.forward_batch_with_logits(
                    &ffn_inputs,
                    ring,
                    next,
                    pre_logits,
                    &mut metrics,
                )?;
                for ((h, y), inj) in hs.iter_mut().zip(&moe_ys).zip(&ffn_injects) {
                    combine(h, y, inj);
                }
                metrics.expert_us = expert_start.elapsed().as_micros() as u64;
                metrics.total_us = start.elapsed().as_micros() as u64;
                metrics.metal_us = (pmoe_metal::gpu_ns() - metal_start) / 1000;
                #[cfg(target_os = "ios")]
                {
                    unsafe extern "C" {
                        fn os_proc_available_memory() -> usize;
                    }
                    // SAFETY: Apple's process memory query has no arguments.
                    metrics.free_bytes = unsafe { os_proc_available_memory() };
                }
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
                observe(i, &hs);
            }
            Ok(())
        })?;

        seq.commit_tokens(ids)?;
        Ok(hs)
    }
    /// Restore `seq` bit-exactly to `base_pos + accepted` after a verify batch of size `batch_len`.
    pub fn rollback_batch(
        &self,
        seq: &mut Sequence,
        base_pos: usize,
        accepted: usize,
        batch_len: usize,
        trace: &BatchTrace,
    ) {
        assert!(accepted < batch_len);
        seq.rollback(base_pos + accepted, base_pos + batch_len);
        seq.restore_state(&trace.state);
        for t in 0..accepted {
            self.ple.replay(seq, &trace.ple[t]);
        }
        for (i, l) in self.layers.iter().enumerate() {
            if let Attention::Delta(d) = &l.attn {
                let slot = i - i / 4;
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
