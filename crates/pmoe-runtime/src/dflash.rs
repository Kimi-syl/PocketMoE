//! Qwen4 DFlash2. Draft attention uses its own bounded 2048-token history.
//! Only confirmed target tokens may update that history or the target state.
use super::{BatchTrace, Model, Sequence, greedy, math::*};
use anyhow::{Result, ensure};
use pmoe_format::Archive;
use rayon::prelude::*;
use std::{collections::VecDeque, path::Path};

pub(super) const TAPS: [usize; 5] = [20, 24, 28, 32, 36];
pub(super) const SWA: usize = 2048;

/// Longest recent suffix ending at the already confirmed anchor. Never read
/// outside committed history or predict past a message boundary. Like neural
/// drafts these tokens must all pass target verification before emission.
fn prompt_continuation(history: &[u32], anchor: u32, budget: usize, eos: u32) -> &[u32] {
    const MIN_CONTEXT: usize = 5; // including the anchor
    const MAX_CONTEXT: usize = 32;
    if history.len() < MIN_CONTEXT + 1 || anchor == eos || budget == 0 {
        return &[];
    }
    let mut best = &[][..];
    let mut longest = MIN_CONTEXT - 1;
    // Bound the work even on highly repetitive input. Ties prefer recency.
    for (at, _) in history[..history.len() - 1]
        .iter()
        .enumerate()
        .rev()
        .filter(|&(_, &id)| id == anchor)
        .take(64)
    {
        if at + 1 <= longest {
            break;
        }
        let past = &history[..at];
        let matched = 1 + past
            .iter()
            .rev()
            .zip(history.iter().rev())
            .take(MAX_CONTEXT - 1)
            .take_while(|(a, b)| a == b && **a != eos)
            .count();
        if matched <= longest {
            continue;
        }
        let after = &history[at + 1..history.len().min(at + 1 + budget.min(6))];
        let end = after.iter().position(|&x| x == eos).unwrap_or(after.len());
        if end == 0 {
            continue;
        }
        longest = matched;
        best = &after[..end];
        if longest == MAX_CONTEXT {
            break;
        }
    }
    best
}
#[derive(Debug)]
pub struct DraftPolicy {
    limit: Option<usize>,
    adaptive: usize,
    timing: DecodeTiming,
    acceptance: f32,
    hit_rate: f32,
    pub proposed: usize,
    pub accepted: usize,
    pub rounds: usize,
    pub lookup_rounds: usize,
    pub lookup_proposed: usize,
    pub lookup_accepted: usize,
    lookup_pause: usize,
}
impl Default for DraftPolicy {
    fn default() -> Self {
        Self {
            limit: None,
            adaptive: 2,
            timing: DecodeTiming::default(),
            acceptance: 0.5,
            hit_rate: 0.5,
            proposed: 0,
            accepted: 0,
            rounds: 0,
            lookup_rounds: 0,
            lookup_proposed: 0,
            lookup_accepted: 0,
            lookup_pause: 0,
        }
    }
}
impl DraftPolicy {
    pub fn set_limit(&mut self, limit: Option<usize>) -> Result<()> {
        ensure!(
            limit.is_none_or(|x| (1..=6).contains(&x)),
            "draft length must be 1..=6"
        );
        self.limit = limit;
        Ok(())
    }
    pub fn length(&self) -> usize {
        self.limit.unwrap_or(self.adaptive)
    }
    pub fn observe(&mut self, accepted: usize, proposed: usize, hits: usize, requests: usize) {
        if proposed == 0 {
            return;
        }
        assert!(accepted <= proposed && hits <= requests);
        self.rounds += 1;
        self.accepted += accepted;
        self.proposed += proposed;
        self.acceptance = 0.75 * self.acceptance + 0.25 * accepted as f32 / proposed as f32;
        if requests != 0 {
            self.hit_rate = 0.75 * self.hit_rate + 0.25 * hits as f32 / requests as f32;
        }
        let usefulness = self.acceptance * (0.7 + 0.3 * self.hit_rate);
        if usefulness > 0.66 {
            self.adaptive = (self.adaptive + 1).min(6);
        } else if usefulness < 0.37 {
            self.adaptive = (self.adaptive - 1).max(1);
        }
    }
}
// Compare elapsed time per emitted token, including failed guesses and rollback.
// Periodic probes let a new phase (e.g. a tool call) re-enable speculation.
#[derive(Debug, Default)]
struct DecodeTiming {
    direct_us: f64,
    draft_us: f64,
    draft_samples: u32,
    direct_left: u32,
    direct_samples: u32,
    penalties: u8,
}
impl DecodeTiming {
    fn direct(&self) -> bool {
        self.direct_samples < 2 || self.direct_left > 0
    }
    fn record(&mut self, speculative: bool, elapsed: f64, emitted: usize) {
        let per_token = elapsed.max(1.) / emitted as f64;
        let avg = if speculative {
            &mut self.draft_us
        } else {
            &mut self.direct_us
        };
        *avg = if *avg == 0. {
            per_token
        } else if !speculative && self.direct_samples == 1 {
            // Don't let a cold first decode hide the cost of poor drafts.
            avg.min(per_token)
        } else {
            0.75 * *avg + 0.25 * per_token
        };
        if !speculative {
            self.direct_samples = self.direct_samples.saturating_add(1);
            self.direct_left = self.direct_left.saturating_sub(1);
            return;
        }
        self.draft_samples = self.draft_samples.saturating_add(1);
        let ratio = self.draft_us / self.direct_us;
        let failed_probe = emitted == 1 && ratio >= 1.75;
        if failed_probe
            || (self.draft_samples >= 2 && ratio >= 1.25)
            || (self.draft_samples >= 3 && ratio > 1.05)
        {
            // Limit repeated regressions on high entropy text. Exact history
            // matches can still be verified immediately during this interval.
            self.direct_left = 24 << self.penalties;
            self.penalties = (self.penalties + 1).min(2);
            self.draft_us = 0.;
            self.draft_samples = 0;
        } else if self.draft_samples >= 3 {
            self.penalties = 0;
            if self.draft_samples.is_multiple_of(16) {
                self.direct_left = 1;
            }
        }
    }
}
struct Dynamic {
    proj: Matrix,
    base: Vec<f32>,
}
impl Dynamic {
    fn load(m: &Archive, prefix: &str) -> Result<Self> {
        Ok(Self {
            proj: Matrix::load(m, &format!("{prefix}_conv_proj.weight"), 2048, 512)?,
            base: vector(m, &format!("{prefix}_conv_base"), 8192)?,
        })
    }
    fn apply(&self, x: &[Vec<f32>], coeff: &[Vec<f32>], side: usize) -> Vec<Vec<f32>> {
        x.iter()
            .enumerate()
            .map(|(i, now)| {
                (0..2048)
                    .map(|j| {
                        let c = &coeff[i][side * 256..];
                        let base = &self.base[side * 4096..];
                        let current = now[j] * (base[j] + c[j / 16]);
                        if i == 0 {
                            current
                        } else {
                            current + x[i - 1][j] * (base[2048 + j] + c[128 + j / 16])
                        }
                    })
                    .collect()
            })
            .collect()
    }
}
struct Pair {
    k: Vec<f32>,
    v: Vec<f32>,
}
struct Block {
    gamma: Vec<f32>,
    ffn_gamma: Vec<f32>,
    q_gamma: Vec<f32>,
    k_gamma: Vec<f32>,
    attn: Dynamic,
    ffn: Dynamic,
    q: Matrix,
    k: Matrix,
    v: Matrix,
    out: Matrix,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
    context: VecDeque<Pair>,
}
impl Block {
    fn load(a: &Archive, i: usize) -> Result<Self> {
        let name = |k: &str| format!("blk.{i}.{k}.weight");
        let mat = |k: &str, n, m| Matrix::load(a, &name(k), n, m);
        Ok(Self {
            gamma: vector(a, &name("attn_norm"), 2048)?,
            ffn_gamma: vector(a, &name("ffn_norm"), 2048)?,
            q_gamma: vector(a, &name("attn_q_norm"), 128)?,
            k_gamma: vector(a, &name("attn_k_norm"), 128)?,
            attn: Dynamic::load(a, &format!("blk.{i}.attn"))?,
            ffn: Dynamic::load(a, &format!("blk.{i}.ffn"))?,
            q: mat("attn_q", 2048, 2048)?,
            k: mat("attn_k", 2048, 256)?,
            v: mat("attn_v", 2048, 256)?,
            out: mat("attn_output", 2048, 2048)?,
            gate: mat("ffn_gate", 2048, 6144)?,
            up: mat("ffn_up", 2048, 6144)?,
            down: mat("ffn_down", 6144, 2048)?,
            context: VecDeque::new(),
        })
    }
    /// The hosted DFlash2 file stores every block matrix as Q8_0.
    fn can_fuse(&self) -> bool {
        let q8 = pmoe_quant::Kind::Q8_0;
        pmoe_metal::can_dispatch()
            && self.attn.proj.shape.kind == q8
            && self.ffn.proj.shape.kind == q8
            && [
                &self.q, &self.k, &self.v, &self.out, &self.gate, &self.up, &self.down,
            ]
            .iter()
            .all(|m| m.shape.kind == q8)
    }
    fn run_fused(&self, h: &mut [Vec<f32>], pos: usize, context: &mut Vec<f32>) -> Result<()> {
        context.clear();
        context.reserve(self.context.len() * 512);
        for pair in &self.context {
            context.extend_from_slice(&pair.k);
            context.extend_from_slice(&pair.v);
        }
        let mut flat = Vec::with_capacity(h.len() * 2048);
        for row in h.iter() {
            flat.extend_from_slice(row);
        }
        let block = pmoe_metal::DraftBlock {
            gamma_attn: &self.gamma,
            gamma_ffn: &self.ffn_gamma,
            gamma_q: &self.q_gamma,
            gamma_k: &self.k_gamma,
            base_attn: &self.attn.base,
            base_ffn: &self.ffn.base,
            attn_proj: &self.attn.proj.data,
            q: &self.q.data,
            k: &self.k.data,
            v: &self.v.data,
            out: &self.out.data,
            ffn_proj: &self.ffn.proj.data,
            gate: &self.gate.data,
            up: &self.up.data,
            down: &self.down.data,
        };
        pmoe_metal::draft_block(&block, &mut flat, h.len(), pos, context)?;
        for (row, src) in h.iter_mut().zip(flat.chunks_exact(2048)) {
            row.copy_from_slice(src);
        }
        Ok(())
    }
    fn run(&self, h: &mut [Vec<f32>], pos: usize) {
        let mut x = h.to_vec();
        for row in &mut x {
            norm(row, &self.gamma);
        }
        let coeff = self.attn.proj.many(&x);
        let x = self.attn.apply(&x, &coeff, 0);
        let x_refs: Vec<&[f32]> = x.iter().map(Vec::as_slice).collect();
        let [queries, keys, values] = Matrix::group([&self.q, &self.k, &self.v], &x_refs);
        let noise: Vec<Pair> = keys
            .into_iter()
            .zip(values)
            .enumerate()
            .map(|(i, (mut k, v))| {
                for row in k.chunks_exact_mut(128) {
                    norm(row, &self.k_gamma);
                    rotate(row, pos + i, 128, 1e7);
                }
                Pair { k, v }
            })
            .collect();
        let outputs: Vec<_> = queries
            .into_par_iter()
            .enumerate()
            .map(|(i, mut query)| {
                let mut out = vec![0.; 2048];
                let skip = (self.context.len() + i + 1).saturating_sub(SWA);
                for (head, (q, dst)) in query
                    .chunks_exact_mut(128)
                    .zip(out.chunks_exact_mut(128))
                    .enumerate()
                {
                    norm(q, &self.q_gamma);
                    rotate(q, pos + i, 128, 1e7);
                    let base = (head / 8) * 128;
                    let visible = || self.context.iter().chain(noise[..=i].iter()).skip(skip);
                    let mut scores: Vec<_> = visible()
                        .map(|pair| dot(q, &pair.k[base..base + 128]) * 128f32.sqrt().recip())
                        .collect();
                    softmax(&mut scores);
                    for (pair, s) in visible().zip(scores) {
                        for (a, b) in dst.iter_mut().zip(&pair.v[base..base + 128]) {
                            *a += s * b;
                        }
                    }
                }
                out
            })
            .collect();
        let outputs = self.out.many(&outputs);
        let mut hidden = self.attn.apply(&outputs, &coeff, 1);
        for (residual, n) in h.iter_mut().zip(&mut hidden) {
            for (a, b) in residual.iter_mut().zip(n.iter_mut()) {
                *a += *b;
                *b = *a;
            }
            norm(n, &self.ffn_gamma);
        }
        let coeff = self.ffn.proj.many(&hidden);
        let inputs = self.ffn.apply(&hidden, &coeff, 0);
        let outputs: Vec<_> = if pmoe_metal::can_dispatch() {
            let refs: Vec<_> = inputs.iter().map(Vec::as_slice).collect();
            let [mut gates, ups] = Matrix::group([&self.gate, &self.up], &refs);
            for (gate, up) in gates.iter_mut().zip(ups) {
                for (g, u) in gate.iter_mut().zip(up) {
                    *g = silu(*g) * u;
                }
            }
            self.down.many(&gates)
        } else {
            inputs
                .par_iter()
                .map(|r| {
                    let mut gate = self.gate.mv(r);
                    for (g, u) in gate.iter_mut().zip(self.up.mv(r)) {
                        *g = silu(*g) * u;
                    }
                    self.down.mv(&gate)
                })
                .collect()
        };
        for (row, y) in h.iter_mut().zip(self.ffn.apply(&outputs, &coeff, 1)) {
            for (a, b) in row.iter_mut().zip(y) {
                *a += b;
            }
        }
    }
}
/// Live draft history is detached during an isolated device trial. Weight
/// matrices stay resident and the previous block's scratch is reusable.
#[derive(Default)]
pub(crate) struct DraftContext {
    contexts: Vec<VecDeque<Pair>>,
    pending: Vec<Vec<f32>>,
    policy: DraftPolicy,
    pos: usize,
}

pub struct Draft {
    encoder: Matrix,
    enc_norm: Vec<f32>,
    blocks: Vec<Block>,
    gamma: Vec<f32>,
    prev: Matrix,
    next: Matrix,
    selector: Matrix,
    mask: u32,
    pos: usize,
    trace: BatchTrace,
    // Hold only target features (40 KiB/token) while neural speculation is
    // cooling down. Encode up to eight at once before the next neural draft.
    pending: Vec<Vec<f32>>,
    pub policy: DraftPolicy,
}
fn lookup(t: &Matrix, id: u32) -> Result<Vec<f32>> {
    ensure!((id as usize) < t.shape.rows(), "invalid selector id");
    let size = t.shape.row_size();
    let start = id as usize * size;
    let mut r = vec![0.; t.shape.dims[0]];
    t.shape.kind.decode(&t.data[start..start + size], &mut r)?;
    Ok(r)
}
impl Draft {
    pub(crate) fn swap_context(&mut self, other: &mut DraftContext) {
        use std::mem::swap;
        other.contexts.resize_with(self.blocks.len(), VecDeque::new);
        for (block, context) in self.blocks.iter_mut().zip(&mut other.contexts) {
            swap(&mut block.context, context);
        }
        swap(&mut self.pending, &mut other.pending);
        swap(&mut self.policy, &mut other.policy);
        swap(&mut self.pos, &mut other.pos);
    }
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let a = Archive::open(path)?;
        ensure!(
            a.text("general.architecture")? == "dflash"
                && a.ints("dflash.target_layers")? == [20, 24, 28, 32, 36],
            "expected Qwen4 DFlash2"
        );
        for (name, value) in [
            ("block_count", 5),
            ("conv_group_size", 16),
            ("conv_kernel_size", 2),
            ("selector_rank", 256),
            ("selector_top_k", 16),
            ("attention.causal", 1),
            ("attention.sliding_window", 2048),
            ("rope.dimension_count", 128),
            ("block_size", 8),
        ] {
            ensure!(
                a.int(&format!("dflash.{name}"))? == value,
                "unsupported draft {name}"
            );
        }
        ensure!(
            a.text("dflash.target_feature_tap").unwrap_or("layer_input") == "layer_input",
            "unsupported target tap"
        );
        let mask = a.int("tokenizer.ggml.mask_token_id")?.try_into()?;
        ensure!(mask < 248320, "invalid mask id");
        Ok(Self {
            mask,
            encoder: Matrix::load(&a, "fc.weight", 10240, 2048)?,
            enc_norm: vector(&a, "enc.output_norm.weight", 2048)?,
            blocks: (0..5).map(|i| Block::load(&a, i)).collect::<Result<_>>()?,
            gamma: vector(&a, "output_norm.weight", 2048)?,
            selector: Matrix::load(&a, "selector_hidden.weight", 2048, 256)?,
            prev: Matrix::load(&a, "selector_predecessor.weight", 256, 248320)?,
            next: Matrix::load(&a, "selector_successor.weight", 256, 248320)?,
            pos: 0,
            trace: BatchTrace::default(),
            pending: Vec::with_capacity(8),
            policy: DraftPolicy::default(),
        })
    }
    // Safe between blocks. The draft context and unencoded features remain
    // valid, only the rollback tape for the previous block is discarded.
    pub(super) fn release_scratch(&mut self) {
        self.trace = BatchTrace::default();
    }
    pub fn reset(&mut self, pos: usize) {
        self.policy.timing = DecodeTiming::default();
        self.policy.lookup_pause = 0;
        self.pending.clear();
        self.pos = pos;
        for b in &mut self.blocks {
            b.context.clear();
        }
    }
    fn sync(&mut self, pos: usize) {
        if self.pos + self.pending.len() != pos {
            self.reset(pos);
        }
    }
    fn flush(&mut self) -> Result<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let mut batch = std::mem::take(&mut self.pending);
        let res = self.push_features(&batch);
        if res.is_ok() {
            batch.clear();
        }
        self.pending = batch;
        res
    }
    fn queue(&mut self, features: impl IntoIterator<Item = Vec<f32>>) -> Result<()> {
        for feature in features {
            self.pending.push(feature);
            if self.pending.len() == 8 {
                self.flush()?;
            }
        }
        Ok(())
    }
    pub fn target_step(
        &mut self,
        m: &mut Model,
        seq: &mut Sequence,
        id: u32,
        logits: bool,
    ) -> Result<Vec<f32>> {
        self.sync(seq.pos());
        self.flush()?;
        let mut features = Vec::with_capacity(10240);
        let y = m.step_inner(seq, id, logits, super::Capture::Draft, |_, h| {
            for j in 0..2048 {
                features.push(0.25 * (h[j] + h[2048 + j] + h[4096 + j] + h[6144 + j]));
            }
        })?;
        self.push_features(&[features])?;
        Ok(y)
    }
    pub fn propose(&mut self, m: &Model, anchor: u32, n: usize) -> Result<Vec<u32>> {
        ensure!((1..=6).contains(&n), "invalid draft length");
        self.flush()?;

        let embedding = |id: u32| -> Result<Vec<f32>> {
            let k = "token_embd.weight";
            let mut r = vec![0.; 2048];
            m.arch
                .tensor(k)?
                .kind
                .decode(&m.arch.row(k, id as usize)?, &mut r)?;
            Ok(r)
        };
        let mut h = vec![embedding(self.mask)?; n + 1];
        h[0] = embedding(anchor)?;
        let fused = self.blocks.iter().all(Block::can_fuse);
        let mut context = Vec::new();
        for block in &self.blocks {
            // A failed fused command leaves h untouched; the CPU block then
            // computes the same stage without changing the draft policy.
            if !fused || block.run_fused(&mut h, self.pos, &mut context).is_err() {
                block.run(&mut h, self.pos);
            }
        }
        let mut result = Vec::with_capacity(n);
        let mut prev = anchor;
        for row in &mut h[1..] {
            norm(row, &self.gamma);
        }
        let h_refs: Vec<&[f32]> = h[1..].iter().map(Vec::as_slice).collect();
        let [scores_batch, gates_batch] = Matrix::group([&m.output, &self.selector], &h_refs);

        for (logits, mut gate) in scores_batch.into_iter().zip(gates_batch) {
            let candidates = top(&logits, 16);
            for (v, p) in gate.iter_mut().zip(lookup(&self.prev, prev)?) {
                *v *= p;
            }
            let mut scores = Vec::with_capacity(16);
            for &idx in &candidates {
                scores.push(logits[idx] + dot(&lookup(&self.next, idx as u32)?, &gate));
            }
            prev = candidates[greedy(&scores)? as usize] as u32;
            result.push(prev);
        }
        Ok(result)
    }
    pub fn target_batch(
        &mut self,
        m: &mut Model,
        seq: &mut Sequence,
        ids: &[u32],
        logits: bool,
    ) -> Result<Vec<f32>> {
        if ids.len() == 1 {
            return self.target_step(m, seq, ids[0], logits);
        }
        self.sync(seq.pos());
        self.flush()?;
        let mut features: Vec<Vec<f32>> =
            (0..ids.len()).map(|_| Vec::with_capacity(10240)).collect();
        let (hs, _) = m.trace_batch_inner(
            seq,
            ids,
            None,
            false,
            super::Capture::Draft,
            |_, batch_h| {
                for (feat, h) in features.iter_mut().zip(batch_h) {
                    for j in 0..2048 {
                        feat.push(0.25 * (h[j] + h[2048 + j] + h[4096 + j] + h[6144 + j]));
                    }
                }
            },
        )?;
        self.push_features(&features)?;
        if !logits {
            return Ok(vec![]);
        }
        let scores = m.logits_for(hs.last().unwrap())?;
        seq.next_greedy = Some(greedy(&scores)?);
        Ok(scores)
    }
    fn push_features(&mut self, features: &[Vec<f32>]) -> Result<()> {
        let mut encoded = self.encoder.many(features);
        for row in &mut encoded {
            norm(row, &self.enc_norm);
        }
        let refs: Vec<&[f32]> = encoded.iter().map(Vec::as_slice).collect();
        let [k0, v0, k1, v1, k2, v2, k3, v3, k4, v4] = Matrix::group(
            [
                &self.blocks[0].k,
                &self.blocks[0].v,
                &self.blocks[1].k,
                &self.blocks[1].v,
                &self.blocks[2].k,
                &self.blocks[2].v,
                &self.blocks[3].k,
                &self.blocks[3].v,
                &self.blocks[4].k,
                &self.blocks[4].v,
            ],
            &refs,
        );
        let pos = self.pos;
        for (block, (keys, values)) in
            self.blocks
                .iter_mut()
                .zip([(k0, v0), (k1, v1), (k2, v2), (k3, v3), (k4, v4)])
        {
            for (i, (mut k, v)) in keys.into_iter().zip(values).enumerate() {
                for row in k.chunks_exact_mut(128) {
                    norm(row, &block.k_gamma);
                    rotate(row, pos + i, 128, 1e7);
                }
                if block.context.len() == SWA {
                    block.context.pop_front();
                }
                block.context.push_back(Pair { k, v });
            }
        }
        self.pos += features.len();

        Ok(())
    }
    /// Batched greedy verification: evaluate anchor + drafted tokens together
    /// across all 40 layers (deduplicating expert I/O per layer), lazily score
    /// LM-head logits until the first mismatch, and roll back rejected suffixes
    /// bit-exactly before updating draft context with confirmed tokens only.
    pub fn verify(
        &mut self,
        m: &mut Model,
        seq: &mut Sequence,
        anchor: u32,
        limit: usize,
        eos: u32,
    ) -> Result<(Vec<u32>, u32)> {
        ensure!(limit > 0 && seq.pos() < seq.capacity(), "no room to verify");
        self.sync(seq.pos());
        let started = std::time::Instant::now();
        let adaptive = self.policy.limit.is_none();
        let room = (limit - 1).min(seq.capacity() - seq.pos() - 1);
        let n = self.policy.length().min(room);
        let copied = if adaptive && self.policy.lookup_pause == 0 {
            // Keep the first probe within a single four-position LM head pass.
            prompt_continuation(seq.tokens(), anchor, room.min(n.max(3)), eos)
        } else {
            &[]
        };
        let from_history = !copied.is_empty();
        if n == 0 || (adaptive && !from_history && self.policy.timing.direct()) {
            let mut feature = Vec::with_capacity(10240);
            m.step_inner(seq, anchor, true, super::Capture::Draft, |_, h| {
                for j in 0..2048 {
                    feature.push(0.25 * (h[j] + h[2048 + j] + h[4096 + j] + h[6144 + j]));
                }
            })?;
            self.queue([feature])?;
            let next = seq
                .next_greedy
                .ok_or_else(|| anyhow::anyhow!("missing target prediction"))?;
            self.policy.lookup_pause = self.policy.lookup_pause.saturating_sub(1);
            if adaptive {
                self.policy
                    .timing
                    .record(false, started.elapsed().as_secs_f64() * 1e6, 1);
            }
            return Ok((vec![anchor], next));
        }
        let guesses = if from_history {
            copied.to_vec()
        } else {
            self.propose(m, anchor, n)?
        };
        let block = verify_block(m, seq, anchor, &guesses, eos, &mut self.trace, true)?;
        let (verified, next, features) = (block.tokens, block.next, block.features);
        let accepted_count = verified.len();
        if from_history {
            self.queue(features.into_iter().take(accepted_count))?;
            let accepted = accepted_count - 1;
            let p = &mut self.policy;
            p.rounds += 1;
            p.proposed += guesses.len();
            p.accepted += accepted;
            p.lookup_rounds += 1;
            p.lookup_proposed += guesses.len();
            p.lookup_accepted += accepted;
            // A mismatching suffix should not penalize the neural predictor.
            if accepted == 0 {
                p.lookup_pause = 8;
            }
            return Ok((verified, next));
        }
        self.policy.lookup_pause = self.policy.lookup_pause.saturating_sub(accepted_count);
        self.push_features(&features[..accepted_count])?;
        let hits: usize = m.metrics.iter().map(|l| l.cache_hits).sum();
        let reqs: usize = m.metrics.iter().map(|l| l.requests as usize).sum();
        self.policy
            .observe(accepted_count - 1, guesses.len(), hits, reqs);
        if adaptive {
            self.policy
                .timing
                .record(true, started.elapsed().as_secs_f64() * 1e6, accepted_count);
        }
        Ok((verified, next))
    }
}

struct Verified {
    tokens: Vec<u32>,
    next: u32,
    features: Vec<Vec<f32>>,
}

/// Both neural and prompt-only guesses must pass the same greedy target
/// verification. Replay only the accepted prefix of the recurrent state.
fn verify_block(
    m: &mut Model,
    seq: &mut Sequence,
    anchor: u32,
    guesses: &[u32],
    eos: u32,
    trace: &mut BatchTrace,
    capture: bool,
) -> Result<Verified> {
    let mut ids = Vec::with_capacity(1 + guesses.len());
    ids.push(anchor);
    ids.extend_from_slice(guesses);
    let b = ids.len();
    let base_pos = seq.pos();
    let mut features: Vec<Vec<f32>> = if capture {
        (0..b).map(|_| Vec::with_capacity(10240)).collect()
    } else {
        Vec::new()
    };
    let (hs, pre_logits) = m.trace_batch_inner(
        seq,
        &ids,
        Some(trace),
        b <= 4 && pmoe_metal::can_dispatch(),
        if capture {
            super::Capture::Draft
        } else {
            super::Capture::None
        },
        |_, batch_h| {
            for (feat, h) in features.iter_mut().zip(batch_h) {
                for j in 0..2048 {
                    feat.push(0.25 * (h[j] + h[2048 + j] + h[4096 + j] + h[6144 + j]));
                }
            }
        },
    )?;
    let mut verified = Vec::with_capacity(b);
    let mut next = eos;
    // Score four candidates per weight pass. Keep early exit on CPU.
    let mut scores = pre_logits.unwrap_or_default().into_iter();
    for j in 0..b {
        if scores.len() == 0 {
            if pmoe_metal::can_dispatch() {
                scores = m.logits_batch(&hs[j..(j + 4).min(b)]).into_iter();
            } else {
                scores = vec![m.logits_for(&hs[j])?].into_iter();
            }
        }
        let exact = greedy(&scores.next().unwrap())?;
        verified.push(ids[j]);
        if j + 1 == b || exact == eos || guesses.get(j) != Some(&exact) {
            next = exact;
            break;
        }
    }
    let accepted_count = verified.len();
    if accepted_count < b {
        m.rollback_batch(seq, base_pos, accepted_count, b, trace);
    }
    seq.next_greedy = Some(next);

    Ok(Verified {
        tokens: verified,
        next,
        features,
    })
}

/// Bounded prompt lookup when no DFlash2 archive is loaded. The matching
/// prefix must already be in committed target history. A miss costs a scan,
/// with no feature taps, draft model, or additional vocabulary pass.
#[derive(Default)]
pub(crate) struct History {
    trace: BatchTrace,
    pause: usize,
}
impl History {
    pub(crate) fn predict(
        &mut self,
        m: &mut Model,
        seq: &mut Sequence,
        anchor: u32,
        limit: usize,
        eos: u32,
    ) -> Result<(Vec<u32>, usize)> {
        ensure!(limit > 0 && seq.pos() < seq.capacity(), "no room to verify");
        let room = (limit - 1).min(seq.capacity() - seq.pos() - 1);
        let guesses = if self.pause == 0 {
            prompt_continuation(seq.tokens(), anchor, room.min(3), eos)
        } else {
            &[]
        };
        if guesses.is_empty() {
            self.pause = self.pause.saturating_sub(1);
            m.step(seq, anchor, true)?;
            return Ok((vec![anchor], 0));
        }
        let guesses = guesses.to_vec();
        let block = verify_block(m, seq, anchor, &guesses, eos, &mut self.trace, false)?;
        self.pause = if block.tokens.len() == 1 { 8 } else { 0 };
        Ok((block.tokens, guesses.len()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lookup_only_proposes_committed_tokens_within_one_message() {
        let h = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 1, 2, 3, 4];
        assert_eq!(prompt_continuation(&h, 5, 6, 99), &[6, 7, 8, 9, 10, 11]);
        assert_eq!(prompt_continuation(&h, 5, 1, 99), &[6]);
        assert_eq!(prompt_continuation(&h, 5, 5, 8), &[6, 7]);
        for stop in [3, 5, 6] {
            assert!(prompt_continuation(&h, 5, 4, stop).is_empty());
        }
        assert!(prompt_continuation(&h, 5, 0, 99).is_empty());
        assert!(prompt_continuation(&h, 7, 6, 99).is_empty());
        assert!(prompt_continuation(&h[..5], 5, 6, 99).is_empty());
        assert!(prompt_continuation(&[2, 3, 4, 5, 6, 2, 3, 4], 5, 1, 99).is_empty());
    }
    #[test]
    fn lookup_prefers_longer_context_then_recency() {
        let h = [9, 1, 2, 3, 4, 5, 7, 8, 1, 2, 3, 4, 5, 6, 9, 1, 2, 3, 4];
        assert_eq!(prompt_continuation(&h, 5, 1, 99), &[7]);
        let h = [9, 1, 2, 3, 4, 5, 7, 9, 1, 2, 3, 4, 5, 6, 9, 1, 2, 3, 4];
        assert_eq!(prompt_continuation(&h, 5, 1, 99), &[6]);
        assert_eq!(prompt_continuation(&[1; 98304], 1, 6, 99), &[1]);
    }
    #[test]
    fn timing_cools_down_and_rechecks() {
        let mut t = DecodeTiming::default();
        assert!(t.direct());
        t.record(false, 500., 1);
        assert!(t.direct());
        t.record(false, 100., 1);
        for _ in 0..2 {
            assert!(!t.direct());
            t.record(true, 300., 2);
        }
        for _ in 0..24 {
            assert!(t.direct());
            t.record(false, 100., 1);
        }
        for _ in 0..16 {
            assert!(!t.direct());
            t.record(true, 200., 3);
        }
        assert!(t.direct());
    }
    #[test]
    fn expensive_rejections_back_off_but_fast_rounds_recover() {
        let mut t = DecodeTiming::default();
        for _ in 0..2 {
            t.record(false, 100., 1);
        }
        for pause in [24, 48, 96, 96] {
            assert!(!t.direct());
            t.record(true, 180., 1);
            for _ in 0..pause {
                assert!(t.direct());
                t.record(false, 100., 1);
            }
        }
        assert!(!t.direct());
        for _ in 0..3 {
            t.record(true, 200., 3);
        }
        assert_eq!(t.penalties, 0);
        assert!(!t.direct());
    }
    #[test]
    fn policy_tracks_reuse_and_limits() {
        let mut policy = DraftPolicy::default();
        for _ in 0..20 {
            policy.observe(4, 4, 95, 100);
        }
        assert_eq!(policy.length(), 6);
        policy.set_limit(Some(3)).unwrap();
        for _ in 0..20 {
            policy.observe(0, 4, 0, 100);
        }
        assert_eq!(policy.length(), 3);
        policy.set_limit(None).unwrap();
        assert_eq!(policy.length(), 1);
        assert!(policy.set_limit(Some(7)).is_err());
    }
}
