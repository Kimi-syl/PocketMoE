use crate::{LayerMetrics, math::*};
use anyhow::{Result, ensure};
use pmoe_cache::{Key, Ring};
use pmoe_format::{Archive, Tensor};
use pmoe_quant::Kind;
use rayon::prelude::*;

pub struct Mixer {
    gamma: Vec<f32>,
    gamma_gpu: Option<pmoe_metal::Buffer>,
    down: Matrix,
    up: Matrix,
}
impl Mixer {
    pub fn load(m: &Archive, prefix: &str, final_mix: bool) -> Result<Self> {
        let path = |s: &str| format!("{prefix}_{s}.weight");
        let (suffix, rows) = if final_mix {
            ("down", 256)
        } else {
            ("down_inject", 260)
        };
        let gamma = vector(m, &path("norm"), 8192)?;
        let gamma_gpu = if pmoe_metal::active() {
            let mut buf = pmoe_metal::Buffer::new(gamma.len() * 4)?;
            for (dst, &v) in buf.chunks_exact_mut(4).zip(&gamma) {
                dst.copy_from_slice(&v.to_le_bytes());
            }
            Some(buf)
        } else {
            None
        };
        Ok(Self {
            gamma,
            gamma_gpu,
            down: Matrix::load(m, &path(suffix), 8192, rows)?,
            up: Matrix::load(m, &path("up"), 256, 8192)?,
        })
    }
    fn can_fuse_gpu(&self) -> bool {
        pmoe_metal::can_dispatch()
            && self.gamma_gpu.is_some()
            && self.down.shape.kind == Kind::Q8_0
            && matches!(self.up.shape.kind, Kind::Q8_0 | Kind::Q4K | Kind::Q5K)
    }
    pub(crate) fn metal(&self) -> Option<pmoe_metal::Mixer<'_>> {
        self.can_fuse_gpu().then(|| pmoe_metal::Mixer {
            gamma: self.gamma_gpu.as_ref().unwrap(),
            down_buf: &self.down.data,
            down_kind: self.down.shape.kind,
            down_rows: self.down.shape.rows(),
            up_buf: &self.up.data,
            up_kind: self.up.shape.kind,
        })
    }

    pub fn inputs<const N: usize>(
        &self,
        hs: &[Vec<f32>],
        matrices: [&Matrix; N],
        chained: bool,
    ) -> (Vec<Vec<f32>>, Vec<Vec<f32>>, [Vec<Vec<f32>>; N]) {
        if chained
            && hs.len() <= 8
            && let Some(mixer) = self.metal()
        {
            let xs: Vec<_> = hs.iter().map(Vec::as_slice).collect();
            let projections = matrices.map(Matrix::projection);
            if let Ok(result) = mixer.project(&xs, None, &projections) {
                let mut outputs = result.projected.into_iter();
                return (
                    result.mixed,
                    result.inject,
                    std::array::from_fn(|_| outputs.next().unwrap()),
                );
            }
        }
        let (mixed, inject) = self.mix_batch(hs);
        let refs: Vec<_> = mixed.iter().map(Vec::as_slice).collect();
        let projected = Matrix::group(matrices, &refs);
        (mixed, inject, projected)
    }

    pub fn head(&self, hs: &[&[f32]], output: &Matrix) -> Option<Vec<Vec<f32>>> {
        let result = self
            .metal()?
            .project(hs, None, &[output.projection()])
            .ok()?;
        result.projected.into_iter().next()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn after_attention(
        &self,
        hs: &mut [Vec<f32>],
        output: &Matrix,
        ys: &[Vec<f32>],
        inject: &[Vec<f32>],
        cur: &Moe,
        next: Option<&Moe>,
        chained: bool,
        carry: pmoe_metal::Carry,
    ) -> (
        Vec<Vec<f32>>,
        Vec<Vec<f32>>,
        Option<(Vec<Vec<f32>>, Option<Vec<Vec<f32>>>)>,
    ) {
        let mixer = self.metal().filter(|_| hs.len() <= 8);
        let routers: Vec<_> = std::iter::once(cur)
            .chain(next)
            .map(|m| m.router.projection())
            .collect();
        if chained && let Some(gpu) = &mixer {
            let refs: Vec<_> = hs.iter().map(Vec::as_slice).collect();
            let inputs: Vec<_> = ys.iter().map(Vec::as_slice).collect();
            let gates: Vec<_> = inject.iter().map(Vec::as_slice).collect();
            let blend = pmoe_metal::Blend {
                weight: &output.data,
                kind: output.shape.kind,
                inputs: &inputs,
                inject: &gates,
            };
            if let Ok(result) = gpu.project_cached(&refs, Some(&blend), &routers, true, carry) {
                // Publish residuals only when the entire command succeeded.
                for (dst, src) in hs.iter_mut().zip(result.residual.unwrap()) {
                    *dst = src;
                }
                let mut scores = result.projected.into_iter();
                return (
                    result.mixed,
                    result.inject,
                    Some((scores.next().unwrap(), scores.next())),
                );
            }
        }
        for ((h, y), inj) in hs.iter_mut().zip(output.many(ys)).zip(inject) {
            combine(h, &y, inj);
        }
        if let Some(gpu) = mixer {
            let refs: Vec<_> = hs.iter().map(Vec::as_slice).collect();
            if let Ok(result) =
                gpu.project_cached(&refs, None, &routers, true, pmoe_metal::Carry::default())
            {
                let mut scores = result.projected.into_iter();
                return (
                    result.mixed,
                    result.inject,
                    Some((scores.next().unwrap(), scores.next())),
                );
            }
        }
        let (mixed, injects) = self.mix_batch(hs);
        (mixed, injects, None)
    }
    pub fn mix_batch(&self, xs: &[Vec<f32>]) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        if self.can_fuse_gpu() && !xs.is_empty() {
            let gamma = self.gamma_gpu.as_ref().unwrap();
            let mut mixed = Vec::with_capacity(xs.len());
            let mut injects = Vec::with_capacity(xs.len());
            let mut ok = true;
            for chunk in xs.chunks(8) {
                let refs: Vec<&[f32]> = chunk.iter().map(Vec::as_slice).collect();
                match pmoe_metal::mixer(
                    gamma,
                    &self.down.data,
                    self.down.shape.kind,
                    self.down.shape.rows(),
                    &self.up.data,
                    self.up.shape.kind,
                    &refs,
                ) {
                    Ok((m, inj)) => {
                        mixed.extend(m);
                        injects.extend(inj);
                    }
                    Err(_) => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                return (mixed, injects);
            }
        }
        if !pmoe_metal::can_dispatch() || xs.len() < 2 {
            return xs.iter().map(|x| self.mix(x)).unzip();
        }
        let mut ns = xs.to_vec();
        for n in &mut ns {
            for (s, w) in n.chunks_exact_mut(2048).zip(self.gamma.chunks_exact(2048)) {
                norm(s, w);
            }
        }
        let mut zs = self.down.many(&ns);
        for z in &mut zs {
            for a in &mut z[..256] {
                *a = silu(*a * 0.25);
            }
        }
        let gates = self
            .up
            .mv_batch(&zs.iter().map(|z| &z[..256]).collect::<Vec<_>>());
        ns.into_iter()
            .zip(zs)
            .zip(gates)
            .map(|((n, z), gate)| {
                let mut mixed = vec![0.; 2048];
                for j in 0..8192 {
                    mixed[j % 2048] += 0.25 * n[j] * sigmoid(gate[j]);
                }
                (
                    mixed,
                    z[256..].iter().map(|a| 2. * sigmoid(*a * 0.25)).collect(),
                )
            })
            .unzip()
    }
    pub fn mix(&self, x: &[f32]) -> (Vec<f32>, Vec<f32>) {
        if self.can_fuse_gpu() {
            let gamma = self.gamma_gpu.as_ref().unwrap();
            if let Ok((mut mixed, mut injects)) = pmoe_metal::mixer(
                gamma,
                &self.down.data,
                self.down.shape.kind,
                self.down.shape.rows(),
                &self.up.data,
                self.up.shape.kind,
                &[x],
            ) {
                return (mixed.remove(0), injects.remove(0));
            }
        }
        let mut n = x.to_vec();
        for (s, w) in n.chunks_exact_mut(2048).zip(self.gamma.chunks_exact(2048)) {
            norm(s, w);
        }
        let mut z = self.down.mv(&n);
        for a in &mut z[..256] {
            *a = silu(*a * 0.25);
        }
        let inject = z[256..].iter().map(|a| 2. * sigmoid(*a * 0.25)).collect();
        let gate = self.up.mv(&z[..256]);
        let mut mixed = vec![0.; 2048];
        for j in 0..8192 {
            mixed[j % 2048] += 0.25 * n[j] * sigmoid(gate[j]);
        }
        (mixed, inject)
    }
}
pub fn combine(h: &mut [f32], x: &[f32], inject: &[f32]) {
    for (stream, &g) in h.chunks_exact_mut(2048).zip(inject) {
        for (v, y) in stream.iter_mut().zip(x) {
            *v += g * y;
        }
    }
}

// A failed command has not touched the recurrent state. Recompute only its
// output from the still-pinned weights. Never re-run attention or the router,
// and never consume a partially written Metal output buffer.
fn cpu_job(job: &pmoe_metal::Job<'_>) -> Result<Vec<f32>> {
    let stride = job.kind.bytes(job.x.len())?;
    let end = stride
        .checked_mul(job.rows)
        .and_then(|n| job.offset.checked_add(n))
        .ok_or_else(|| anyhow::anyhow!("expert slice overflow"))?;
    let bytes = job
        .buffer
        .get(job.offset..end)
        .ok_or_else(|| anyhow::anyhow!("expert slice outside buffer"))?;
    Ok(project_rows(job.kind, stride, bytes, job.x))
}

fn expert_batch(jobs: &[pmoe_metal::Job<'_>]) -> Result<Vec<Vec<f32>>> {
    if let Ok(outputs) = pmoe_metal::batch(jobs) {
        return Ok(outputs);
    }
    jobs.iter().map(cpu_job).collect()
}

fn recover_moe(
    xs: &[&[f32]],
    tasks: &[pmoe_metal::MoeExpertTask<'_>],
    shared: Option<&pmoe_metal::MoeSharedSpec<'_>>,
) -> Result<Vec<Vec<f32>>> {
    use pmoe_metal::Job;
    ensure!(
        !xs.is_empty()
            && xs.iter().all(|x| x.len() == 2048)
            && !tasks.is_empty()
            && tasks.iter().all(|t| t.token < xs.len())
            && shared.is_none_or(|sh| sh.alphas.len() == xs.len()),
        "invalid recovery tasks"
    );
    let mut outputs = vec![vec![0.; 2048]; xs.len()];
    let mut add = |t: usize, weight: f32, gate, up, down| -> Result<()> {
        let x = xs[t];
        let (buffer, offset, kind) = gate;
        let g = cpu_job(&Job {
            buffer,
            offset,
            kind,
            rows: 512,
            x,
        })?;
        let (buffer, offset, kind) = up;
        let u = cpu_job(&Job {
            buffer,
            offset,
            kind,
            rows: 512,
            x,
        })?;
        let (buffer, offset, kind) = down;
        let y = cpu_job(&Job {
            buffer,
            offset,
            kind,
            rows: 2048,
            x: &swiglu(g, u),
        })?;
        for (a, v) in outputs[t].iter_mut().zip(y) {
            *a = v.mul_add(weight, *a);
        }
        Ok(())
    };
    let mut ordered: Vec<_> = tasks.iter().collect();
    ordered.sort_by_key(|t| (t.token, t.rank));
    for t in ordered {
        add(
            t.token,
            t.weight,
            (t.buffer, t.gate_offset, t.gate_kind),
            (t.buffer, t.up_offset, t.up_kind),
            (t.buffer, t.down_offset, t.down_kind),
        )?;
    }
    if let Some(sh) = shared {
        for (t, &alpha) in sh.alphas.iter().enumerate() {
            add(
                t,
                alpha,
                (sh.gate_buf, 0, sh.gate_kind),
                (sh.up_buf, 0, sh.up_kind),
                (sh.down_buf, 0, sh.down_kind),
            )?;
        }
    }
    ensure!(
        outputs.iter().flatten().all(|x| x.is_finite()),
        "non-finite CPU expert recovery"
    );
    Ok(outputs)
}

fn fused_or_recover(
    xs: &[&[f32]],
    tasks: &[pmoe_metal::MoeExpertTask<'_>],
    shared: Option<&pmoe_metal::MoeSharedSpec<'_>>,
) -> Result<Vec<Vec<f32>>> {
    pmoe_metal::moe(xs, tasks, shared).or_else(|err| {
        recover_moe(xs, tasks, shared)
            .map_err(|cpu| anyhow::anyhow!("{err:#}; CPU recovery failed: {cpu:#}"))
    })
}

pub(crate) enum ChainNext<'a> {
    None,
    Delta {
        next_delta: pmoe_metal::DeltaLayer<'a>,
        state: pmoe_metal::DeltaUpdate<'a>,
        routers: Vec<pmoe_metal::Projection<'a>>,
        replay: Option<&'a mut pmoe_metal::DeltaTape>,
        save_post_hs: bool,
    },
    Mixer {
        next_mix: pmoe_metal::Mixer<'a>,
        projections: Vec<pmoe_metal::Projection<'a>>,
    },
}

pub(crate) enum ChainOutcome {
    Plain(Vec<Vec<f32>>),
    Delta(pmoe_metal::DeltaLayerResult),
    Mixer(pmoe_metal::MixResult),
}

pub struct Moe {
    id: usize,
    router: Matrix,
    weights: [Tensor; 3],
    shared: [Matrix; 3],
    shared_gate: Matrix,
}
fn swiglu(mut gate: Vec<f32>, up: Vec<f32>) -> Vec<f32> {
    for (v, a) in gate.iter_mut().zip(up) {
        *v = silu(*v) * a;
    }
    gate
}
impl Moe {
    pub fn load(m: &Archive, i: usize) -> Result<Self> {
        let path = |s: &str| format!("blk.{i}.ffn_{s}.weight");
        let weights = m.expert(i)?;
        ensure!(
            weights[0].dims == [2048, 512, 256],
            "unsupported experts at layer {i}"
        );
        Ok(Self {
            id: i,
            weights,
            router: Matrix::load(m, &path("gate_inp"), 2048, 256)?,
            shared_gate: Matrix::load(m, &path("gate_inp_shexp"), 2048, 1)?,
            shared: [
                Matrix::load(m, &path("gate_shexp"), 2048, 512)?,
                Matrix::load(m, &path("up_shexp"), 2048, 512)?,
                Matrix::load(m, &path("down_shexp"), 512, 2048)?,
            ],
        })
    }
    fn expert(&self, x: &[f32], data: &[u8]) -> Vec<f32> {
        let [g, u, d] = &self.weights;
        let (gate, rest) = data.split_at(g.plane_size());
        let (up, down) = rest.split_at(u.plane_size());
        let hidden = swiglu(projection(g, gate, x), projection(u, up, x));
        projection(d, down, &hidden)
    }
    pub(crate) fn router_projection(&self) -> pmoe_metal::Projection<'_> {
        self.router.projection()
    }
    fn can_fuse_shared(&self) -> bool {
        self.shared
            .iter()
            .all(|m| pmoe_metal::supported(m.shape.kind))
            && self.shared[0].shape.kind.block().0 == self.shared[1].shape.kind.block().0
    }
    fn shared_spec<'a>(&'a self, alphas: &'a [f32]) -> pmoe_metal::MoeSharedSpec<'a> {
        pmoe_metal::MoeSharedSpec {
            gate_buf: &self.shared[0].data,
            up_buf: &self.shared[1].data,
            down_buf: &self.shared[2].data,
            gate_kind: self.shared[0].shape.kind,
            up_kind: self.shared[1].shape.kind,
            down_kind: self.shared[2].shape.kind,
            alphas,
        }
    }
    fn gpu_fused_single(
        &self,
        leases: &[pmoe_cache::Lease],
        weights: &[f32],
        x: &[f32],
        shared_alpha: Option<f32>,
    ) -> Result<(Vec<f32>, u64, u64)> {
        let wait = std::time::Instant::now();
        let guards = leases
            .iter()
            .map(|l| l.ready())
            .collect::<Result<Vec<_>>>()?;
        let ready_us = wait.elapsed().as_micros() as u64;
        let read_us: u64 = guards.iter().map(|g| g.1.as_micros() as u64).sum();
        let [gate, up, down] = &self.weights;
        let up_off = gate.plane_size();
        let down_off = up_off + up.plane_size();
        let tasks: Vec<_> = guards
            .iter()
            .zip(weights)
            .enumerate()
            .map(|(rank, (g, &weight))| pmoe_metal::MoeExpertTask {
                rank,
                buffer: g.buffer(),
                gate_offset: 0,
                up_offset: up_off,
                down_offset: down_off,
                gate_kind: gate.kind,
                up_kind: up.kind,
                down_kind: down.kind,
                token: 0,
                weight,
            })
            .collect();
        let alphas = [shared_alpha.unwrap_or(0.0)];
        let spec = shared_alpha.map(|_| self.shared_spec(&alphas));
        let mut out = fused_or_recover(&[x], &tasks, spec.as_ref())?;
        Ok((out.remove(0), read_us, ready_us))
    }
    pub fn forward_with_logits(
        &self,
        x: &[f32],
        ring: &mut Ring,
        next: Option<&Self>,
        precomputed: Option<(Vec<f32>, Option<Vec<f32>>)>,
        stats: &mut LayerMetrics,
    ) -> Result<Vec<f32>> {
        stats.prefetched = ring.begin_layer(self.id);
        let (mut logits, next_logits) = if let Some(pair) = precomputed {
            pair
        } else if let Some(layer) = next {
            let [mut cur, mut nxt] = Matrix::group([&self.router, &layer.router], &[x]);
            (cur.pop().unwrap(), Some(nxt.pop().unwrap()))
        } else {
            (self.router.mv(x), None)
        };
        softmax(&mut logits);
        let selected = top(&logits, 8);
        let mut weights: Vec<_> = selected.iter().map(|&i| logits[i]).collect();
        let sum = weights.iter().map(|&v| v as f64).sum::<f64>() as f32;
        for w in &mut weights {
            *w /= sum.max(6.1035156e-5);
        }
        let leases = ring.request_batch(self.id, selected.iter().copied())?;
        stats.requests = leases.len() as u64;
        stats.cache_hits = leases.iter().filter(|l| l.hit).count();
        stats.prefetch_hits = leases.iter().filter(|l| l.predicted).count();
        if let (Some(layer), Some(nlogits)) = (next, next_logits) {
            for id in top(&nlogits, 8) {
                ring.prefetch(Key(layer.id, id))?;
            }
        }
        let use_metal = pmoe_metal::can_dispatch()
            && self
                .weights
                .iter()
                .all(|t| pmoe_metal::supported(t.kind) && t.kind.block().0 >= 32);
        if use_metal && self.weights[0].kind.block().0 == self.weights[1].kind.block().0 {
            let alpha = sigmoid(self.shared_gate.mv(x)[0]);
            if self.can_fuse_shared() {
                // Shared and routed projections use one scratch arena and queue.
                // Splitting the shared expert adds two serialized GPU waits.
                let (y, read_us, ready_us) =
                    self.gpu_fused_single(&leases, &weights, x, Some(alpha))?;
                stats.ready_us += ready_us;
                stats.read_us += read_us;
                return Ok(y);
            }
            // Overlap shared expert compute with pending NVMe reads, then run
            // all 8 routed experts in one fused Metal command buffer.
            let run_shared = || {
                let [g, u, d] = &self.shared;
                let [gate, up] = Matrix::group([g, u], &[x]).map(|mut rows| rows.pop().unwrap());
                let mut out = d.mv(&swiglu(gate, up));
                out.iter_mut().for_each(|v| *v *= alpha);
                out
            };
            let (routed, shared) = rayon::join(
                || self.gpu_fused_single(&leases, &weights, x, None),
                run_shared,
            );
            let (mut y, read_us, ready_us) = routed?;
            stats.ready_us += ready_us;
            stats.read_us += read_us;
            for (v, a) in y.iter_mut().zip(shared) {
                *v += a;
            }
            return Ok(y);
        }
        let shared = || {
            let [g, u, d] = &self.shared;
            let [gate, up] = Matrix::group([g, u], &[x]).map(|mut rows| rows.pop().unwrap());
            let mut out = d.mv(&swiglu(gate, up));
            let alpha = sigmoid(self.shared_gate.mv(x)[0]);
            out.iter_mut().for_each(|v| *v *= alpha);
            out
        };
        let (routed, shared) = rayon::join(
            || {
                leases
                    .par_iter()
                    .map(|l| l.read(|bytes| self.expert(x, bytes)))
                    .collect::<Result<Vec<_>>>()
            },
            shared,
        );
        let mut y = vec![0.; 2048];
        for ((values, io), weight) in routed?.into_iter().zip(weights) {
            stats.read_us += io.as_micros() as u64;
            for (v, a) in y.iter_mut().zip(values) {
                *v += a * weight;
            }
        }
        for (v, a) in y.iter_mut().zip(shared) {
            *v += a;
        }
        Ok(y)
    }
    fn gpu_experts_batch(
        &self,
        leases: &[&pmoe_cache::Lease],
        pairs: &[(usize, usize)],
        xs: &[Vec<f32>],
    ) -> Result<(Vec<Vec<f32>>, u64)> {
        use pmoe_metal::Job;
        let guards = leases
            .iter()
            .map(|l| l.ready())
            .collect::<Result<Vec<_>>>()?;
        let read_us: u64 = guards.iter().map(|g| g.1.as_micros() as u64).sum();
        let [gate, up, down] = &self.weights;
        let mut hidden = Vec::with_capacity(pairs.len());
        for chunk in pairs.chunks(64) {
            let mut jobs = Vec::with_capacity(chunk.len() * 2);
            for &(u, t) in chunk {
                jobs.push(Job {
                    buffer: guards[u].buffer(),
                    offset: 0,
                    kind: gate.kind,
                    rows: gate.rows(),
                    x: &xs[t],
                });
            }
            for &(u, t) in chunk {
                jobs.push(Job {
                    buffer: guards[u].buffer(),
                    offset: gate.plane_size(),
                    kind: up.kind,
                    rows: up.rows(),
                    x: &xs[t],
                });
            }
            let mut gates = expert_batch(&jobs)?;
            let ups = gates.split_off(chunk.len());
            hidden.extend(gates.into_iter().zip(ups).map(|(g, u)| swiglu(g, u)));
        }
        let mut outputs = Vec::with_capacity(pairs.len());
        for (chunk, h_chunk) in pairs.chunks(64).zip(hidden.chunks(64)) {
            let jobs: Vec<_> = chunk
                .iter()
                .zip(h_chunk)
                .map(|(&(u, _), h)| Job {
                    buffer: guards[u].buffer(),
                    offset: gate.plane_size() + up.plane_size(),
                    kind: down.kind,
                    rows: down.rows(),
                    x: h,
                })
                .collect();
            outputs.extend(expert_batch(&jobs)?);
        }
        Ok((outputs, read_us))
    }
    /// Evaluate a verify batch of `B` tokens together: deduplicate active experts,
    /// enqueue all misses concurrently across the I/O pool, evaluate each unique
    /// expert once across its requesting tokens, and sum in deterministic order.
    /// Optionally chains into the next layer's DeltaNet or QSA mixer in ONE Metal command buffer.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_batch_chained(
        &self,
        xs: &[Vec<f32>],
        hs: &[Vec<f32>],
        ffn_injects: &[Vec<f32>],
        ring: &mut Ring,
        next: Option<&Self>,
        precomputed: Option<(Vec<Vec<f32>>, Option<Vec<Vec<f32>>>)>,
        chain: ChainNext<'_>,
        carry: pmoe_metal::Carry,
        stats: &mut LayerMetrics,
    ) -> Result<ChainOutcome> {
        let b = xs.len();
        // The cached FFN input is a single-token handoff; verify batches keep
        // their per-task activation slots while still reusing the residual.
        let carry = pmoe_metal::Carry {
            residual: carry.residual && b <= 8,
            ffn: carry.ffn && b == 1,
        };
        if b == 1 && matches!(chain, ChainNext::None) {
            let single = precomputed.map(|(mut c, n)| (c.remove(0), n.map(|mut v| v.remove(0))));
            return Ok(ChainOutcome::Plain(vec![
                self.forward_with_logits(&xs[0], ring, next, single, stats)?,
            ]));
        }
        stats.prefetched = ring.begin_layer(self.id);
        let (router_logits, next_router_logits) = if let Some(pair) = precomputed {
            pair
        } else {
            let x_refs: Vec<&[f32]> = xs.iter().map(Vec::as_slice).collect();
            if let Some(layer) = next {
                let [cur, nxt] = Matrix::group([&self.router, &layer.router], &x_refs);
                (cur, Some(nxt))
            } else {
                (self.router.mv_batch(&x_refs), None)
            }
        };
        let mut weights: Vec<Vec<f32>> = Vec::with_capacity(b);
        // Map unique expert id -> index in `unique` and list of (token_idx, slot_pos 0..8).
        let mut unique: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
        for (t, mut logits) in router_logits.into_iter().enumerate() {
            softmax(&mut logits);
            let sel = top(&logits, 8);
            let mut w: Vec<_> = sel.iter().map(|&i| logits[i]).collect();
            let sum = w.iter().map(|&v| v as f64).sum::<f64>() as f32;
            for v in &mut w {
                *v /= sum.max(6.1035156e-5);
            }
            for (slot_pos, &eid) in sel.iter().enumerate() {
                if let Some((_, uses)) = unique.iter_mut().find(|(id, _)| *id == eid) {
                    uses.push((t, slot_pos));
                } else {
                    unique.push((eid, vec![(t, slot_pos)]));
                }
            }
            weights.push(w);
        }
        let max_pin = ring.capacity().saturating_sub(8).max(8);
        let use_metal = pmoe_metal::can_dispatch()
            && self
                .weights
                .iter()
                .all(|t| pmoe_metal::supported(t.kind) && t.kind.block().0 >= 32);
        let total_pairs: usize = unique.iter().map(|(_, u)| u.len()).sum();

        // Fused GPU fast path for batches up to 8 tokens (direct decode + DFlash verify + prefill):
        // executes gate+up -> SwiGLU+quant -> down -> weighted reduction (and optional next-layer
        // DeltaNet or QSA input mixer) in one Metal command buffer.
        if use_metal
            && b <= 8
            && total_pairs <= 64
            && unique.len() <= max_pin
            && self.weights[0].kind.block().0 == self.weights[1].kind.block().0
        {
            let leases = ring.request_batch(self.id, unique.iter().map(|&(id, _)| id))?;
            stats.requests += leases.len() as u64;
            stats.cache_hits += leases.iter().filter(|l| l.hit).count();
            stats.prefetch_hits += leases.iter().filter(|l| l.predicted).count();
            if let (Some(layer), Some(nxt_list)) = (next, next_router_logits.as_ref()) {
                let mut seen = [false; 256];
                let mut prefetched_count = 0usize;
                for nlogits in nxt_list {
                    if prefetched_count == 16 {
                        break;
                    }
                    for id in top(nlogits, 8) {
                        if !seen[id] && prefetched_count < 16 {
                            seen[id] = true;
                            if ring.prefetch(Key(layer.id, id))? {
                                prefetched_count += 1;
                            }
                        }
                    }
                }
            }
            let alphas: Vec<f32> = xs
                .iter()
                .map(|x| sigmoid(self.shared_gate.mv(x)[0]))
                .collect();
            let refs: Vec<&[f32]> = xs.iter().map(Vec::as_slice).collect();
            // Don't break a chain based on a racy observation of the I/O
            // queue. The CPU add would otherwise run after the shared expert
            // and silently change reduction order across identical requests.
            let fuse_shared = self.can_fuse_shared();
            let keep_chain = fuse_shared && !matches!(chain, ChainNext::None);
            let late = if !keep_chain && unique.len() >= 16 {
                single_late(
                    leases
                        .iter()
                        .zip(&unique)
                        .map(|(l, (_, uses))| (l.is_ready(), uses.len())),
                )
            } else {
                None
            };
            let [gate, up, down] = &self.weights;
            let up_off = gate.plane_size();
            let down_off = up_off + up.plane_size();

            if keep_chain {
                let wait = std::time::Instant::now();
                let guards = leases
                    .iter()
                    .map(|l| l.ready())
                    .collect::<Result<Vec<_>>>()?;
                let ready_us = wait.elapsed().as_micros() as u64;
                let read_us: u64 = guards.iter().map(|g| g.1.as_micros() as u64).sum();
                let mut tasks = Vec::with_capacity(total_pairs);
                for (u_idx, (_, uses)) in unique.iter().enumerate() {
                    for &(t, slot_pos) in uses {
                        tasks.push(pmoe_metal::MoeExpertTask {
                            buffer: guards[u_idx].buffer(),
                            gate_offset: 0,
                            up_offset: up_off,
                            down_offset: down_off,
                            gate_kind: gate.kind,
                            up_kind: up.kind,
                            down_kind: down.kind,
                            token: t,
                            rank: slot_pos,
                            weight: weights[t][slot_pos],
                        });
                    }
                }
                let spec = self.shared_spec(&alphas);
                let hs_refs: Vec<&[f32]> = hs.iter().map(Vec::as_slice).collect();
                let inj_refs: Vec<&[f32]> = ffn_injects.iter().map(Vec::as_slice).collect();
                stats.ready_us += ready_us;
                stats.read_us += read_us;
                match chain {
                    ChainNext::Delta {
                        next_delta,
                        state,
                        routers,
                        save_post_hs,
                        replay,
                    } => {
                        if let Ok(res) = pmoe_metal::moe_and_delta_cached(
                            &refs,
                            &tasks,
                            Some(&spec),
                            &inj_refs,
                            &hs_refs,
                            &next_delta,
                            state,
                            &routers,
                            save_post_hs,
                            replay,
                            carry,
                        ) {
                            return Ok(ChainOutcome::Delta(res));
                        }
                        return Ok(ChainOutcome::Plain(recover_moe(
                            &refs,
                            &tasks,
                            Some(&spec),
                        )?));
                    }
                    ChainNext::Mixer {
                        next_mix,
                        projections,
                    } => {
                        if let Ok(res) = pmoe_metal::moe_and_mixer_cached(
                            &refs,
                            &tasks,
                            Some(&spec),
                            &inj_refs,
                            &hs_refs,
                            &next_mix,
                            &projections,
                            false,
                            carry,
                        ) {
                            return Ok(ChainOutcome::Mixer(res));
                        }
                        return Ok(ChainOutcome::Plain(recover_moe(
                            &refs,
                            &tasks,
                            Some(&spec),
                        )?));
                    }
                    ChainNext::None => unreachable!(),
                }
            }

            let run_gpu = || -> Result<(Vec<Vec<f32>>, u64, u64)> {
                let wait = std::time::Instant::now();
                let mut guards = Vec::with_capacity(unique.len());
                let mut map = vec![None; unique.len()];
                for (u_idx, lease) in leases.iter().enumerate() {
                    if Some(u_idx) == late {
                        continue;
                    }
                    map[u_idx] = Some(guards.len());
                    guards.push(lease.ready()?);
                }
                let ready_us = wait.elapsed().as_micros() as u64;
                let read_us: u64 = guards.iter().map(|g| g.1.as_micros() as u64).sum();
                let mut tasks = Vec::with_capacity(total_pairs);
                for (u_idx, (_, uses)) in unique.iter().enumerate() {
                    let Some(g_idx) = map[u_idx] else { continue };
                    for &(t, slot_pos) in uses {
                        tasks.push(pmoe_metal::MoeExpertTask {
                            buffer: guards[g_idx].buffer(),
                            gate_offset: 0,
                            up_offset: up_off,
                            down_offset: down_off,
                            gate_kind: gate.kind,
                            up_kind: up.kind,
                            down_kind: down.kind,
                            token: t,
                            rank: slot_pos,
                            weight: weights[t][slot_pos],
                        });
                    }
                }
                let spec = fuse_shared.then(|| self.shared_spec(&alphas));
                let ys = fused_or_recover(&refs, &tasks, spec.as_ref())?;
                Ok((ys, read_us, ready_us))
            };
            let run_shared = || -> Vec<Vec<f32>> {
                let [g, u, d] = &self.shared;
                let [gs, us] = Matrix::group([g, u], &refs);
                let hs: Vec<Vec<f32>> = gs.into_iter().zip(us).map(|(a, b)| swiglu(a, b)).collect();
                let h_refs: Vec<&[f32]> = hs.iter().map(Vec::as_slice).collect();
                let mut outs = d.mv_batch(&h_refs);
                for (out, &alpha) in outs.iter_mut().zip(&alphas) {
                    out.iter_mut().for_each(|v| *v *= alpha);
                }
                outs
            };

            let (ys, read_us, ready_us) = if let Some(u) = late {
                let (t, slot) = unique[u].1[0];
                let ((gpu_res, shared_res), cpu_res) = rayon::join(
                    || {
                        if fuse_shared {
                            (run_gpu(), Vec::new())
                        } else {
                            rayon::join(run_gpu, run_shared)
                        }
                    },
                    || leases[u].read(|bytes| (t, slot, self.expert(&xs[t], bytes))),
                );
                let (mut ys, mut read_us, ready_us) = gpu_res?;
                for (y, sh) in ys.iter_mut().zip(shared_res) {
                    for (v, a) in y.iter_mut().zip(sh) {
                        *v += a;
                    }
                }
                let ((lt, lslot, vals), io) = cpu_res?;
                let w = weights[lt][lslot];
                for (v, a) in ys[lt].iter_mut().zip(vals) {
                    *v += a * w;
                }
                read_us += io.as_micros() as u64;
                (ys, read_us, ready_us)
            } else if fuse_shared {
                run_gpu()?
            } else {
                let (gpu_res, shared_res) = rayon::join(run_gpu, run_shared);
                let (mut ys, read_us, ready_us) = gpu_res?;
                for (y, sh) in ys.iter_mut().zip(shared_res) {
                    for (v, a) in y.iter_mut().zip(sh) {
                        *v += a;
                    }
                }
                (ys, read_us, ready_us)
            };
            stats.ready_us += ready_us;
            stats.read_us += read_us;
            return Ok(ChainOutcome::Plain(ys));
        }

        let mut slot_outputs: Vec<[Option<Vec<f32>>; 8]> =
            (0..b).map(|_| std::array::from_fn(|_| None)).collect();
        let mut shared_out: Option<Vec<Vec<f32>>> = None;
        let run_shared = || -> Vec<Vec<f32>> {
            let [g, u, d] = &self.shared;
            let refs: Vec<&[f32]> = xs.iter().map(Vec::as_slice).collect();
            let [gs, us] = Matrix::group([g, u], &refs);
            let hs: Vec<Vec<f32>> = gs.into_iter().zip(us).map(|(a, b)| swiglu(a, b)).collect();
            let h_refs: Vec<&[f32]> = hs.iter().map(Vec::as_slice).collect();
            let mut outs = d.mv_batch(&h_refs);
            for (out, x) in outs.iter_mut().zip(xs) {
                let alpha = sigmoid(self.shared_gate.mv(x)[0]);
                out.iter_mut().for_each(|v| *v *= alpha);
            }
            outs
        };
        for (chunk_idx, chunk) in unique.chunks(max_pin).enumerate() {
            let leases = ring.request_batch(self.id, chunk.iter().map(|&(id, _)| id))?;
            stats.requests += leases.len() as u64;
            stats.cache_hits += leases.iter().filter(|l| l.hit).count();
            stats.prefetch_hits += leases.iter().filter(|l| l.predicted).count();
            if chunk_idx == 0
                && let (Some(layer), Some(nxt_list)) = (next, next_router_logits.as_ref())
            {
                let mut seen = [false; 256];
                let mut prefetched_count = 0usize;
                for nlogits in nxt_list {
                    if prefetched_count == 16 {
                        break;
                    }
                    for id in top(nlogits, 8) {
                        if !seen[id] && prefetched_count < 16 {
                            seen[id] = true;
                            if ring.prefetch(Key(layer.id, id))? {
                                prefetched_count += 1;
                            }
                        }
                    }
                }
            }
            let compute_routed = || -> Result<(Vec<(usize, usize, Vec<f32>)>, u64)> {
                if use_metal {
                    // Let a late, single-use expert finish on CPU while Metal
                    // processes the resident group. Never split a reused expert.
                    let late = if chunk.len() >= 16 {
                        single_late(
                            leases
                                .iter()
                                .zip(chunk)
                                .map(|(l, (_, uses))| (l.is_ready(), uses.len())),
                        )
                    } else {
                        None
                    };
                    let mut gpu = Vec::new();
                    let mut pairs = Vec::new();
                    let mut targets = Vec::new();
                    for (u_idx, (_, uses)) in chunk.iter().enumerate() {
                        if Some(u_idx) == late {
                            continue;
                        }
                        for &(t, slot_pos) in uses {
                            pairs.push((gpu.len(), t));
                            targets.push((t, slot_pos));
                        }
                        gpu.push(&leases[u_idx]);
                    }
                    let run_gpu = || self.gpu_experts_batch(&gpu, &pairs, xs);
                    let (gpu_result, cpu_result) = if let Some(u) = late {
                        let (t, slot) = chunk[u].1[0];
                        let (a, b) = rayon::join(run_gpu, || {
                            leases[u].read(|bytes| (t, slot, self.expert(&xs[t], bytes)))
                        });
                        (a, Some(b?))
                    } else {
                        (run_gpu(), None)
                    };
                    let (outs, mut read_us) = gpu_result?;
                    let mut mapped: Vec<_> = targets
                        .into_iter()
                        .zip(outs)
                        .map(|((t, slot_pos), v)| (t, slot_pos, v))
                        .collect();
                    if let Some((row, io)) = cpu_result {
                        mapped.push(row);
                        read_us += io.as_micros() as u64;
                    }
                    return Ok((mapped, read_us));
                }
                let per_expert: Vec<(Vec<(usize, usize, Vec<f32>)>, u64)> = leases
                    .par_iter()
                    .zip(chunk.par_iter())
                    .map(|(lease, (_, uses))| -> Result<_> {
                        let (vals, io) = lease.read(|bytes| {
                            uses.iter()
                                .map(|&(t, slot_pos)| (t, slot_pos, self.expert(&xs[t], bytes)))
                                .collect::<Vec<_>>()
                        })?;
                        Ok((vals, io.as_micros() as u64))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let mut read_us = 0u64;
                let mut flat = Vec::new();
                for (vals, us) in per_expert {
                    read_us += us;
                    flat.extend(vals);
                }
                Ok((flat, read_us))
            };
            let routed = if chunk_idx == 0 {
                let (r, s) = rayon::join(compute_routed, run_shared);
                shared_out = Some(s);
                r?
            } else {
                compute_routed()?
            };
            stats.read_us += routed.1;
            for (t, slot_pos, vals) in routed.0 {
                slot_outputs[t][slot_pos] = Some(vals);
            }
        }
        let shared = shared_out.unwrap_or_else(run_shared);
        let mut ys = Vec::with_capacity(b);
        for ((slots, w), sh) in slot_outputs.into_iter().zip(weights).zip(shared) {
            let mut y = vec![0.; 2048];
            for (opt, weight) in slots.into_iter().zip(w) {
                let values = opt.expect("missing expert output");
                for (v, a) in y.iter_mut().zip(values) {
                    *v += a * weight;
                }
            }
            for (v, a) in y.iter_mut().zip(sh) {
                *v += a;
            }
            ys.push(y);
        }
        Ok(ChainOutcome::Plain(ys))
    }
}

fn single_late(states: impl Iterator<Item = (bool, usize)>) -> Option<usize> {
    let mut late = None;
    for (i, (ready, uses)) in states.enumerate() {
        if !ready {
            if uses != 1 || late.is_some() {
                return None;
            }
            late = Some(i);
        }
    }
    late
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn failed_dispatch_recovers_routed_and_shared_once() -> Result<()> {
        // Construct rows which select only x[0], for a non-zero reference with
        // different weights per token. No Metal device is active in this test.
        use pmoe_metal::{Buffer, MoeExpertTask, MoeSharedSpec};
        let k = Kind::Q8_0;
        let make = |cols, rows| -> Result<Buffer> {
            let stride = k.bytes(cols)?;
            let mut data = Buffer::new(rows * stride)?;
            for row in data.chunks_exact_mut(stride) {
                row[..3].copy_from_slice(&[0, 0x3c, 1]);
            }
            Ok(data)
        };
        let g = make(2048, 512)?;
        let d = make(512, 2048)?;
        let mut packed = Buffer::new(2 * g.len() + d.len())?;
        packed[..g.len()].copy_from_slice(&g);
        packed[g.len()..2 * g.len()].copy_from_slice(&g);
        packed[2 * g.len()..].copy_from_slice(&d);
        let task = |token, weight| MoeExpertTask {
            rank: 0,
            buffer: &packed,
            gate_offset: 0,
            up_offset: g.len(),
            down_offset: 2 * g.len(),
            gate_kind: k,
            up_kind: k,
            down_kind: k,
            token,
            weight,
        };
        let sh = MoeSharedSpec {
            gate_buf: &g,
            up_buf: &g,
            down_buf: &d,
            gate_kind: k,
            up_kind: k,
            down_kind: k,
            alphas: &[0.25, 0.5],
        };
        let xs: &[&[f32]] = &[&[1.; 2048], &[2.; 2048]];
        let tasks = [task(1, 0.5), task(0, 0.25), task(0, 0.25)];
        let result = fused_or_recover(xs, &tasks, Some(&sh))?;
        for (row, expected) in result.iter().zip([0.75 * silu(1.), 2. * silu(2.)]) {
            assert_eq!(row.len(), 2048);
            assert!(row.iter().all(|v| (v - expected).abs() < 0.01));
        }
        // Using deliberately cancelling contributions makes a changed
        // reduction order observable even with identical expert weights.
        let mut ranked = [task(0, 1e9), task(0, -1e9), task(0, 0.5)];
        for (rank, t) in ranked.iter_mut().enumerate() {
            t.rank = rank;
        }
        let expected = recover_moe(xs, &ranked, None)?;
        assert!(expected[0][0].abs() > 0.1);
        ranked.reverse();
        assert_eq!(expected, recover_moe(xs, &ranked, None)?);
        let mut bad = task(0, 1.);
        bad.down_offset = usize::MAX;
        assert!(fused_or_recover(xs, &[bad], None).is_err());
        Ok(())
    }

    #[test]
    fn split_only_one_pending_single_use_expert() {
        assert_eq!(
            single_late([(true, 2), (false, 1), (true, 1)].into_iter()),
            Some(1)
        );
        for states in [
            [(true, 1), (true, 1)],
            [(true, 1), (false, 2)],
            [(false, 1), (false, 1)],
        ] {
            assert_eq!(single_late(states.into_iter()), None);
        }
    }
}
