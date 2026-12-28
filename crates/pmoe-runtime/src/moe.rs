use crate::{LayerMetrics, math::*};
use anyhow::{Result, ensure};
use pmoe_cache::{Key, Ring};
use pmoe_format::{Archive, Tensor};
use rayon::prelude::*;

pub struct Mixer {
    gamma: Vec<f32>,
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
        Ok(Self {
            gamma: vector(m, &path("norm"), 8192)?,
            down: Matrix::load(m, &path(suffix), 8192, rows)?,
            up: Matrix::load(m, &path("up"), 256, 8192)?,
        })
    }
    pub fn mix_batch(&self, xs: &[Vec<f32>]) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        if !pmoe_metal::active() || xs.len() < 2 {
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
    fn gpu_experts(
        &self,
        leases: &[pmoe_cache::Lease],
        x: &[f32],
    ) -> Result<Vec<(Vec<f32>, std::time::Duration)>> {
        use pmoe_metal::{Job, batch};
        let guards = leases
            .iter()
            .map(|l| l.ready())
            .collect::<Result<Vec<_>>>()?;
        let [gate, up, down] = &self.weights;
        let mut jobs = Vec::with_capacity(16);
        for g in &guards {
            jobs.push(Job {
                buffer: g.buffer(),
                offset: 0,
                kind: gate.kind,
                rows: gate.rows(),
                x,
            });
            jobs.push(Job {
                buffer: g.buffer(),
                offset: gate.plane_size(),
                kind: up.kind,
                rows: up.rows(),
                x,
            });
        }
        let mut projected = batch(&jobs)?.into_iter();
        let hidden: Vec<_> = (0..guards.len())
            .map(|_| swiglu(projected.next().unwrap(), projected.next().unwrap()))
            .collect();
        let jobs: Vec<_> = guards
            .iter()
            .zip(&hidden)
            .map(|(g, h)| Job {
                buffer: g.buffer(),
                offset: gate.plane_size() + up.plane_size(),
                kind: down.kind,
                rows: down.rows(),
                x: h,
            })
            .collect();
        let y = batch(&jobs)?;
        Ok(y.into_iter().zip(guards.iter().map(|g| g.1)).collect())
    }
    pub fn forward(
        &self,
        x: &[f32],
        ring: &mut Ring,
        next: Option<&Self>,
        stats: &mut LayerMetrics,
    ) -> Result<Vec<f32>> {
        ring.begin_layer(self.id);
        let mut logits = self.router.mv(x);
        softmax(&mut logits);
        let selected = top(&logits, 8);
        let mut weights: Vec<_> = selected.iter().map(|&i| logits[i]).collect();
        let sum = weights.iter().map(|&v| v as f64).sum::<f64>() as f32;
        for w in &mut weights {
            *w /= sum.max(6.1035156e-5);
        }
        let leases = selected
            .iter()
            .map(|&id| ring.request(Key(self.id, id)))
            .collect::<Result<Vec<_>>>()?;
        stats.requests = leases.len() as u64;
        stats.cache_hits = leases.iter().filter(|l| l.hit).count();
        stats.prefetch_hits = leases.iter().filter(|l| l.predicted).count();
        if let Some(layer) = next {
            for id in top(&layer.router.mv(x), 8) {
                if ring.prefetch(Key(layer.id, id))? {
                    stats.prefetched += 1;
                }
            }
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
                if pmoe_metal::active()
                    && self.weights.iter().all(|t| pmoe_metal::supported(t.kind))
                {
                    return self.gpu_experts(&leases, x);
                }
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
        use pmoe_metal::{Job, batch};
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
            let mut gates = batch(&jobs)?;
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
            outputs.extend(batch(&jobs)?);
        }
        Ok((outputs, read_us))
    }
    /// Evaluate a verify batch of `B` tokens together: deduplicate active experts,
    /// enqueue all misses concurrently across the I/O pool, evaluate each unique
    /// expert once across its requesting tokens, and sum in deterministic order.
    pub fn forward_batch(
        &self,
        xs: &[Vec<f32>],
        ring: &mut Ring,
        next: Option<&Self>,
        stats: &mut LayerMetrics,
    ) -> Result<Vec<Vec<f32>>> {
        let b = xs.len();
        if b == 1 {
            return Ok(vec![self.forward(&xs[0], ring, next, stats)?]);
        }
        ring.begin_layer(self.id);
        let mut weights: Vec<Vec<f32>> = Vec::with_capacity(b);
        // Map unique expert id -> index in `unique` and list of (token_idx, slot_pos 0..8).
        let mut unique: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
        for (t, x) in xs.iter().enumerate() {
            let mut logits = self.router.mv(x);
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
        let mut slot_outputs: Vec<[Option<Vec<f32>>; 8]> =
            (0..b).map(|_| std::array::from_fn(|_| None)).collect();
        let max_pin = ring.capacity().saturating_sub(8).max(8);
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
        let use_metal =
            pmoe_metal::active() && self.weights.iter().all(|t| pmoe_metal::supported(t.kind));
        for (chunk_idx, chunk) in unique.chunks(max_pin).enumerate() {
            let leases = chunk
                .iter()
                .map(|&(eid, _)| ring.request(Key(self.id, eid)))
                .collect::<Result<Vec<_>>>()?;
            stats.requests += leases.len() as u64;
            stats.cache_hits += leases.iter().filter(|l| l.hit).count();
            stats.prefetch_hits += leases.iter().filter(|l| l.predicted).count();
            if chunk_idx == 0
                && let Some(layer) = next
            {
                let mut seen = [false; 256];
                let mut prefetched_count = 0usize;
                for x in xs {
                    if prefetched_count == 16 {
                        break;
                    }
                    for id in top(&layer.router.mv(x), 8) {
                        if !seen[id] && prefetched_count < 16 {
                            seen[id] = true;
                            if ring.prefetch(Key(layer.id, id))? {
                                stats.prefetched += 1;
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
        Ok(ys)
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
