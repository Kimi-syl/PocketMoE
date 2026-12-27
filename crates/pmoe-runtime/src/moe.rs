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
            let mut out = d.mv(&swiglu(g.mv(x), u.mv(x)));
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
}
