use crate::math::*;
use anyhow::Result;
use pmoe_format::Archive;
use pmoe_memory::Sequence;
use pmoe_quant::{Input, Kind};
use rayon::prelude::*;

pub struct Qsa {
    q: Matrix,
    k: Matrix,
    v: Matrix,
    out: Matrix,
    iq: Matrix,
    ik: Matrix,
    qn: Vec<f32>,
    kn: Vec<f32>,
    iqn: Vec<f32>,
    ikn: Vec<f32>,
}
fn rope(x: &mut [f32], pos: usize) {
    rotate(x, pos, 64, 10_000_000.0)
}
impl Qsa {
    pub fn load(m: &Archive, i: usize) -> Result<Self> {
        let path = |s: &str| format!("blk.{i}.{s}.weight");
        Ok(Self {
            q: Matrix::load(m, &path("attn_q"), 2048, 8192)?,
            k: Matrix::load(m, &path("attn_k"), 2048, 512)?,
            v: Matrix::load(m, &path("attn_v"), 2048, 512)?,
            out: Matrix::load(m, &path("attn_output"), 4096, 2048)?,
            iq: Matrix::load(m, &path("indexer.q_proj"), 2048, 512)?,
            ik: Matrix::load(m, &path("indexer.k_proj"), 2048, 128)?,
            qn: vector(m, &path("attn_q_norm"), 256)?,
            kn: vector(m, &path("attn_k_norm"), 256)?,
            iqn: vector(m, &path("indexer.q_norm"), 128)?,
            ikn: vector(m, &path("indexer.k_norm"), 128)?,
        })
    }
    fn select_at(
        &self,
        x: &[f32],
        seq: &mut Sequence,
        slot: usize,
        pos: usize,
    ) -> Result<Vec<usize>> {
        let count = pos + 1;
        let pools = count / 4;
        if count.is_multiple_of(4) {
            let mut row = [0.; 128];
            for t in count - 4..count {
                for (a, b) in row.iter_mut().zip(seq.index(slot, t, false)) {
                    *a += b * 0.25;
                }
            }
            norm(&mut row, &self.ikn);
            rope(&mut row, count - 4);
            seq.store_pool_at(slot, pos, &row)?;
        }
        // All complete pools fit until the 513th. The partial tail is always visible.
        // The query's own incomplete pool is traversed newest first. The
        // order matters to online softmax rounding before the next Q8 input.
        if pools <= 512 {
            return Ok((0..4 * pools).chain((4 * pools..count).rev()).collect());
        }
        let mut q = self.iq.mv(x);
        for h in q.chunks_exact_mut(128) {
            norm(h, &self.iqn);
            rope(h, count - 1);
        }
        let scores: Vec<f32> = (0..pools)
            .into_par_iter()
            .map(|p| {
                let k = seq.index(slot, p * 4 + 3, true);
                q.chunks_exact(128).map(|h| dot(&k, h).max(0.)).sum::<f32>()
            })
            .collect();
        let mut picked = top(&scores, 512);
        picked.sort_unstable();
        Ok(picked
            .into_iter()
            .flat_map(|i| 4 * i..4 * i + 4)
            .chain((4 * pools..count).rev())
            .collect())
    }
    fn attend_one(
        &self,
        x: &[f32],
        mut q: Vec<f32>,
        mut k: Vec<f32>,
        mut v: Vec<f32>,
        ik: &[f32],
        seq: &mut Sequence,
        slot: usize,
        pos: usize,
    ) -> Result<Vec<f32>> {
        for h in k.chunks_exact_mut(256) {
            norm(h, &self.kn);
            rope(h, pos);
            hadamard(h);
        }
        for h in v.chunks_exact_mut(64) {
            hadamard(h);
        }
        seq.store_at(slot, pos, &k, &v, ik)?;
        let visible = self.select_at(x, seq, slot, pos)?;
        let mut y = vec![0.; 4096];
        y.par_chunks_exact_mut(256)
            .zip(q.par_chunks_exact_mut(512))
            .enumerate()
            .for_each(|(h, (out, row))| {
                let (query, gate) = row.split_at_mut(256);
                norm(query, &self.qn);
                rope(query, pos);
                hadamard(query);
                let input = Input::new(Kind::Q4_0, query);
                let mut peak = f32::NEG_INFINITY;
                let mut mass = 0f32;
                let mut value = [0.; 256];
                for &t in &visible {
                    let score = input.dot(seq.kv(slot, t, h / 8, false)) / 16.;
                    if score > peak {
                        let factor = (peak - score).exp();
                        for a in &mut *out {
                            *a *= factor;
                        }
                        mass *= factor;
                        peak = score;
                    }
                    let prob = (score - peak).exp();
                    mass += prob;
                    Kind::Q4_0
                        .decode(seq.kv(slot, t, h / 8, true), &mut value)
                        .unwrap();
                    for (a, b) in out.iter_mut().zip(value) {
                        *a += prob * b;
                    }
                }
                let scale = mass.recip();
                for a in &mut *out {
                    *a *= scale;
                }
                for v in out.chunks_exact_mut(64) {
                    hadamard(v);
                }
                for (a, b) in out.iter_mut().zip(gate) {
                    *a *= sigmoid(*b);
                }
            });
        Ok(y)
    }
    pub fn forward(&self, x: &[f32], seq: &mut Sequence, slot: usize) -> Result<Vec<f32>> {
        let pos = seq.pos();
        let q = self.q.mv(x);
        let k = self.k.mv(x);
        let v = self.v.mv(x);
        let ik = self.ik.mv(x);
        let y = self.attend_one(x, q, k, v, &ik, seq, slot, pos)?;
        Ok(self.out.mv(&y))
    }
    pub fn forward_batch(
        &self,
        xs: &[Vec<f32>],
        seq: &mut Sequence,
        slot: usize,
        base_pos: usize,
    ) -> Result<Vec<Vec<f32>>> {
        let refs: Vec<&[f32]> = xs.iter().map(Vec::as_slice).collect();
        let qs = self.q.mv_batch(&refs);
        let ks = self.k.mv_batch(&refs);
        let vs = self.v.mv_batch(&refs);
        let iks = self.ik.mv_batch(&refs);
        let mut ys = Vec::with_capacity(xs.len());
        for (i, (((q, k), v), ik)) in qs.into_iter().zip(ks).zip(vs).zip(&iks).enumerate() {
            ys.push(self.attend_one(&xs[i], q, k, v, ik, seq, slot, base_pos + i)?);
        }
        let y_refs: Vec<&[f32]> = ys.iter().map(Vec::as_slice).collect();
        Ok(self.out.mv_batch(&y_refs))
    }
}
