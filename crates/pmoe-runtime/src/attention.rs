use crate::math::*;
use anyhow::Result;
use pmoe_format::Archive;
use pmoe_memory::Sequence;
use pmoe_quant::{Input, Kind};
use rayon::prelude::*;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn first_sparse_pool() {
        assert!(!needs_query(2048));
        assert!(!needs_query(2051));
        assert!(needs_query(2052));
        assert!(needs_query(98304));
    }

    #[test]
    #[ignore = "requires Qwen4 shard one and about 700 MiB of KV pages"]
    fn synthetic_deep_qsa() -> Result<()> {
        let a = Archive::open(std::env::var("PMOE_PACKED")?)?;
        let qsa = Qsa::load(&a, 3)?;
        let mut seq = Sequence::new(98304)?;
        let mut seed = 7u32;
        let data: Vec<_> = (0..131072)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 8) as f32 / 8388608. - 1.
            })
            .collect();
        let pos = 98299;
        for i in 0..pos {
            let row = &data[(i * 197) % 128000..];
            seq.store_at(0, i, &row[..512], &row[512..1024], &row[1024..1152])?;
            if i % 4 == 3 {
                seq.store_pool_at(0, i, &row[1152..1280])?;
            }
        }
        let xs = [&data[..2048], &data[512..2560], &data[1024..3072]];
        let [_, _, _, _, iq] = Matrix::group([&qsa.q, &qsa.k, &qsa.v, &qsa.ik, &qsa.iq], &xs);
        for (i, q) in iq.into_iter().enumerate() {
            let at = 2050 + i;
            let visible = qsa.select_at(Some(q), &mut seq, 0, at)?;
            let baseline = qsa.select_at(Some(qsa.iq.mv(xs[i])), &mut seq, 0, at)?;
            assert_eq!(visible, baseline);
            assert_eq!(visible.len(), [2051, 2048, 2049][i]);
        }
        // Restore the synthetic pool after the boundary check.
        let row = &data[(2051 * 197) % 128000..];
        seq.store_pool_at(0, 2051, &row[1152..1280])?;
        let mut select_samples = Vec::new();
        let mut samples = Vec::new();
        let mut fingerprint = 0u64;
        for i in 0..16 {
            let x = &data[i * 256..];
            let query = qsa.iq.mv(&x[..2048]);
            let start = std::time::Instant::now();
            let ids = qsa.select_at(Some(query), &mut seq, 0, pos)?;
            select_samples.push(start.elapsed().as_micros());
            assert_eq!(ids.len(), 2048);
            let start = std::time::Instant::now();
            let y = qsa.attend_one(
                Some(qsa.iq.mv(&x[..2048])),
                x[..8192].to_vec(),
                x[..512].to_vec(),
                x[512..1024].to_vec(),
                &x[1024..1152],
                &mut seq,
                0,
                pos,
            )?;
            samples.push(start.elapsed().as_micros());
            assert!(y.iter().all(|a| a.is_finite()));
            for v in y {
                fingerprint = fingerprint.rotate_left(9) ^ v.to_bits() as u64;
            }
        }
        select_samples.sort_unstable();
        samples.sort_unstable();
        println!(
            "synthetic QSA one layer depth={} median_us={} fingerprint={fingerprint:x} select_us={}",
            pos + 1,
            samples[8],
            select_samples[8]
        );
        Ok(())
    }
}

const SELECT_POOLS: usize = 512;
const POOL: usize = 4;
fn needs_query(end: usize) -> bool {
    end / POOL > SELECT_POOLS
}

pub(crate) struct QsaInputs {
    pub inject: Vec<Vec<f32>>,
    pub qs: Vec<Vec<f32>>,
    pub ks: Vec<Vec<f32>>,
    pub vs: Vec<Vec<f32>>,
    pub iks: Vec<Vec<f32>>,
    pub iqs: Option<Vec<Vec<f32>>>,
}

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
        query_input: Option<Vec<f32>>,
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
        if !needs_query(count) {
            return Ok((0..4 * pools).chain((4 * pools..count).rev()).collect());
        }
        let mut q =
            query_input.ok_or_else(|| anyhow::anyhow!("index query missing after pool limit"))?;
        for h in q.chunks_exact_mut(128) {
            norm(h, &self.iqn);
            rope(h, count - 1);
        }
        // Transpose once per query so four independent FP64 accumulators
        // can run together without changing the order within a head.
        let query: [[f32; 4]; 128] =
            std::array::from_fn(|j| std::array::from_fn(|h| q[128 * h + j]));
        let scores: Vec<f32> = (0..pools)
            .into_par_iter()
            .map(|p| {
                let k = seq.index(slot, p * 4 + 3, true);
                let mut sums = [0f64; 4];
                for (&v, qs) in k.iter().zip(&query) {
                    for h in 0..4 {
                        sums[h] += (v * qs[h]) as f64;
                    }
                }
                sums.into_iter().map(|x| (x as f32).max(0.)).sum::<f32>()
            })
            .collect();
        let mut picked = top(&scores, SELECT_POOLS);
        picked.sort_unstable();
        Ok(picked
            .into_iter()
            .flat_map(|i| 4 * i..4 * i + 4)
            .chain((4 * pools..count).rev())
            .collect())
    }
    fn attend_one(
        &self,
        iq: Option<Vec<f32>>,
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
        let visible = self.select_at(iq, seq, slot, pos)?;
        let mut y = vec![0.; 4096];
        // Neighboring query heads share the same KV head. Read and decode
        // each value once per pair while preserving online softmax order.
        y.par_chunks_exact_mut(512)
            .zip(q.par_chunks_exact_mut(1024))
            .enumerate()
            .for_each(|(pair, (outputs, rows))| {
                let (left, right) = rows.split_at_mut(512);
                let prep = |row: &mut [f32]| {
                    norm(row, &self.qn);
                    rope(row, pos);
                    hadamard(row);
                };
                let (q0, g0) = left.split_at_mut(256);
                let (q1, g1) = right.split_at_mut(256);
                prep(q0);
                prep(q1);
                let inputs = [Input::new(Kind::Q4_0, q0), Input::new(Kind::Q4_0, q1)];
                let mut peaks = [f32::NEG_INFINITY; 2];
                let mut masses = [0f32; 2];
                let mut value = [0.; 256];
                for &t in &visible {
                    let key = seq.kv(slot, t, pair / 4, false);
                    let scores = inputs[0].kv_scores(&inputs[1], key);
                    Kind::Q4_0
                        .decode(seq.kv(slot, t, pair / 4, true), &mut value)
                        .unwrap();
                    for (j, out) in outputs.chunks_exact_mut(256).enumerate() {
                        let score = scores[j] / 16.;
                        if score > peaks[j] {
                            let factor = (peaks[j] - score).exp();
                            for a in &mut *out {
                                *a *= factor;
                            }
                            masses[j] *= factor;
                            peaks[j] = score;
                        }
                        let prob = (score - peaks[j]).exp();
                        masses[j] += prob;
                        for (a, b) in out.iter_mut().zip(&value) {
                            *a += prob * b;
                        }
                    }
                }
                for ((out, gate), mass) in outputs.chunks_exact_mut(256).zip([g0, g1]).zip(masses) {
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
                }
            });
        Ok(y)
    }
    pub(crate) fn input_projections(&self, end: usize) -> Vec<pmoe_metal::Projection<'_>> {
        let mut projections = Vec::with_capacity(5);
        projections.extend([
            self.q.projection(),
            self.k.projection(),
            self.v.projection(),
            self.ik.projection(),
        ]);
        if needs_query(end) {
            projections.push(self.iq.projection());
        }
        projections
    }

    pub fn attend_precomputed(
        &self,
        inputs: QsaInputs,
        seq: &mut Sequence,
        slot: usize,
        base_pos: usize,
    ) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>, &Matrix)> {
        let QsaInputs {
            inject,
            qs,
            ks,
            vs,
            iks,
            iqs,
        } = inputs;
        let mut iq = iqs.unwrap_or_default().into_iter();
        let mut ys = Vec::with_capacity(qs.len());
        for (i, (((q, k), v), ik)) in qs.into_iter().zip(ks).zip(vs).zip(&iks).enumerate() {
            ys.push(self.attend_one(iq.next(), q, k, v, ik, seq, slot, base_pos + i)?);
        }
        Ok((ys, inject, &self.out))
    }

    pub fn inputs(
        &self,
        mixer: &crate::Mixer,
        hs: &[Vec<f32>],
        base_pos: usize,
        chained: bool,
    ) -> QsaInputs {
        // A batch crossing the 513th pool needs IQ only for its suffix.
        // Computing the full fifth projection avoids a new submission per token.
        if needs_query(base_pos + hs.len()) {
            let (_, inject, [qs, ks, vs, iks, iqs]) =
                mixer.inputs(hs, [&self.q, &self.k, &self.v, &self.ik, &self.iq], chained);
            QsaInputs {
                inject,
                qs,
                ks,
                vs,
                iks,
                iqs: Some(iqs),
            }
        } else {
            let (_, inject, [qs, ks, vs, iks]) =
                mixer.inputs(hs, [&self.q, &self.k, &self.v, &self.ik], chained);
            QsaInputs {
                inject,
                qs,
                ks,
                vs,
                iks,
                iqs: None,
            }
        }
    }
}
