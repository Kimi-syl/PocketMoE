use crate::math::*;
use anyhow::{Result, ensure};
use pmoe_format::Archive;
use pmoe_memory::Sequence;
use rayon::prelude::*;

#[derive(Default, Clone)]
pub struct DeltaReplay {
    qkv: Vec<f32>,
    ba: Vec<f32>,
}
impl DeltaReplay {
    pub(crate) fn set(&mut self, qkv: Vec<f32>, ba: Vec<f32>) {
        self.qkv = qkv;
        self.ba = ba;
    }
}
pub struct Delta {
    qkvz: Matrix,
    ba: Matrix,
    output: Matrix,
    a: Vec<f32>,
    dt: Vec<f32>,
    conv: Vec<f32>,
    gamma: Vec<f32>,
    params_gpu: pmoe_metal::FloatBuffer,
}
impl Delta {
    pub fn load(m: &Archive, i: usize) -> Result<Self> {
        let path = |s: &str| format!("blk.{i}.{s}");
        let a = vector(m, &path("ssm_a"), 32)?;
        let dt = vector(m, &path("ssm_dt.bias"), 32)?;
        let conv = vector(m, &path("ssm_conv1d.weight"), 4 * 8192)?;
        let gamma = vector(m, &path("ssm_norm.weight"), 128)?;
        let mut packed = Vec::with_capacity(32960);
        packed.extend_from_slice(&a);
        packed.extend_from_slice(&dt);
        packed.extend_from_slice(&gamma);
        packed.extend_from_slice(&conv);
        let params_gpu = pmoe_metal::FloatBuffer::from_slice(&packed)?;
        Ok(Self {
            qkvz: Matrix::load(m, &path("attn_qkv_gate.weight"), 2048, 12288)?,
            ba: Matrix::load(m, &path("ssm_beta_alpha.weight"), 2048, 64)?,
            output: Matrix::load(m, &path("ssm_out.weight"), 4096, 2048)?,
            a,
            dt,
            conv,
            gamma,
            params_gpu,
        })
    }
    fn step_state(
        &self,
        mut z: Vec<f32>,
        ba: &[f32],
        seq: &mut Sequence,
        slot: usize,
        record: Option<&mut DeltaReplay>,
    ) -> Vec<f32> {
        let (state, hist) = seq.delta(slot);
        let (qkv, z) = z.split_at_mut(8192);
        if let Some(rec) = record {
            rec.qkv.clear();
            rec.qkv.extend_from_slice(qkv);
            rec.ba.clear();
            rec.ba.extend_from_slice(ba);
        }
        conv(qkv, hist, &self.conv, 1);
        let (qk, v) = qkv.split_at_mut(4096);
        for h in qk.chunks_exact_mut(128) {
            let s = ((h.iter().map(|a| (a * a) as f64).sum::<f64>() as f32 + 1e-6) / 128.)
                .sqrt()
                .recip();
            h.iter_mut()
                .for_each(|x| *x = (*x * s) * 128f32.sqrt().recip());
        }
        let (q, k) = qk.split_at(2048);
        let mut result = vec![0.; 4096];
        let inv_sqrt_128 = 128f32.sqrt().recip();
        state
            .par_chunks_exact_mut(128 * 128)
            .zip(result.par_chunks_exact_mut(128))
            .enumerate()
            .for_each(|(h, (s, out))| {
                let at = (h % 16) * 128;
                let (q, k) = (&q[at..at + 128], &k[at..at + 128]);
                let (qc, _) = q.as_chunks::<4>();
                let (kc, _) = k.as_chunks::<4>();
                let beta = sigmoid(ba[h]);
                let alpha = ba[h + 32] + self.dt[h];
                let softplus = if alpha > 20. {
                    alpha
                } else {
                    alpha.exp().ln_1p()
                };
                let decay = (self.a[h] * softplus).exp();
                for (j, row) in s.chunks_exact_mut(128).enumerate() {
                    let (rc, _) = row.as_chunks_mut::<4>();
                    let mut dk = [0f32; 4];
                    for (r4, k4) in rc.iter_mut().zip(kc) {
                        for c in 0..4 {
                            let val = r4[c] * decay;
                            r4[c] = val;
                            dk[c] += val * k4[c];
                        }
                    }
                    let d = beta * (v[128 * h + j] - ((dk[0] + dk[1]) + (dk[2] + dk[3])));
                    let mut dq = [0f32; 4];
                    for ((r4, k4), q4) in rc.iter_mut().zip(kc).zip(qc) {
                        for c in 0..4 {
                            let val = r4[c] + d * k4[c];
                            r4[c] = val;
                            dq[c] += val * q4[c];
                        }
                    }
                    out[j] = ((dq[0] + dq[1]) + (dq[2] + dq[3])) * inv_sqrt_128;
                }
                norm(out, &self.gamma);
                for j in 0..128 {
                    out[j] *= sigmoid(z[128 * h + j]);
                }
            });
        result
    }
    pub(crate) fn metal_layer<'a>(
        &'a self,
        attn_mix: &'a crate::Mixer,
        ffn_mix: &'a crate::Mixer,
    ) -> Option<pmoe_metal::DeltaLayer<'a>> {
        if !self.params_gpu.is_shared() {
            return None;
        }
        Some(pmoe_metal::DeltaLayer {
            attn_mix: attn_mix.metal()?,
            qkvz: self.qkvz.projection(),
            ba: self.ba.projection(),
            params: &self.params_gpu,
            ssm_out: &self.output.data,
            ssm_out_kind: self.output.shape.kind,
            ffn_mix: ffn_mix.metal()?,
        })
    }
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn forward_layer_gpu(
        &self,
        attn_mix: &crate::Mixer,
        ffn_mix: &crate::Mixer,
        hs: &mut [Vec<f32>],
        seq: &mut Sequence,
        slot: usize,
        cur: &crate::Moe,
        next: Option<&crate::Moe>,
        replays: Option<&mut Vec<DeltaReplay>>,
    ) -> Option<(
        Vec<Vec<f32>>,
        Vec<Vec<f32>>,
        Option<(Vec<Vec<f32>>, Option<Vec<Vec<f32>>>)>,
    )> {
        if hs.len() > 8 || !seq.state_buffer().is_shared() {
            return None;
        }
        let layer = self.metal_layer(attn_mix, ffn_mix)?;
        let routers: Vec<_> = std::iter::once(cur)
            .chain(next)
            .map(crate::Moe::router_projection)
            .collect();
        let (state_offset, hist_offset) = Sequence::delta_offsets(slot);
        let refs: Vec<&[f32]> = hs.iter().map(Vec::as_slice).collect();
        let save_replay = replays.is_some();
        let result = layer
            .run(
                &refs,
                seq.state_buffer(),
                state_offset,
                hist_offset,
                &routers,
                save_replay,
            )
            .ok()?;
        for (dst, src) in hs.iter_mut().zip(result.hs) {
            *dst = src;
        }
        if let Some(rep) = replays {
            let save = hs.len().saturating_sub(1);
            if rep.len() < save {
                rep.resize_with(save, DeltaReplay::default);
            }
            for (dst, (qkv, ba)) in rep
                .iter_mut()
                .zip(result.replay_qkv.into_iter().zip(result.replay_ba))
            {
                dst.qkv = qkv;
                dst.ba = ba;
            }
        }
        let mut scores = result.projected.into_iter();
        Some((
            result.ffn_mixed,
            result.ffn_inject,
            Some((scores.next().unwrap(), scores.next())),
        ))
    }
    pub fn attend(
        &self,
        mixer: &crate::Mixer,
        hs: &[Vec<f32>],
        seq: &mut Sequence,
        slot: usize,
        mut replays: Option<&mut Vec<DeltaReplay>>,
        chained: bool,
    ) -> (Vec<Vec<f32>>, Vec<Vec<f32>>, &Matrix) {
        let (_, inject, [zs, bas]) = mixer.inputs(hs, [&self.qkvz, &self.ba], chained);
        let save = hs.len().saturating_sub(1);
        if let Some(ref mut r) = replays
            && r.len() < save
        {
            r.resize_with(save, DeltaReplay::default);
        }
        let mut results = Vec::with_capacity(hs.len());
        for (i, (z, ba)) in zs.into_iter().zip(&bas).enumerate() {
            let rec = replays
                .as_deref_mut()
                .and_then(|r| (i < save).then(|| &mut r[i]));
            results.push(self.step_state(z, ba, seq, slot, rec));
        }
        (results, inject, &self.output)
    }
    /// Replay only the state transition from saved projections (bit-exact rollback).
    pub fn replay(&self, seq: &mut Sequence, slot: usize, rec: &DeltaReplay) {
        let (state, hist) = seq.delta(slot);
        let mut qkv = rec.qkv.clone();
        conv(&mut qkv, hist, &self.conv, 1);
        let (qk, v) = qkv.split_at_mut(4096);
        for h in qk[2048..].chunks_exact_mut(128) {
            let s = ((h.iter().map(|a| (a * a) as f64).sum::<f64>() as f32 + 1e-6) / 128.)
                .sqrt()
                .recip();
            h.iter_mut()
                .for_each(|x| *x = (*x * s) * 128f32.sqrt().recip());
        }
        let k = &qk[2048..4096];
        let ba = &rec.ba;
        state
            .par_chunks_exact_mut(128 * 128)
            .enumerate()
            .for_each(|(h, s)| {
                let at = (h % 16) * 128;
                let k = &k[at..at + 128];
                let beta = sigmoid(ba[h]);
                let alpha = ba[h + 32] + self.dt[h];
                let softplus = if alpha > 20. {
                    alpha
                } else {
                    alpha.exp().ln_1p()
                };
                let decay = (self.a[h] * softplus).exp();
                for (j, row) in s.chunks_exact_mut(128).enumerate() {
                    let (rc, _) = row.as_chunks_mut::<4>();
                    let (kc, _) = k.as_chunks::<4>();
                    let mut dk = [0f32; 4];
                    for (r4, k4) in rc.iter_mut().zip(kc) {
                        for c in 0..4 {
                            let val = r4[c] * decay;
                            r4[c] = val;
                            dk[c] += val * k4[c];
                        }
                    }
                    let d = beta * (v[128 * h + j] - ((dk[0] + dk[1]) + (dk[2] + dk[3])));
                    for (r4, k4) in rc.iter_mut().zip(kc) {
                        for c in 0..4 {
                            r4[c] += d * k4[c];
                        }
                    }
                }
            });
    }
}
pub struct Ple {
    pub(crate) table: pmoe_format::ple::Table,
    multipliers: [u64; 3],
    sizes: [u64; 16],
    offsets: [u64; 16],
    eos: u32,
    key: Matrix,
    value: Matrix,
    norm_k: Vec<f32>,
    norm_q: Vec<f32>,
    norm_c: Vec<f32>,
    conv: Vec<f32>,
}
impl Ple {
    pub fn load(a: &Archive, table: pmoe_format::ple::Table) -> Result<Self> {
        fn array<const N: usize>(a: &Archive, key: &str) -> Result<[u64; N]> {
            let v = a.ints(&format!("qwen4exp.ple.{key}"))?;
            ensure!(v.len() == N, "incorrect PLE {key}");
            Ok(std::array::from_fn(|i| v[i] as u64))
        }
        let sizes = array::<16>(a, "head_vocab_sizes")?;
        let offsets = array::<16>(a, "head_offsets")?;
        for (s, o) in sizes.iter().zip(offsets) {
            ensure!(
                *s > 0
                    && o.checked_add(*s)
                        .is_some_and(|end| end <= table.rows() as u64),
                "invalid PLE table"
            );
        }
        Ok(Self {
            table,
            multipliers: array(a, "layer_multipliers")?,
            sizes,
            offsets,
            eos: a.int("qwen4exp.ple.eos_token_id")?.try_into()?,
            key: Matrix::load(a, "blk.1.ple_key.weight", 2048, 8192)?,
            value: Matrix::load(a, "blk.1.ple_value.weight", 2048, 2048)?,
            norm_k: vector(a, "blk.1.ple_norm_key.weight", 8192)?,
            norm_q: vector(a, "blk.1.ple_norm_query.weight", 8192)?,
            norm_c: vector(a, "blk.1.ple_norm_conv.weight", 8192)?,
            conv: vector(a, "blk.1.ple_conv1d.weight", 32768)?,
        })
    }
    pub fn history_pair(&self, history: &[u32]) -> (u32, u32) {
        let mut ids = history.iter().rev();
        let prev = ids.next().copied().unwrap_or(self.eos);
        let older = if prev == self.eos {
            self.eos
        } else {
            ids.next().copied().unwrap_or(self.eos)
        };
        (prev, older)
    }
    pub fn rows_batch_from_pair(
        &self,
        hist_prev: u32,
        hist_older: u32,
        batch: &[u32],
    ) -> Result<Vec<Vec<f32>>> {
        batch
            .par_iter()
            .enumerate()
            .map(|(idx, &id)| {
                let prev = if idx >= 1 { batch[idx - 1] } else { hist_prev };
                let older = if prev == self.eos {
                    self.eos
                } else if idx >= 2 {
                    batch[idx - 2]
                } else if idx == 1 {
                    hist_prev
                } else {
                    hist_older
                };
                self.rows_with_history(prev, older, id)
            })
            .collect()
    }
    fn rows_with_history(&self, prev: u32, older: u32, id: u32) -> Result<Vec<f32>> {
        let [a, b, c] = self.multipliers;
        let h2 = a.wrapping_mul(id.into()) ^ b.wrapping_mul(prev.into());
        let h3 = h2 ^ c.wrapping_mul(older.into());
        let mut emb = vec![0.; 2048];
        emb.par_chunks_exact_mut(128)
            .enumerate()
            .try_for_each(|(i, dst)| {
                let code = if i < 8 { h2 } else { h3 };
                let row = self.offsets[i] + code % self.sizes[i];
                self.table.decode(row as usize, dst)
            })?;
        Ok(emb)
    }
    fn apply_kv(
        &self,
        h: &mut [f32],
        seq: &mut Sequence,
        mut k: Vec<f32>,
        value: Vec<f32>,
        record: Option<&mut Vec<f32>>,
    ) {
        let mut q = h.to_vec();
        let mut gated = Vec::with_capacity(8192);
        let mut y = Vec::with_capacity(8192);
        for j in 0..4 {
            let r = j * 2048..(j + 1) * 2048;
            norm(&mut k[r.clone()], &self.norm_k[r.clone()]);
            norm(&mut q[r.clone()], &self.norm_q[r.clone()]);
            let s = dot(&k[r.clone()], &q[r.clone()]) * 2048f32.sqrt().recip();
            let g = sigmoid(if s == 0. {
                0.
            } else {
                s.signum() * s.abs().max(1e-6).sqrt()
            });
            gated.extend(value.iter().map(|v| v * g));
            y.extend_from_slice(&gated[r.clone()]);
            norm(&mut y[r.clone()], &self.norm_c[r]);
        }
        if let Some(rec) = record {
            rec.clear();
            rec.extend_from_slice(&y);
        }
        conv(&mut y, seq.ple(), &self.conv, 3);
        for i in 0..8192 {
            h[i] += gated[i] + y[i];
        }
    }
    pub fn forward_batch(
        &self,
        hs: &mut [Vec<f32>],
        seq: &mut Sequence,
        embs: &[Vec<f32>],
        mut records: Option<&mut Vec<Vec<f32>>>,
    ) {
        let refs: Vec<&[f32]> = embs.iter().map(Vec::as_slice).collect();
        let [ks, vs] = Matrix::group([&self.key, &self.value], &refs);
        let save = hs.len().saturating_sub(1);
        for (t, ((h, k), v)) in hs.iter_mut().zip(ks).zip(vs).enumerate() {
            let rec = records
                .as_deref_mut()
                .and_then(|rs| (t < save).then(|| &mut rs[t]));
            self.apply_kv(h, seq, k, v, rec);
        }
    }
    pub fn replay(&self, seq: &mut Sequence, y_in: &[f32]) {
        let mut tmp = y_in.to_vec();
        conv(&mut tmp, seq.ple(), &self.conv, 3);
    }
}
