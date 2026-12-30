use crate::Kind::{self, *};
use anyhow::{Result, ensure};
use half::{bf16, f16};
#[cfg(target_arch = "aarch64")]
mod arm;
#[cfg(target_arch = "x86_64")]
mod x86;

#[inline(always)]
fn u16at(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}
#[inline(always)]
fn fp(b: &[u8], i: usize) -> f32 {
    f16::from_bits(u16at(b, i)).to_f32()
}

// The .bin files are the format's ordered vector indices. Each word encodes
// eight two-bit coordinates. See CODEBOOK-LICENSE for the data provenance.
const fn expand<const N: usize>(words: &[u8], values: [i8; 4]) -> [[i8; 8]; N] {
    assert!(words.len() == N * 2);
    let mut table = [[0; 8]; N];
    let mut i = 0;
    while i < N {
        let mut j = 0;
        while j < 8 {
            let w = words[2 * i + j / 4];
            table[i][j] = values[((w >> (2 * (j % 4))) & 3) as usize];
            j += 1;
        }
        i += 1;
    }
    table
}
const IQ2: [i8; 4] = [8, 25, 43, 0];
static XXS: [[i8; 8]; 256] = expand(include_bytes!("iq2xxs.bin"), IQ2);
static XS: [[i8; 8]; 512] = expand(include_bytes!("iq2xs.bin"), IQ2);
static S: [[i8; 8]; 1024] = expand(include_bytes!("iq2s.bin"), IQ2);
static ONE: [[i8; 8]; 2048] = expand(include_bytes!("iq1s.bin"), [-1, 0, 1, 0]);
// The high nibble selects both the grid page and the +/-1 shift.
// Fold that adjustment into the table once, outside the hot dot loop.
static SHIFTED: [[i8; 8]; 4096] = {
    let mut table = [[0; 8]; 4096];
    let mut i = 0;
    while i < 4096 {
        let mut j = 0;
        while j < 8 {
            table[i][j] = 8 * ONE[i & 2047][j] + if i < 2048 { 1 } else { -1 };
            j += 1;
        }
        i += 1;
    }
    table
};
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[inline(always)]
fn iq_pair<const ONE_BIT: bool>(kind: Kind, b: &[u8], g: usize) -> ([i8; 8], [i8; 8], i32) {
    if ONE_BIT {
        let h = b[32 + g] as usize;
        let scale = (u16at(b, 48 + 2 * (g / 4)) >> (3 * (g % 4))) & 7;
        (
            SHIFTED[(h & 15) * 256 + b[2 * g] as usize],
            SHIFTED[(h >> 4) * 256 + b[2 * g + 1] as usize],
            1 + 2 * scale as i32,
        )
    } else {
        let (a, s) = iq_group(kind, b, 2 * g);
        let (c, _) = iq_group(kind, b, 2 * g + 1);
        (a, c, s)
    }
}
pub fn grids() -> Vec<i8> {
    [&XXS[..], &XS[..], &S[..], &ONE[..]]
        .into_iter()
        .flatten()
        .flatten()
        .copied()
        .collect()
}
const NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

#[inline(always)]
fn signed(mut x: [i8; 8], mask: u8) -> [i8; 8] {
    for (i, v) in x.iter_mut().enumerate() {
        if mask & (1 << i) != 0 {
            *v = -*v;
        }
    }
    x
}
#[inline(always)]
fn signs(mask: u8) -> u8 {
    mask | ((mask.count_ones() as u8 & 1) << 7)
}

#[inline(always)]
fn iq1_scale(b: &[u8]) -> f32 {
    let mut bits = 0;
    for i in 0..4 {
        bits |= (u16at(b, 48 + 2 * i) >> 12) << (4 * i);
    }
    f16::from_bits(bits).to_f32()
}
#[inline(always)]
fn iq_group(k: Kind, b: &[u8], i: usize) -> ([i8; 8], i32) {
    match k {
        IQ1S => {
            // Four 8-value grids share one 16-bit header, an odd multiplier
            // and a signed 1/8 shift. Reuse the expanded IQ1_M codebook.
            let h = u16at(b, 34 + 2 * (i / 4)) as usize;
            let page = ((h >> (3 * (i & 3))) & 7) | ((h >> 12) & 8);
            (
                SHIFTED[page * 256 + b[2 + i] as usize],
                1 + 2 * ((h >> 12) & 7) as i32,
            )
        }
        IQ1M => {
            let high = (b[32 + i / 2] >> (4 * (i % 2))) as usize;
            let mut v = ONE[(high & 7) * 256 + b[i] as usize];
            let delta = if high & 8 == 0 { 1 } else { -1 };
            for a in &mut v {
                *a = 8 * *a + delta;
            }
            let scale = (u16at(b, 48 + 2 * (i / 8)) >> (3 * ((i / 2) % 4))) & 7;
            (v, 1 + 2 * scale as i32)
        }
        IQ2XXS => {
            let p = 2 + 8 * (i / 4);
            let bits = u32::from_le_bytes(b[p + 4..p + 8].try_into().unwrap());
            let mask = signs(((bits >> (7 * (i % 4))) & 127) as u8);
            (
                signed(XXS[b[p + i % 4] as usize], mask),
                1 + 2 * (bits >> 28) as i32,
            )
        }
        IQ2XS | IQ2S => {
            let (v, scale) = if k == IQ2XS {
                let w = u16at(b, 2 + 2 * i);
                (
                    signed(XS[(w & 511) as usize], signs((w >> 9) as u8)),
                    b[66 + i / 4],
                )
            } else {
                let hi = (b[66 + i / 4] >> (2 * (i % 4))) & 3;
                (
                    signed(S[hi as usize * 256 + b[2 + i] as usize], b[34 + i]),
                    b[74 + i / 4],
                )
            };
            (v, 1 + 2 * ((scale >> (4 * ((i / 2) % 2))) & 15) as i32)
        }
        _ => unreachable!(),
    }
}
#[inline(always)]
fn k_scales(b: &[u8], g: usize) -> (u8, u8) {
    let q = &b[4..16];
    if g < 4 {
        (q[g] & 63, q[g + 4] & 63)
    } else {
        (
            (q[g + 4] & 15) | ((q[g - 4] >> 6) << 4),
            (q[g + 4] >> 4) | ((q[g] >> 6) << 4),
        )
    }
}
#[inline(always)]
fn k_values(k: Kind, b: &[u8], g: usize) -> [u8; 32] {
    let mut v = [0; 32];
    let p = if k == Q5K { 48 } else { 16 } + 32 * (g / 2);
    for j in 0..32 {
        let low = (b[p + j] >> (4 * (g % 2))) & 15;
        v[j] = if k == Q5K {
            low | (((b[16 + j] >> g) & 1) << 4)
        } else {
            low
        };
    }
    v
}
impl Kind {
    pub fn decode(self, data: &[u8], dst: &mut [f32]) -> Result<()> {
        ensure!(
            self.bytes(dst.len())? == data.len(),
            "invalid row length for {self:?}"
        );
        let (q, n) = self.block();
        for (b, out) in data.chunks_exact(n).zip(dst.chunks_exact_mut(q)) {
            match self {
                F32 => out[0] = f32::from_le_bytes(b.try_into().unwrap()),
                F16 => out[0] = fp(b, 0),
                BF16 => out[0] = bf16::from_bits(u16at(b, 0)).to_f32(),
                Q8_0 => {
                    let d = fp(b, 0);
                    for i in 0..32 {
                        out[i] = d * b[i + 2] as i8 as f32;
                    }
                }
                Q4_0 => {
                    let d = fp(b, 0);
                    let (low, high) = out.split_at_mut(16);
                    for (i, &v) in b[2..18].iter().enumerate() {
                        low[i] = d * ((v & 15) as f32 - 8.);
                        high[i] = d * ((v >> 4) as f32 - 8.);
                    }
                }
                IQ4NL => {
                    let d = fp(b, 0);
                    for i in 0..32 {
                        let v = (b[2 + i % 16] >> (4 * (i / 16))) & 15;
                        out[i] = d * NL[v as usize] as f32;
                    }
                }
                Q4K | Q5K => {
                    for g in 0..8 {
                        let (s, m) = k_scales(b, g);
                        let d = fp(b, 0) * s as f32;
                        let min = fp(b, 2) * m as f32;
                        for (a, v) in out[g * 32..].iter_mut().zip(k_values(self, b, g)) {
                            *a = d * v as f32 - min;
                        }
                    }
                }
                IQ1M | IQ1S | IQ2XXS | IQ2XS | IQ2S => {
                    let d = if self == IQ1M { iq1_scale(b) } else { fp(b, 0) };
                    for i in 0..32 {
                        let (v, s) = iq_group(self, b, i);
                        let scale = d * s as f32 * 0.125;
                        for j in 0..8 {
                            out[i * 8 + j] = scale * v[j] as f32;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

/// Quantize the input once per projection, then stream the packed rows.
/// This matches the activation formats used by the CPU comparison backend.
pub struct Input<'a> {
    kind: Kind,
    x: &'a [f32],
    quant: Vec<i8>,
    scales: Vec<f32>,
    sums: Vec<i32>,
    rounded: Vec<f32>,
}
impl<'a> Input<'a> {
    pub fn quantized(&self) -> (&[i8], &[f32]) {
        (&self.quant, &self.scales)
    }
    pub fn new(kind: Kind, x: &'a [f32]) -> Self {
        let mut input = Self {
            kind,
            x,
            quant: vec![],
            scales: vec![],
            sums: vec![],
            rounded: vec![],
        };
        match kind {
            F32 => return input,
            BF16 | F16 => {
                input.rounded = x
                    .iter()
                    .map(|&z| {
                        if kind == BF16 {
                            bf16::from_f32(z).to_f32()
                        } else {
                            f16::from_f32(z).to_f32()
                        }
                    })
                    .collect();
                return input;
            }
            _ => {}
        }
        let n = kind.block().0;
        input.quant.reserve(x.len());
        for a in x.chunks_exact(n) {
            let peak = a.iter().copied().fold(0f32, |previous, t| {
                if t.abs() > previous.abs() {
                    t
                } else {
                    previous
                }
            });
            let inv = if peak == 0. {
                0.
            } else if n == 32 {
                (peak.abs() / 127.).recip()
            } else {
                -127. / peak
            };
            let d = if n == 32 {
                f16::from_f32(peak.abs() / 127.).to_f32()
            } else if inv == 0. {
                0.
            } else {
                inv.recip()
            };
            input.scales.push(d);
            input.quant.extend(a.iter().map(|v| {
                if n == 32 {
                    (v * inv).round() as i8
                } else {
                    (v * inv).round_ties_even() as i8
                }
            }));
        }
        if matches!(kind, Q4K | Q5K) {
            input.sums = input
                .quant
                .chunks_exact(32)
                .map(|z| z.iter().map(|&q| q as i32).sum())
                .collect();
        }
        input
    }
    /// Pair of neighboring queries sharing one 256-wide, Q4_0 cached key.
    pub fn kv_scores(&self, other: &Self, row: &[u8]) -> [f32; 2] {
        assert!(
            self.kind == Q4_0
                && other.kind == Q4_0
                && self.quant.len() == 256
                && other.quant.len() == 256
                && row.len() == 144
        );
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: eight complete blocks of Q4_0 and 256 inputs per head.
            return unsafe { x86::dot_q4([self, other], row) };
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            // SAFETY: the target checks above cover both SIMD and all slices.
            return unsafe { arm::dot_q4_pair([self, other], row) };
        }
        [self.dot(row), other.dot(row)]
    }
    pub fn dot(&self, row: &[u8]) -> f32 {
        let (q, n) = self.kind.block();
        assert!(self.x.len().is_multiple_of(q) && row.len() == self.x.len() / q * n);
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: runtime AVX2 check above and exact block counts.
            unsafe {
                match self.kind {
                    Q4K => return x86::dot_k::<false>(self, row),
                    Q5K => return x86::dot_k::<true>(self, row),
                    Q8_0 => return x86::dot_q8(self, row),
                    Q4_0 => return x86::dot_q4([self], row)[0],
                    IQ1M => return x86::dot_iq::<true>(self, row),
                    IQ1S | IQ2XXS | IQ2XS | IQ2S => return x86::dot_iq::<false>(self, row),
                    _ => {}
                }
            }
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: runtime NEON check above and exact block counts.
            unsafe {
                match self.kind {
                    Q4K => return arm::dot_k::<false>(self, row),
                    Q5K => return arm::dot_k::<true>(self, row),
                    Q8_0 => return arm::dot_q8(self, row),
                    Q4_0 => return arm::dot_q4(self, row),
                    IQ1M => return arm::dot_iq::<true>(self, row),
                    IQ1S | IQ2XXS | IQ2XS | IQ2S => return arm::dot_iq::<false>(self, row),
                    _ => {}
                }
            }
        }
        self.portable(row)
    }
    pub fn portable(&self, row: &[u8]) -> f32 {
        let k = self.kind;
        let (q, n) = k.block();
        assert_eq!(row.len() * q, self.x.len() * n);
        match k {
            F32 => {
                let mut acc = [0f32; 4];
                let (w_chunks, w_rem) = row.as_chunks::<16>();
                let (x_chunks, x_rem) = self.x.as_chunks::<4>();
                for (wc, xc) in w_chunks.iter().zip(x_chunks) {
                    for c in 0..4 {
                        let w = f32::from_le_bytes([
                            wc[4 * c],
                            wc[4 * c + 1],
                            wc[4 * c + 2],
                            wc[4 * c + 3],
                        ]);
                        acc[c] += w * xc[c];
                    }
                }
                let mut sum = (acc[0] + acc[1]) + (acc[2] + acc[3]);
                for (w, &x) in w_rem.chunks_exact(4).zip(x_rem) {
                    sum += f32::from_le_bytes(w.try_into().unwrap()) * x;
                }
                return sum;
            }
            F16 | BF16 => {
                let mut acc = [0f32; 4];
                let (w_chunks, w_rem) = row.as_chunks::<8>();
                let (x_chunks, x_rem) = self.rounded.as_chunks::<4>();
                if k == BF16 {
                    for (wc, xc) in w_chunks.iter().zip(x_chunks) {
                        for c in 0..4 {
                            let bits = u16::from_le_bytes([wc[2 * c], wc[2 * c + 1]]);
                            let w = f32::from_bits((bits as u32) << 16);
                            acc[c] += w * xc[c];
                        }
                    }
                    let mut sum = (acc[0] + acc[1]) + (acc[2] + acc[3]);
                    for (w, &x) in w_rem.chunks_exact(2).zip(x_rem) {
                        sum += f32::from_bits((u16at(w, 0) as u32) << 16) * x;
                    }
                    return sum;
                }
                for (wc, xc) in w_chunks.iter().zip(x_chunks) {
                    for c in 0..4 {
                        acc[c] += fp(wc, 2 * c) * xc[c];
                    }
                }
                let mut sum = (acc[0] + acc[1]) + (acc[2] + acc[3]);
                for (w, &x) in w_rem.chunks_exact(2).zip(x_rem) {
                    sum += fp(w, 0) * x;
                }
                return sum;
            }
            _ => {}
        }
        let mut sum = 0.;
        let mut lanes = [0f32; 8];
        for (i, b) in row.chunks_exact(n).enumerate() {
            let x = &self.quant[i * q..(i + 1) * q];
            let scale = self.scales[i];
            match k {
                Q4K | Q5K => {
                    let mut main = [0i32; 8];
                    let mut offset = 0;
                    for g in 0..8 {
                        let (s, m) = k_scales(b, g);
                        let v = k_values(k, b, g);
                        for j in 0..32 {
                            main[j % 8] += s as i32 * v[j] as i32 * x[32 * g + j] as i32;
                        }
                        offset += m as i32 * self.sums[8 * i + g];
                    }
                    for j in 0..8 {
                        lanes[j] += (fp(b, 0) * scale) * main[j] as f32;
                    }
                    sum -= (fp(b, 2) * scale) * offset as f32;
                }
                IQ1M | IQ1S | IQ2XXS | IQ2XS | IQ2S => {
                    let d = if k == IQ1M { iq1_scale(b) } else { fp(b, 0) };
                    let mut total = 0;
                    for g in 0..32 {
                        let (v, s) = iq_group(k, b, g);
                        let mut z = 0;
                        for j in 0..8 {
                            z += v[j] as i32 * x[8 * g + j] as i32;
                        }
                        total += s * z;
                    }
                    sum += d * scale * 0.125 * total as f32;
                }
                Q8_0 => {
                    let mut z = 0;
                    for j in 0..32 {
                        z += b[2 + j] as i8 as i32 * x[j] as i32;
                    }
                    sum += fp(b, 0) * scale * z as f32;
                }
                Q4_0 => {
                    let mut z = 0i32;
                    for j in 0..16 {
                        z += ((b[j + 2] & 15) as i32 - 8) * x[j] as i32
                            + ((b[j + 2] >> 4) as i32 - 8) * x[j + 16] as i32;
                    }
                    sum += z as f32 * fp(b, 0) * scale;
                }
                IQ4NL => {
                    let mut w = [0.; 32];
                    k.decode(b, &mut w).unwrap();
                    for j in 0..32 {
                        sum += w[j] * scale * x[j] as f32;
                    }
                }
                _ => unreachable!(),
            }
        }
        lanes.into_iter().fold(sum, |a, b| a + b)
    }
}
