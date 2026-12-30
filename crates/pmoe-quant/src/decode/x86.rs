//! Integer SIMD dot kernels. Preserve the scalar projection's eight FP32
//! accumulators and their final reduction order, including for Q5_K.
use super::*;
use std::arch::x86_64::*;

#[target_feature(enable = "avx2")]
pub(super) unsafe fn dot_q4<const N: usize>(inputs: [&Input<'_>; N], row: &[u8]) -> [f32; N] {
    let mut sums = [0.; N];
    for (i, w) in row.chunks_exact(18).enumerate() {
        // SAFETY: each block has 16 packed bytes after its fp16 scale.
        let p = unsafe { _mm_loadu_si128(w.as_ptr().add(2).cast()) };
        let v = _mm256_set_m128i(_mm_srli_epi16::<4>(p), p);
        let w4 = _mm256_sub_epi8(
            _mm256_and_si256(v, _mm256_set1_epi8(15)),
            _mm256_set1_epi8(8),
        );
        let d = fp(w, 0);
        for (a, sum) in inputs.iter().zip(&mut sums) {
            // SAFETY: dot and kv_scores checked the quantized row lengths.
            let x = unsafe { _mm256_loadu_si256(a.quant.as_ptr().add(32 * i).cast()) };
            let pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(x), _mm256_sign_epi8(w4, x));
            let z = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
            let z = _mm_add_epi32(_mm256_castsi256_si128(z), _mm256_extracti128_si256::<1>(z));
            let z = _mm_hadd_epi32(z, z);
            let z = _mm_cvtsi128_si32(_mm_hadd_epi32(z, z));
            *sum += z as f32 * d * a.scales[i];
        }
    }
    sums
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn dot_iq<const ONE_BIT: bool>(a: &Input<'_>, row: &[u8]) -> f32 {
    let mut sum = 0.;
    for (i, b) in row.chunks_exact(a.kind.block().1).enumerate() {
        let mut acc = _mm_setzero_si128();
        for g in 0..16 {
            let (lo, hi, s) = iq_pair::<ONE_BIT>(a.kind, b, g);
            let w = _mm_set_epi64x(
                i64::from_le_bytes(hi.map(|b| b as u8)),
                i64::from_le_bytes(lo.map(|b| b as u8)),
            );
            // SAFETY: 16 consecutive bytes inside this 256-value block.
            let x = unsafe { _mm_loadu_si128(a.quant.as_ptr().add(256 * i + 16 * g).cast()) };
            // Max pair magnitude 2*128*43 fits signed 16-bit lanes.
            let products = _mm_maddubs_epi16(_mm_abs_epi8(x), _mm_sign_epi8(w, x));
            acc = _mm_add_epi32(acc, _mm_madd_epi16(products, _mm_set1_epi16(s as i16)));
        }
        let pairs = _mm_hadd_epi32(acc, acc);
        let z = _mm_cvtsi128_si32(_mm_hadd_epi32(pairs, pairs));
        let d = if ONE_BIT { iq1_scale(b) } else { fp(b, 0) };
        sum += d * a.scales[i] * 0.125 * z as f32;
    }
    sum
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn dot_k<const FIVE: bool>(a: &Input<'_>, row: &[u8]) -> f32 {
    let block = if FIVE { 176 } else { 144 };
    let mut lanes = _mm256_setzero_ps();
    let mut offset = 0.;
    let shuffle = _mm256_setr_epi8(
        0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15, 0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5,
        13, 6, 14, 7, 15,
    );
    // Each adjacent pair in the shuffled vector now belongs to the same
    // accumulator. Interleave the two nibbles to apply two scales per madd.
    for (i, b) in row.chunks_exact(block).enumerate() {
        let x = &a.quant[i * 256..(i + 1) * 256];
        let mut lo = _mm256_setzero_si256();
        let mut hi = lo;
        let mut correction = 0;
        let qs = &b[block - 128..];
        for g in 0..4 {
            let (s0, m0) = k_scales(b, g * 2);
            let (s1, m1) = k_scales(b, g * 2 + 1);
            correction += m0 as i32 * a.sums[i * 8 + 2 * g] + m1 as i32 * a.sums[i * 8 + 2 * g + 1];
            // SAFETY: g < 4, qs contains 128 packed bytes and x contains
            // 256 activation bytes. Unaligned loads never cross a block.
            let (packed, u, v) = unsafe {
                (
                    _mm256_loadu_si256(qs.as_ptr().add(32 * g).cast()),
                    _mm256_loadu_si256(x.as_ptr().add(64 * g).cast()),
                    _mm256_loadu_si256(x.as_ptr().add(64 * g + 32).cast()),
                )
            };
            let mask = _mm256_set1_epi8(15);
            let mut p = _mm256_and_si256(packed, mask);
            let mut q = _mm256_and_si256(_mm256_srli_epi16::<4>(packed), mask);
            if FIVE {
                // SAFETY: Q5_K has 32 high-bit bytes at offset 16.
                let bits = unsafe { _mm256_loadu_si256(b.as_ptr().add(16).cast()) };
                let high = |j: usize| {
                    let bit = _mm256_set1_epi8((1u8 << j) as i8);
                    _mm256_and_si256(
                        _mm256_cmpeq_epi8(_mm256_and_si256(bits, bit), bit),
                        _mm256_set1_epi8(16),
                    )
                };
                p = _mm256_or_si256(p, high(g * 2));
                q = _mm256_or_si256(q, high(g * 2 + 1));
            }
            let reordered = |z| _mm256_shuffle_epi8(z, shuffle);
            let d0 = _mm256_maddubs_epi16(reordered(p), reordered(u));
            let d1 = _mm256_maddubs_epi16(reordered(q), reordered(v));
            let factors = _mm256_set1_epi32(s0 as i32 | ((s1 as i32) << 16));
            lo = _mm256_add_epi32(
                lo,
                _mm256_madd_epi16(_mm256_unpacklo_epi16(d0, d1), factors),
            );
            hi = _mm256_add_epi32(
                hi,
                _mm256_madd_epi16(_mm256_unpackhi_epi16(d0, d1), factors),
            );
        }
        let lhs = _mm256_permute2x128_si256::<0x20>(lo, hi);
        let rhs = _mm256_permute2x128_si256::<0x31>(lo, hi);
        let partial = _mm256_cvtepi32_ps(_mm256_add_epi32(lhs, rhs));
        let factor = _mm256_set1_ps(fp(b, 0) * a.scales[i]);
        lanes = _mm256_add_ps(lanes, _mm256_mul_ps(partial, factor));
        offset -= (fp(b, 2) * a.scales[i]) * correction as f32;
    }
    let mut out = [0f32; 8];
    // SAFETY: exactly one vector's worth of elements.
    unsafe {
        _mm256_storeu_ps(out.as_mut_ptr(), lanes);
    }
    out.into_iter().fold(offset, |a, b| a + b)
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn dot_q8(a: &Input<'_>, row: &[u8]) -> f32 {
    let mut sum = 0.;
    for (i, (w, x)) in row
        .chunks_exact(34)
        .zip(a.quant.chunks_exact(32))
        .enumerate()
    {
        // SAFETY: w has a two-byte header and 32 signed values. x has
        // exactly 32 elements. The largest activation magnitude is 127.
        let (w8, x8) = unsafe {
            (
                _mm256_loadu_si256(w.as_ptr().add(2).cast()),
                _mm256_loadu_si256(x.as_ptr().cast()),
            )
        };
        let pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(w8), _mm256_sign_epi8(x8, w8));
        let quads = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
        let both = _mm_add_epi32(
            _mm256_castsi256_si128(quads),
            _mm256_extracti128_si256::<1>(quads),
        );
        let half = _mm_hadd_epi32(both, both);
        let total = _mm_cvtsi128_si32(_mm_hadd_epi32(half, half));
        sum += fp(w, 0) * a.scales[i] * total as f32;
    }
    sum
}
