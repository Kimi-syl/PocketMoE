use super::*;
use std::arch::aarch64::*;

#[target_feature(enable = "neon,dotprod")]
pub(super) unsafe fn dot_q4_pair(inputs: [&Input<'_>; 2], row: &[u8]) -> [f32; 2] {
    let mut sums = [0.; 2];
    for (i, w) in row.chunks_exact(18).enumerate() {
        // SAFETY: a 16-byte load immediately following the fp16 scale.
        let p = unsafe { vld1q_u8(w.as_ptr().add(2)) };
        let low = vsubq_s8(
            vreinterpretq_s8_u8(vandq_u8(p, vdupq_n_u8(15))),
            vdupq_n_s8(8),
        );
        let high = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(p)), vdupq_n_s8(8));
        let d = fp(w, 0);
        for (a, sum) in inputs.iter().zip(&mut sums) {
            // SAFETY: kv_scores requires both queries to contain eight blocks.
            let (l, h) = unsafe {
                let x = a.quant.as_ptr().add(32 * i);
                (vld1q_s8(x), vld1q_s8(x.add(16)))
            };
            let z = vdotq_s32(vdotq_s32(vdupq_n_s32(0), low, l), high, h);
            *sum += vaddvq_s32(z) as f32 * d * a.scales[i];
        }
    }
    sums
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn dot_q4(a: &Input<'_>, row: &[u8]) -> f32 {
    let mut sum = 0.;
    for (i, (w, x)) in row
        .chunks_exact(18)
        .zip(a.quant.chunks_exact(32))
        .enumerate()
    {
        // SAFETY: skip the two scale bytes and load one 16-byte packed
        // block plus the two matching 16-byte halves of its activation.
        let (p, l, h) = unsafe {
            (
                vld1q_u8(w.as_ptr().add(2)),
                vld1q_s8(x.as_ptr()),
                vld1q_s8(x.as_ptr().add(16)),
            )
        };
        let low = vsubq_s8(
            vreinterpretq_s8_u8(vandq_u8(p, vdupq_n_u8(15))),
            vdupq_n_s8(8),
        );
        let high = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(p)), vdupq_n_s8(8));
        let z = vaddq_s16(
            vmull_s8(vget_low_s8(low), vget_low_s8(l)),
            vmull_high_s8(low, l),
        );
        let z = vmlal_s8(z, vget_low_s8(high), vget_low_s8(h));
        let z = vmlal_high_s8(z, high, h);
        sum += vaddlvq_s16(z) as f32 * fp(w, 0) * a.scales[i];
    }
    sum
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn dot_iq<const ONE_BIT: bool>(a: &Input<'_>, row: &[u8]) -> f32 {
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        // SAFETY: CPU supports the additional instructions.
        unsafe { iq_sdot::<ONE_BIT>(a, row) }
    } else {
        // SAFETY: the caller checked the NEON feature and block sizes.
        unsafe { iq_inner::<ONE_BIT, false>(a, row) }
    }
}

#[target_feature(enable = "neon,dotprod")]
unsafe fn iq_sdot<const ONE_BIT: bool>(a: &Input<'_>, row: &[u8]) -> f32 {
    // SAFETY: dotprod feature active and lengths validated in Input::dot.
    unsafe { iq_inner::<ONE_BIT, true>(a, row) }
}

#[target_feature(enable = "neon")]
unsafe fn iq_inner<const ONE_BIT: bool, const DOT: bool>(a: &Input<'_>, row: &[u8]) -> f32 {
    let mut sum = 0.;
    for (i, b) in row.chunks_exact(a.kind.block().1).enumerate() {
        let mut acc = vdupq_n_s32(0);
        for g in 0..16 {
            let (lo, hi, s) = iq_pair::<ONE_BIT>(a.kind, b, g);
            // SAFETY: each pair spans two 8-byte grids and 16 of the
            // 256 activation bytes validated by Input::dot.
            let (w, x) = unsafe {
                (
                    vcombine_s8(vld1_s8(lo.as_ptr()), vld1_s8(hi.as_ptr())),
                    vld1q_s8(a.quant.as_ptr().add(i * 256 + g * 16)),
                )
            };
            let products = if DOT {
                // SAFETY: only the dotprod-enabled entry point selects this branch.
                unsafe { vdotq_s32(vdupq_n_s32(0), w, x) }
            } else {
                let l = vmull_s8(vget_low_s8(w), vget_low_s8(x));
                let h = vmull_high_s8(w, x);
                vpadalq_s16(vpaddlq_s16(l), h)
            };
            acc = vmlaq_n_s32(acc, products, s);
        }
        let d = if ONE_BIT { iq1_scale(b) } else { fp(b, 0) };
        sum += d * a.scales[i] * 0.125 * vaddvq_s32(acc) as f32;
    }
    sum
}

// AArch64 provides NEON on the Apple targets. Keep each block's
// integer accumulator exact before applying its FP16 scale.
#[target_feature(enable = "neon")]
pub(super) unsafe fn dot_q8(a: &Input<'_>, row: &[u8]) -> f32 {
    let mut sum = 0.;
    for (i, (w, x)) in row
        .chunks_exact(34)
        .zip(a.quant.chunks_exact(32))
        .enumerate()
    {
        let mut acc = vdupq_n_s32(0);
        for start in [0, 16] {
            // SAFETY: each load covers 16 of the 32 signed bytes.
            let (a, b) = unsafe {
                (
                    vld1q_s8(w.as_ptr().add(2 + start).cast()),
                    vld1q_s8(x.as_ptr().add(start)),
                )
            };
            let low = vmull_s8(vget_low_s8(a), vget_low_s8(b));
            let high = vmull_high_s8(a, b);
            acc = vpadalq_s16(vpadalq_s16(acc, low), high);
        }
        sum += fp(w, 0) * a.scales[i] * vaddvq_s32(acc) as f32;
    }
    sum
}

// Keep j % 8 in separate lanes to match the portable K-quant reduction.
// Four products per i16 lane are safe even for Q5_K (4 * 127 * 31).
#[target_feature(enable = "neon")]
pub(super) unsafe fn dot_k<const FIVE: bool>(a: &Input<'_>, row: &[u8]) -> f32 {
    let mut sum = 0.;
    let mut low = vdupq_n_f32(0.);
    let mut high = vdupq_n_f32(0.);
    let (stride, header) = if FIVE { (176, 48) } else { (144, 16) };
    for (i, b) in row.chunks_exact(stride).enumerate() {
        let mut acc0 = vdupq_n_s32(0);
        let mut acc1 = vdupq_n_s32(0);
        let mut offset = 0;
        for g in 0..8 {
            let (s, m) = k_scales(b, g);
            offset += i32::from(m) * a.sums[8 * i + g];
            let mut group = vdupq_n_s16(0);
            for j in [0, 16] {
                // SAFETY: the selected 16 bytes fit the 128-byte low-bit
                // array. Only Q5_K has the extra 32 high-bit bytes at +16.
                // Input::dot checks that the input has 256 values/block.
                let (w, x) = unsafe {
                    let packed = vld1q_u8(b.as_ptr().add(header + 32 * (g / 2) + j));
                    let mut q = if g % 2 == 0 {
                        vandq_u8(packed, vdupq_n_u8(15))
                    } else {
                        vshrq_n_u8::<4>(packed)
                    };
                    if FIVE {
                        let bits = vld1q_u8(b.as_ptr().add(16 + j));
                        let plane = vshlq_u8(bits, vdupq_n_s8(4 - g as i8));
                        q = vorrq_u8(q, vandq_u8(plane, vdupq_n_u8(16)));
                    }
                    (
                        vreinterpretq_s8_u8(q),
                        vld1q_s8(a.quant.as_ptr().add(256 * i + 32 * g + j)),
                    )
                };
                group = vmlal_s8(group, vget_low_s8(w), vget_low_s8(x));
                group = vmlal_high_s8(group, w, x);
            }
            acc0 = vmlal_n_s16(acc0, vget_low_s16(group), i16::from(s));
            acc1 = vmlal_n_s16(acc1, vget_high_s16(group), i16::from(s));
        }
        let scale = fp(b, 0) * a.scales[i];
        low = vaddq_f32(low, vmulq_n_f32(vcvtq_f32_s32(acc0), scale));
        high = vaddq_f32(high, vmulq_n_f32(vcvtq_f32_s32(acc1), scale));
        sum -= (fp(b, 2) * a.scales[i]) * offset as f32;
    }
    let mut lanes = [0f32; 8];
    // SAFETY: disjoint four-element halves of the output array.
    unsafe {
        vst1q_f32(lanes.as_mut_ptr(), low);
        vst1q_f32(lanes.as_mut_ptr().add(4), high);
    }
    lanes.into_iter().fold(sum, |a, b| a + b)
}
