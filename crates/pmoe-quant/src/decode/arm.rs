use super::*;
use std::arch::aarch64::*;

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
            let l = vmull_s8(vget_low_s8(w), vget_low_s8(x));
            let h = vmull_high_s8(w, x);
            let products = vpadalq_s16(vpaddlq_s16(l), h);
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
