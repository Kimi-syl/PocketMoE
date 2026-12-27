use super::*;
use std::arch::aarch64::*;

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
