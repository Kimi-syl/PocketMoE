//! Portable GGUF block formats used by Qwen4 and DFlash2.
use anyhow::{Result, bail, ensure};
mod decode;
pub use decode::{Input, grids};
/// Q4_0 stores two signed nibbles offset by eight and one FP16 scale per 32 values.
pub fn encode_q4(x: &[f32], out: &mut [u8]) -> Result<()> {
    ensure!(
        Kind::Q4_0.bytes(x.len())? == out.len(),
        "invalid Q4 page length"
    );
    for (xs, block) in x.chunks_exact(32).zip(out.chunks_exact_mut(18)) {
        let peak = xs
            .iter()
            .copied()
            .fold(0f32, |a, b| if b.abs() > a.abs() { b } else { a });
        let d = peak / (-8.0);
        let inv = if d != 0.0 { d.recip() } else { 0.0 };
        block[..2].copy_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
        let q = |v: f32| ((v * inv + 8.5) as u8).min(15);
        for i in 0..16 {
            block[2 + i] = q(xs[i]) | (q(xs[i + 16]) << 4);
        }
    }
    Ok(())
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Kind {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q8_0 = 8,
    Q4K = 12,
    Q5K = 13,
    IQ2XXS = 16,
    IQ2XS = 17,
    IQ1S = 19,
    IQ4NL = 20,
    IQ2S = 22,
    IQ1M = 29,
    BF16 = 30,
}
impl Kind {
    pub fn parse(id: u32) -> Result<Self> {
        use Kind::*;
        Ok(match id {
            0 => F32,
            1 => F16,
            2 => Q4_0,
            8 => Q8_0,
            12 => Q4K,
            13 => Q5K,
            16 => IQ2XXS,
            17 => IQ2XS,
            19 => IQ1S,
            20 => IQ4NL,
            22 => IQ2S,
            29 => IQ1M,
            30 => BF16,
            _ => bail!("unsupported GGUF type {id}"),
        })
    }
    pub const fn block(self) -> (usize, usize) {
        use Kind::*;
        match self {
            F32 => (1, 4),
            F16 | BF16 => (1, 2),
            Q4_0 | IQ4NL => (32, 18),
            Q8_0 => (32, 34),
            Q4K => (256, 144),
            Q5K => (256, 176),
            IQ2XXS => (256, 66),
            IQ2XS => (256, 74),
            IQ2S => (256, 82),
            IQ1S => (256, 50),
            IQ1M => (256, 56),
        }
    }
    pub fn bytes(self, n: usize) -> Result<usize> {
        let (q, b) = self.block();
        ensure!(
            n.is_multiple_of(q),
            "row length {n} is not divisible by {q}"
        );
        (n / q)
            .checked_mul(b)
            .ok_or_else(|| anyhow::anyhow!("row size overflow"))
    }
}
