#![cfg(all(feature = "metal", target_vendor = "apple"))]
use anyhow::Result;
use pmoe_metal::{Buffer, Job, activate, batch};
use pmoe_quant::{Input, Kind};

#[test]
fn projections_on_real_gpu() -> Result<()> {
    activate()?;
    let mut seed = 452219u32;
    let mut byte = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 24) as u8
    };
    for k in [
        Kind::Q4K,
        Kind::Q5K,
        Kind::Q8_0,
        Kind::IQ1M,
        Kind::IQ2XXS,
        Kind::IQ2XS,
        Kind::IQ2S,
    ] {
        let n = 2048;
        let rows = 128;
        let stride = k.bytes(n)?;
        let mut buffer = Buffer::new(stride * rows + 4096)?;
        let x: Vec<_> = (0..n).map(|_| byte() as f32 * 0.003 - 0.4).collect();
        let data = &mut buffer[4096..];
        for b in data.chunks_exact_mut(k.block().1) {
            for a in b.iter_mut() {
                *a = byte();
            }
            if k == Kind::IQ1M {
                for j in 0..4 {
                    b[49 + 2 * j] = (b[49 + 2 * j] & 15) | ([0, 0, 0, 2][j] << 4);
                }
            } else {
                b[1] = 0x21;
                if matches!(k, Kind::Q4K | Kind::Q5K) {
                    b[3] = 0x20;
                }
            }
        }
        let a = Input::new(k, &x);
        let expected: Vec<_> = data.chunks_exact(stride).map(|w| a.portable(w)).collect();
        let jobs: Vec<_> = (0..8)
            .map(|_| Job {
                kind: k,
                rows,
                offset: 4096,
                buffer: &buffer,
                x: &x,
            })
            .collect();
        for output in batch(&jobs)? {
            assert_eq!(output.len(), expected.len());
            for (i, (cpu, gpu)) in expected.iter().zip(output).enumerate() {
                assert!(
                    (cpu - gpu).abs() <= 1e-5 * (1. + cpu.abs()),
                    "{k:?} row {i}: {cpu} vs {gpu}"
                );
            }
        }
    }
    Ok(())
}
