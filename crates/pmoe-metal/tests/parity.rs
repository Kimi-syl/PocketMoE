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
        let xs: Vec<Vec<f32>> = (0..16)
            .map(|j| {
                (0..n)
                    .map(|i| {
                        ((byte() as f32 * 0.003 - 0.4) * (1. + 0.05 * j as f32))
                            + (i % 7) as f32 * 1e-4
                    })
                    .collect()
            })
            .collect();
        let expected: Vec<Vec<f32>> = xs
            .iter()
            .map(|x| {
                let a = Input::new(k, x);
                data.chunks_exact(stride).map(|w| a.portable(w)).collect()
            })
            .collect();
        let jobs: Vec<_> = xs
            .iter()
            .map(|x| Job {
                kind: k,
                rows,
                offset: 4096,
                buffer: &buffer,
                x,
            })
            .collect();
        if k == Kind::IQ1M {
            // Eight tokens x eight experts x gate/up. Alternate offsets
            // to exercise boundaries between projections sharing a buffer.
            let jobs: Vec<_> = (0..128)
                .map(|i| Job {
                    kind: k,
                    rows: 64,
                    offset: 4096 + ((i / 3) % 2) * 64 * stride,
                    buffer: &buffer,
                    x: &xs[i % 8],
                })
                .collect();
            let result = batch(&jobs)?;
            assert_eq!(result.len(), 128);
            for (i, got) in result.iter().enumerate() {
                let first = ((i / 3) % 2) * 64;
                for (cpu, gpu) in expected[i % 8][first..first + 64].iter().zip(got) {
                    assert!((cpu - gpu).abs() <= 1e-5 * (1. + cpu.abs()));
                }
            }
        }
        for count in [1, 2, 3, 7, 16] {
            for (job_idx, (output, exp)) in batch(&jobs[..count])?
                .into_iter()
                .zip(&expected)
                .enumerate()
            {
                assert_eq!(output.len(), exp.len());
                for (i, (cpu, gpu)) in exp.iter().zip(output).enumerate() {
                    assert!(
                        (cpu - gpu).abs() <= 1e-5 * (1. + cpu.abs()),
                        "{k:?} job {job_idx} row {i}: {cpu} vs {gpu}"
                    );
                }
            }
        }
    }
    // Exercise the full vocabulary output footprint with narrow test rows.
    let rows = 248320;
    let weights = Buffer::new(rows * 34)?;
    let x = [1.0; 32];
    let jobs: Vec<_> = (0..8)
        .map(|_| Job {
            buffer: &weights,
            offset: 0,
            rows,
            kind: Kind::Q8_0,
            x: &x,
        })
        .collect();
    let outputs = batch(&jobs)?;
    assert_eq!(outputs.len(), 8);
    assert!(
        outputs
            .iter()
            .all(|v| v.len() == rows && v.iter().all(|&x| x == 0.))
    );
    // Measure wall time including activation quantization, submission and readback.
    // Alternating order limits warm-up bias. CI timing is diagnostic only.
    for kind in [Kind::Q4K, Kind::Q8_0, Kind::IQ1M] {
        let rows = 16384;
        let mut weights = Buffer::new(rows * kind.bytes(2048)?)?;
        for w in weights.iter_mut() {
            *w = byte() & 0x3f;
        }
        let xs: Vec<Vec<f32>> = (0..4)
            .map(|_| (0..2048).map(|_| byte() as f32 / 128. - 1.).collect())
            .collect();
        let jobs: Vec<_> = xs
            .iter()
            .map(|x| Job {
                buffer: &weights,
                offset: 0,
                kind,
                rows,
                x,
            })
            .collect();
        let mut times = [vec![], vec![]];
        for round in 0..10 {
            for mode in [round % 2, 1 - round % 2] {
                let start = std::time::Instant::now();
                for chunk in jobs.chunks(if mode == 0 { 1 } else { 4 }) {
                    std::hint::black_box(batch(chunk)?);
                }
                if round > 0 {
                    times[mode].push(start.elapsed().as_micros());
                }
            }
        }
        for t in &mut times {
            t.sort_unstable();
        }
        eprintln!(
            "projection {kind:?} 16384x2048 median_us serial={} grouped={}",
            times[0][4], times[1][4]
        );
    }
    Ok(())
}
