#![cfg(all(feature = "metal", target_vendor = "apple"))]
use anyhow::Result;
use pmoe_metal::{
    Buffer, Job, MoeExpertTask, MoeSharedSpec, activate, batch, mixer, mixer_with_routers, moe,
};
use pmoe_quant::{Input, Kind};

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut xx, mut yy, mut xy) = (0.0f64, 0.0f64, 0.0f64);
    for (&u, &v) in a.iter().zip(b) {
        let (u, v) = (u as f64, v as f64);
        xx += u * u;
        yy += v * v;
        xy += u * v;
    }
    if xx == 0.0 && yy == 0.0 {
        return 1.0;
    }
    xy / (xx * yy).sqrt()
}

fn assert_close(label: &str, cpu: &[f32], gpu: &[f32], rel_tol: f32, min_cos: f64) {
    assert_eq!(cpu.len(), gpu.len(), "{label}: length mismatch");
    let cos = cosine(cpu, gpu);
    assert!(cos >= min_cos, "{label}: cosine {cos:.8} < {min_cos}");
    for (i, (&c, &g)) in cpu.iter().zip(gpu).enumerate() {
        let diff = (c - g).abs();
        let bound = rel_tol * c.abs().max(1.0);
        assert!(
            diff <= bound,
            "{label}[{i}]: cpu={c} gpu={g} diff={diff} > bound={bound}"
        );
    }
}

fn fill_quant(buf: &mut [u8], k: Kind, byte: &mut impl FnMut() -> u8) {
    if k == Kind::F32 {
        for chunk in buf.chunks_exact_mut(4) {
            let v = (byte() as f32 / 128.0) - 1.0;
            chunk.copy_from_slice(&v.to_le_bytes());
        }
        return;
    }
    if k == Kind::BF16 {
        for chunk in buf.chunks_exact_mut(2) {
            let v = (byte() as f32 / 128.0) - 1.0;
            let bits = (v.to_bits() >> 16) as u16;
            chunk.copy_from_slice(&bits.to_le_bytes());
        }
        return;
    }
    for (block, b) in buf.chunks_exact_mut(k.block().1).enumerate() {
        for a in b.iter_mut() {
            *a = byte();
        }
        if k == Kind::IQ1M {
            for j in 0..4 {
                b[49 + 2 * j] = (b[49 + 2 * j] & 15) | ([0, 0, 0, 2][j] << 4);
            }
        } else {
            b[1] = if block % 5 == 0 { 1 } else { 0x21 };
            if matches!(k, Kind::Q4K | Kind::Q5K) {
                b[3] = 0x20;
            }
        }
    }
}

fn cpu_mv(k: Kind, data: &[u8], rows: usize, x: &[f32]) -> Vec<f32> {
    let stride = k.bytes(x.len()).unwrap();
    let input = Input::new(k, x);
    data[..rows * stride]
        .chunks_exact(stride)
        .map(|row| input.portable(row))
        .collect()
}

#[test]
fn projections_on_real_gpu() -> Result<()> {
    activate()?;
    let mut seed = 452219u32;
    let mut byte = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 24) as u8
    };
    for k in [
        Kind::F32,
        Kind::BF16,
        Kind::Q4K,
        Kind::Q5K,
        Kind::Q8_0,
        Kind::IQ1M,
        Kind::IQ1S,
        Kind::IQ2XXS,
        Kind::IQ2XS,
        Kind::IQ2S,
    ] {
        let n = 2048;
        let rows = 515; // exercise non-multiple-of-4 row count and the direct 4-row SIMD kernels
        let stride = k.bytes(n)?;
        let mut buffer = Buffer::new(stride * rows + 4096)?;
        fill_quant(&mut buffer[4096..], k, &mut byte);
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
            .map(|x| cpu_mv(k, &buffer[4096..], rows, x))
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
                assert_close(
                    &format!("IQ1M batch {i}"),
                    &expected[i % 8][first..first + 64],
                    got,
                    1e-4,
                    0.999999,
                );
            }
        }
        if matches!(k, Kind::Q4K | Kind::Q5K) {
            // The ABI permits 4-byte-aligned tensor slices. Validate the
            // odd row tail, and compare batched accumulation to direct GEMV.
            let mut shifted = Buffer::new(4 + stride * rows)?;
            shifted[4..].copy_from_slice(&buffer[4096..]);
            let odd: Vec<_> = xs[..4]
                .iter()
                .map(|x| Job {
                    buffer: &shifted,
                    offset: 4,
                    kind: k,
                    rows,
                    x,
                })
                .collect();
            let single: Vec<_> = odd
                .iter()
                .map(|j| batch(std::slice::from_ref(j)).map(|mut a| a.remove(0)))
                .collect::<Result<_>>()?;
            for n in [2, 3, 4] {
                let grouped = batch(&odd[..n])?;
                for (a, b) in single.iter().zip(&grouped) {
                    let changed = a
                        .iter()
                        .zip(b)
                        .filter(|(x, y)| x.to_bits() != y.to_bits())
                        .count();
                    assert_eq!(changed, 0, "{k:?} grouped vs direct n={n}");
                }
            }
        }
        for count in [1, 2, 3, 4, 7, 16] {
            for (job_idx, (output, exp)) in batch(&jobs[..count])?
                .into_iter()
                .zip(&expected)
                .enumerate()
            {
                assert_close(
                    &format!("{k:?} count {count} job {job_idx}"),
                    exp,
                    &output,
                    1e-4,
                    0.999999,
                );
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
    for kind in [
        Kind::Q4K,
        Kind::Q5K,
        Kind::Q8_0,
        Kind::IQ1M,
        Kind::IQ1S,
        Kind::IQ2XXS,
        Kind::IQ2XS,
        Kind::IQ2S,
    ] {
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

#[test]
fn fused_moe_and_mixer_match_cpu() -> Result<()> {
    activate()?;
    let mut seed = 918273u32;
    let mut byte = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 24) as u8
    };
    let silu = |v: f32| v / (1.0 + (-v).exp());
    let sigmoid = |v: f32| 1.0 / (1.0 + (-v).exp());

    // The original quant uses identical gate/up formats. Dynamic 3.5 mixes
    // different strides and a 32-value shared path with 256-value experts.
    for (gate_kind, up_kind, shared_kind) in [
        (Kind::IQ1M, Kind::IQ1M, Kind::Q5K),
        (Kind::IQ1S, Kind::IQ2XS, Kind::Q8_0),
        (Kind::IQ2XXS, Kind::IQ2S, Kind::Q8_0),
    ] {
        let gate_sz = gate_kind.bytes(2048)? * 512;
        let up_sz = up_kind.bytes(2048)? * 512;
        let down_sz = Kind::IQ2XXS.bytes(512)? * 2048;
        let mut exp_bufs = Vec::new();
        for _ in 0..4 {
            let mut b = Buffer::new(gate_sz + up_sz + down_sz)?;
            fill_quant(&mut b[..gate_sz], gate_kind, &mut byte);
            fill_quant(&mut b[gate_sz..gate_sz + up_sz], up_kind, &mut byte);
            fill_quant(&mut b[gate_sz + up_sz..], Kind::IQ2XXS, &mut byte);
            exp_bufs.push(b);
        }
        let mut sh_g = Buffer::new(shared_kind.bytes(2048)? * 512)?;
        let mut sh_u = Buffer::new(shared_kind.bytes(2048)? * 512)?;
        let mut sh_d = Buffer::new(shared_kind.bytes(512)? * 2048)?;
        fill_quant(&mut sh_g, shared_kind, &mut byte);
        fill_quant(&mut sh_u, shared_kind, &mut byte);
        fill_quant(&mut sh_d, shared_kind, &mut byte);

        let xs: Vec<Vec<f32>> = (0..3)
            .map(|_| (0..2048).map(|_| byte() as f32 / 128.0 - 1.0).collect())
            .collect();
        let x_refs: Vec<&[f32]> = xs.iter().map(Vec::as_slice).collect();
        let alphas = [0.6f32, 0.4, 0.75];
        let assignments = [
            (0usize, 0usize, 0.35f32),
            (0, 1, 0.25),
            (0, 2, 0.40),
            (1, 0, 0.65),
            (2, 1, 0.75),
            (3, 2, 0.60),
        ];
        let tasks: Vec<_> = assignments
            .iter()
            .map(|&(e, t, w)| MoeExpertTask {
                buffer: &exp_bufs[e],
                gate_offset: 0,
                up_offset: gate_sz,
                down_offset: gate_sz + up_sz,
                gate_kind,
                up_kind,
                down_kind: Kind::IQ2XXS,
                token: t,
                rank: e,
                weight: w,
            })
            .collect();
        let shared = MoeSharedSpec {
            gate_buf: &sh_g,
            up_buf: &sh_u,
            down_buf: &sh_d,
            gate_kind: shared_kind,
            up_kind: shared_kind,
            down_kind: shared_kind,
            alphas: &alphas,
        };
        let gpu_ys = moe(&x_refs, &tasks, Some(&shared))?;
        let mut cpu_ys = vec![vec![0.0f32; 2048]; 3];
        for &(e, t, w) in &assignments {
            let g = cpu_mv(gate_kind, &exp_bufs[e][..gate_sz], 512, &xs[t]);
            let u = cpu_mv(up_kind, &exp_bufs[e][gate_sz..gate_sz + up_sz], 512, &xs[t]);
            let h: Vec<f32> = g.into_iter().zip(u).map(|(a, b)| silu(a) * b).collect();
            let d = cpu_mv(Kind::IQ2XXS, &exp_bufs[e][gate_sz + up_sz..], 2048, &h);
            for (dst, v) in cpu_ys[t].iter_mut().zip(d) {
                *dst += w * v;
            }
        }
        for t in 0..3 {
            let g = cpu_mv(shared_kind, &sh_g, 512, &xs[t]);
            let u = cpu_mv(shared_kind, &sh_u, 512, &xs[t]);
            let h: Vec<f32> = g.into_iter().zip(u).map(|(a, b)| silu(a) * b).collect();
            let d = cpu_mv(shared_kind, &sh_d, 2048, &h);
            for (dst, v) in cpu_ys[t].iter_mut().zip(d) {
                *dst += alphas[t] * v;
            }
            assert_close(
                &format!("fused moe {gate_kind:?}/{up_kind:?} tok {t}"),
                &cpu_ys[t],
                &gpu_ys[t],
                1e-2,
                0.9999,
            );
        }
    }

    // 2. Fused Mixer (Q8_0 down + Q4K up with inject, and Q8_0 down + Q8_0 up without inject).
    let gamma_vals: Vec<f32> = (0..8192).map(|_| 0.5 + byte() as f32 / 255.0).collect();
    let mut gamma_buf = Buffer::new(8192 * 4)?;
    for (dst, &v) in gamma_buf.chunks_exact_mut(4).zip(&gamma_vals) {
        dst.copy_from_slice(&v.to_le_bytes());
    }
    let mxs: Vec<Vec<f32>> = (0..2)
        .map(|_| (0..8192).map(|_| byte() as f32 / 128.0 - 1.0).collect())
        .collect();
    let mx_refs: Vec<&[f32]> = mxs.iter().map(Vec::as_slice).collect();
    for (down_rows, up_kind) in [(260usize, Kind::Q4K), (256usize, Kind::Q8_0)] {
        let mut down_buf = Buffer::new(Kind::Q8_0.bytes(8192)? * down_rows)?;
        let mut up_buf = Buffer::new(up_kind.bytes(256)? * 8192)?;
        fill_quant(&mut down_buf, Kind::Q8_0, &mut byte);
        fill_quant(&mut up_buf, up_kind, &mut byte);
        let (gpu_mixed, gpu_inj) = mixer(
            &gamma_buf,
            &down_buf,
            Kind::Q8_0,
            down_rows,
            &up_buf,
            up_kind,
            &mx_refs,
        )?;
        for t in 0..2 {
            let mut n = mxs[t].clone();
            for (s, w) in n.chunks_exact_mut(2048).zip(gamma_vals.chunks_exact(2048)) {
                let mean = s.iter().map(|a| (a * a) as f64).sum::<f64>() / 2048.0;
                let sc = (mean as f32 + 1e-6).sqrt().recip();
                for (v, a) in s.iter_mut().zip(w) {
                    *v = (*v * sc) * a;
                }
            }
            let mut z = cpu_mv(Kind::Q8_0, &down_buf, down_rows, &n);
            for a in &mut z[..256] {
                *a = silu(*a * 0.25);
            }
            let inj: Vec<f32> = z[256..].iter().map(|a| 2.0 * sigmoid(*a * 0.25)).collect();
            let gate = cpu_mv(up_kind, &up_buf, 8192, &z[..256]);
            let mut mixed = vec![0.0f32; 2048];
            for j in 0..8192 {
                mixed[j % 2048] += 0.25 * n[j] * sigmoid(gate[j]);
            }
            assert_close(
                &format!("fused mixer {down_rows}/{up_kind:?} tok {t}"),
                &mixed,
                &gpu_mixed[t],
                1e-2,
                0.9999,
            );
            assert_close(
                &format!("fused mixer inject {down_rows} tok {t}"),
                &inj,
                &gpu_inj[t],
                1e-2,
                0.9999,
            );
        }
        if down_rows == 260 {
            let mut r0_buf = Buffer::new(Kind::F32.bytes(2048)? * 256)?;
            let mut r1_buf = Buffer::new(Kind::F32.bytes(2048)? * 256)?;
            fill_quant(&mut r0_buf, Kind::F32, &mut byte);
            fill_quant(&mut r1_buf, Kind::F32, &mut byte);
            let (gm, gi, gr0, gr1) = mixer_with_routers(
                &gamma_buf,
                &down_buf,
                Kind::Q8_0,
                down_rows,
                &up_buf,
                up_kind,
                Some((&r0_buf, 256)),
                Some((&r1_buf, 256)),
                &mx_refs,
            )?;
            for t in 0..2 {
                assert_close("mixer+router mixed", &gpu_mixed[t], &gm[t], 1e-5, 0.999999);
                assert_close("mixer+router inject", &gpu_inj[t], &gi[t], 1e-5, 0.999999);
                let exp0 = cpu_mv(Kind::F32, &r0_buf, 256, &gm[t]);
                let exp1 = cpu_mv(Kind::F32, &r1_buf, 256, &gm[t]);
                assert_close("mixer+router r0", &exp0, &gr0[t], 1e-4, 0.99999);
                assert_close("mixer+router r1", &exp1, &gr1[t], 1e-4, 0.99999);
            }
        }
    }
    Ok(())
}

/// A gap between gate and up forces the generic two-dispatch fallback. Both
/// layouts contain identical bytes and exercise all projection run lengths.
#[test]
fn adjacent_expert_planes_match_padded() -> Result<()> {
    activate()?;
    let mut seed = 8421u32;
    let mut byte = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 24) as u8
    };
    let xs: Vec<Vec<f32>> = (0..8)
        .map(|_| (0..2048).map(|_| byte() as f32 / 128. - 1.).collect())
        .collect();
    let refs: Vec<_> = xs.iter().map(Vec::as_slice).collect();
    for k in [Kind::IQ1M, Kind::IQ2XXS, Kind::Q4K, Kind::Q8_0] {
        let down = Kind::IQ2XS;
        let plane = k.bytes(2048)? * 512;
        let len = 2 * plane + down.bytes(512)? * 2048;
        let mut packed = Vec::new();
        let mut padded = Vec::new();
        for _ in 0..8 {
            let mut b = Buffer::new(len)?;
            fill_quant(&mut b[..2 * plane], k, &mut byte);
            fill_quant(&mut b[2 * plane..], down, &mut byte);
            let mut alt = Buffer::new(len + 256)?;
            alt[..plane].copy_from_slice(&b[..plane]);
            alt[plane + 256..].copy_from_slice(&b[plane..]);
            packed.push(b);
            padded.push(alt);
        }
        for n in [1, 2, 3, 4, 5, 8] {
            let mut tasks = [Vec::new(), Vec::new()];
            for (mode, (buffers, gap)) in [(&padded, 256), (&packed, 0)].into_iter().enumerate() {
                for (rank, buffer) in buffers.iter().enumerate() {
                    for token in 0..n {
                        tasks[mode].push(MoeExpertTask {
                            rank,
                            token,
                            buffer,
                            weight: 0.125,
                            gate_offset: 0,
                            up_offset: plane + gap,
                            down_offset: 2 * plane + gap,
                            gate_kind: k,
                            up_kind: k,
                            down_kind: down,
                        });
                    }
                }
            }
            let bench = k == Kind::IQ1M && matches!(n, 1 | 3 | 8);
            let mut samples = [Vec::new(), Vec::new()];
            for trial in 0..if bench { 12 } else { 1 } {
                let mut pair = [vec![], vec![]];
                for mode in [trial % 2, 1 - trial % 2] {
                    let start = std::time::Instant::now();
                    pair[mode] =
                        pmoe_metal::moe_with_grouping(&refs[..n], &tasks[mode], None, false)?;
                    if trial > 0 {
                        samples[mode].push(start.elapsed().as_micros());
                    }
                }
                for (a, b) in pair[0].iter().zip(&pair[1]) {
                    let changed = a
                        .iter()
                        .zip(b)
                        .filter(|(x, y)| x.to_bits() != y.to_bits())
                        .count();
                    assert_eq!(changed, 0, "{k:?} paired vs padded n={n}");
                    assert!(a.iter().all(|v| v.is_finite()));
                }
            }
            if bench {
                for sample in &mut samples {
                    sample.sort_unstable();
                }
                eprintln!(
                    "IQ1_M gate/up n={n} median_us separate={} paired={}",
                    samples[0][5], samples[1][5]
                );
            }
        }
    }
    Ok(())
}

/// Exercise the actual eight-token, eight-expert limit including all 72
/// scratch slots. Use a single-token dispatch as an independent layout oracle.
#[test]
fn full_moe_scratch_and_mixed_quantization() -> Result<()> {
    activate()?;
    let mut seed = 432188u32;
    let mut byte = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 24) as u8
    };
    let xs: Vec<Vec<f32>> = (0..8)
        .map(|_| (0..2048).map(|_| byte() as f32 / 128. - 1.).collect())
        .collect();
    let refs: Vec<_> = xs.iter().map(Vec::as_slice).collect();
    let mut matrix = |k: Kind, cols, rows| -> Result<Buffer> {
        let mut b = Buffer::new(k.bytes(cols)? * rows)?;
        fill_quant(&mut b, k, &mut byte);
        Ok(b)
    };
    let g = matrix(Kind::Q5K, 2048, 512)?;
    let u = matrix(Kind::Q5K, 2048, 512)?;
    let d = matrix(Kind::Q5K, 512, 2048)?;
    let alphas = [0.06; 8];
    let shared = MoeSharedSpec {
        gate_buf: &g,
        up_buf: &u,
        down_buf: &d,
        gate_kind: Kind::Q5K,
        up_kind: Kind::Q5K,
        down_kind: Kind::Q5K,
        alphas: &alphas,
    };
    for down in [Kind::IQ2XS, Kind::IQ2S, Kind::Q8_0] {
        let k = Kind::IQ2XXS;
        let len = k.bytes(2048)? * 512;
        let mut buffers = Vec::new();
        for _ in 0..8 {
            let mut b = Buffer::new(len * 2 + down.bytes(512)? * 2048)?;
            fill_quant(&mut b[..len * 2], k, &mut byte);
            fill_quant(&mut b[len * 2..], down, &mut byte);
            buffers.push(b);
        }
        let tasks = |n| {
            buffers
                .iter()
                .enumerate()
                .flat_map(|(rank, buffer)| {
                    (0..n).map(move |token| MoeExpertTask {
                        rank,
                        buffer,
                        gate_offset: 0,
                        up_offset: len,
                        down_offset: 2 * len,
                        gate_kind: k,
                        up_kind: k,
                        down_kind: down,
                        token,
                        weight: 0.125,
                    })
                })
                .collect::<Vec<_>>()
        };
        let batched = moe(&refs, &tasks(8), Some(&shared))?;
        let mut reordered = tasks(8);
        // Reverse expert runs while preserving token order inside each run.
        // The exact same per-token result must come out of the reduction.
        reordered.sort_by_key(|t| std::cmp::Reverse(t.rank));
        assert_eq!(
            moe(&refs, &reordered, Some(&shared))?,
            batched,
            "reordering expert work changed verification results"
        );
        if down == Kind::IQ2XS {
            for n in [1, 2, 3, 5, 8] {
                let full = tasks(n);
                let spec = MoeSharedSpec {
                    alphas: &alphas[..n],
                    ..shared
                };
                let mut samples = [Vec::new(), Vec::new()];
                for trial in 0..12 {
                    let mut pair = [vec![], vec![]];
                    for mode in [trial % 2, 1 - trial % 2] {
                        let start = std::time::Instant::now();
                        pair[mode] = pmoe_metal::moe_with_grouping(
                            &refs[..n],
                            &full,
                            Some(&spec),
                            mode == 1,
                        )?;
                        if trial > 0 {
                            samples[mode].push(start.elapsed().as_micros());
                        }
                    }
                    for (a, b) in pair[0].iter().zip(&pair[1]) {
                        assert_close("indirect routed experts", a, b, 1e-5, 0.999999);
                    }
                }
                for sample in &mut samples {
                    sample.sort_unstable();
                }
                eprintln!(
                    "routed n={n} median_us separate={} grouped={}",
                    samples[0][5], samples[1][5]
                );
            }
        }
        for (t, row) in batched.iter().enumerate() {
            let one = MoeSharedSpec {
                alphas: &alphas[t..=t],
                ..shared
            };
            let serial = moe(&refs[t..=t], &tasks(1), Some(&one))?;
            assert_close(
                &format!("{down:?} token {t}"),
                &serial[0],
                row,
                1e-3,
                0.99999,
            );
        }
    }
    Ok(())
}

#[test]
fn chained_attention_matches_separate_commands() -> Result<()> {
    use pmoe_metal::{Blend, Mixer, Projection};
    activate()?;
    let mut seed = 72736u32;
    let mut byte = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 24) as u8
    };
    let mut matrix = |k: Kind, cols, rows| -> Result<Buffer> {
        let mut b = Buffer::new(k.bytes(cols)? * rows)?;
        fill_quant(&mut b, k, &mut byte);
        Ok(b)
    };
    let gamma = matrix(Kind::F32, 8192, 1)?;
    let down = matrix(Kind::Q8_0, 8192, 260)?;
    let up = matrix(Kind::Q4K, 256, 8192)?;
    let qkv = matrix(Kind::Q4K, 2048, 12288)?;
    let ba = matrix(Kind::Q8_0, 2048, 64)?;
    let attn = matrix(Kind::Q5K, 4096, 2048)?;
    let router = matrix(Kind::F32, 2048, 256)?;
    let index = matrix(Kind::BF16, 2048, 128)?;
    let value = matrix(Kind::Q5K, 2048, 512)?;
    let mix = Mixer {
        gamma: &gamma,
        down_buf: &down,
        down_kind: Kind::Q8_0,
        down_rows: 260,
        up_buf: &up,
        up_kind: Kind::Q4K,
    };
    let projections = [
        Projection {
            buffer: &qkv,
            kind: Kind::Q4K,
            rows: 12288,
        },
        Projection {
            buffer: &ba,
            kind: Kind::Q8_0,
            rows: 64,
        },
        Projection {
            buffer: &value,
            kind: Kind::Q5K,
            rows: 512,
        },
        Projection {
            buffer: &index,
            kind: Kind::BF16,
            rows: 128,
        },
        Projection {
            buffer: &router,
            kind: Kind::F32,
            rows: 256,
        },
    ];
    let mut values = |cols| -> Vec<Vec<f32>> {
        (0..8)
            .map(|_| (0..cols).map(|_| byte() as f32 / 128. - 1.).collect())
            .collect()
    };
    let streams = values(8192);
    let mut h = values(4096);
    for row in &mut h {
        for (i, x) in row.iter_mut().enumerate() {
            *x *= 0.813_934 + (i % 31) as f32 * 0.017;
        }
    }
    h[0].fill(0.);
    let gates = values(4);
    for n in [1, 2, 3, 5, 8] {
        let xs: Vec<_> = streams[..n].iter().map(Vec::as_slice).collect();
        let inputs: Vec<_> = h[..n].iter().map(Vec::as_slice).collect();
        let inject: Vec<_> = gates[..n].iter().map(Vec::as_slice).collect();
        let blend = Blend {
            weight: &attn,
            kind: Kind::Q5K,
            inputs: &inputs,
            inject: &inject,
        };
        let a = mix.project(&xs, None, &projections)?;
        let jobs: Vec<_> = projections
            .iter()
            .flat_map(|p| {
                a.mixed.iter().map(move |x| Job {
                    buffer: p.buffer,
                    kind: p.kind,
                    rows: p.rows,
                    offset: 0,
                    x,
                })
            })
            .collect();
        let expected = batch(&jobs)?;
        for (idx, (r, e)) in a.projected.iter().flatten().zip(&expected).enumerate() {
            let diff = e.iter().zip(r).filter(|(a, b)| a != b).count();
            assert_eq!(
                diff,
                0,
                "projection n={n} idx={idx} {:?}",
                projections[idx / n].kind
            );
        }
        let jobs: Vec<_> = inputs
            .iter()
            .map(|x| Job {
                buffer: &attn,
                kind: Kind::Q5K,
                rows: 2048,
                offset: 0,
                x,
            })
            .collect();
        let y = batch(&jobs)?;
        let b = mix.project(&xs, Some(&blend), &projections[4..])?;
        let residual = b.residual.as_ref().unwrap();
        for i in 0..n {
            let mut reference = streams[i].clone();
            for (stream, &g) in reference.chunks_exact_mut(2048).zip(&gates[i]) {
                for (v, z) in stream.iter_mut().zip(&y[i]) {
                    *v += g * z;
                }
            }
            let diff = reference
                .iter()
                .zip(&residual[i])
                .filter(|(a, b)| a != b)
                .count();
            assert_eq!(diff, 0, "residual n={n} i={i}");
        }
        let rs: Vec<_> = residual.iter().map(Vec::as_slice).collect();
        let b_ref = mix.project(&rs, None, &projections[4..])?;
        for i in 0..n {
            assert_close("blend mix", &b_ref.mixed[i], &b.mixed[i], 1e-5, 0.999999);
            assert_close(
                "blend route",
                &b_ref.projected[0][i],
                &b.projected[0][i],
                1e-5,
                0.999999,
            );
        }
        if n <= 3 {
            let mut elapsed = [Vec::new(), Vec::new()];
            for round in 0..12 {
                for mode in [round % 2, 1 - round % 2] {
                    let start = std::time::Instant::now();
                    if mode == 0 {
                        let base = mix.project(&xs, None, &[])?;
                        let pair: Vec<_> = projections[..2]
                            .iter()
                            .flat_map(|p| {
                                base.mixed.iter().map(move |x| Job {
                                    buffer: p.buffer,
                                    kind: p.kind,
                                    rows: p.rows,
                                    offset: 0,
                                    x,
                                })
                            })
                            .collect();
                        std::hint::black_box(batch(&pair)?);
                    } else {
                        std::hint::black_box(mix.project(&xs, None, &projections[..2])?);
                    }
                    if round > 0 {
                        elapsed[mode].push(start.elapsed().as_micros());
                    }
                }
            }
            for samples in &mut elapsed {
                samples.sort_unstable();
            }
            eprintln!(
                "Delta input n={n} median_us separate={} chained={}",
                elapsed[0][5], elapsed[1][5]
            );
        }
    }
    Ok(())
}

#[test]
fn fused_delta_layer_matches_cpu() -> Result<()> {
    use pmoe_metal::{Blend, DeltaLayer, FloatBuffer, Mixer, Projection};
    activate()?;
    let mut seed = 551199u32;
    let mut byte = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 24) as u8
    };
    let mut matrix = |k: Kind, cols, rows| -> Result<Buffer> {
        let mut b = Buffer::new(k.bytes(cols)? * rows)?;
        fill_quant(&mut b, k, &mut byte);
        Ok(b)
    };
    let attn_gamma = matrix(Kind::F32, 8192, 1)?;
    let attn_down = matrix(Kind::Q8_0, 8192, 260)?;
    let attn_up = matrix(Kind::Q4K, 256, 8192)?;
    let ffn_gamma = matrix(Kind::F32, 8192, 1)?;
    let ffn_down = matrix(Kind::Q8_0, 8192, 260)?;
    let ffn_up = matrix(Kind::Q4K, 256, 8192)?;
    let qkvz = matrix(Kind::Q4K, 2048, 12288)?;
    let ba = matrix(Kind::Q8_0, 2048, 64)?;
    let ssm_out = matrix(Kind::Q5K, 4096, 2048)?;
    let router0 = matrix(Kind::F32, 2048, 256)?;
    let router1 = matrix(Kind::F32, 2048, 256)?;

    let a_vec: Vec<f32> = (0..32)
        .map(|_| -0.05 - (byte() as f32 / 255.0) * 0.5)
        .collect();
    let dt_vec: Vec<f32> = (0..32).map(|_| (byte() as f32 / 128.0) - 1.0).collect();
    let gamma_vec: Vec<f32> = (0..128).map(|_| 0.5 + (byte() as f32 / 255.0)).collect();
    let conv_vec: Vec<f32> = (0..4 * 8192)
        .map(|_| (byte() as f32 / 128.0 - 1.0) * 0.25)
        .collect();
    let mut packed_params = Vec::with_capacity(32960);
    packed_params.extend_from_slice(&a_vec);
    packed_params.extend_from_slice(&dt_vec);
    packed_params.extend_from_slice(&gamma_vec);
    packed_params.extend_from_slice(&conv_vec);
    let params_buf = FloatBuffer::from_slice(&packed_params)?;

    let attn_mix = Mixer {
        gamma: &attn_gamma,
        down_buf: &attn_down,
        down_kind: Kind::Q8_0,
        down_rows: 260,
        up_buf: &attn_up,
        up_kind: Kind::Q4K,
    };
    let ffn_mix = Mixer {
        gamma: &ffn_gamma,
        down_buf: &ffn_down,
        down_kind: Kind::Q8_0,
        down_rows: 260,
        up_buf: &ffn_up,
        up_kind: Kind::Q4K,
    };
    let delta_layer = DeltaLayer {
        attn_mix: Mixer {
            gamma: &attn_gamma,
            down_buf: &attn_down,
            down_kind: Kind::Q8_0,
            down_rows: 260,
            up_buf: &attn_up,
            up_kind: Kind::Q4K,
        },
        qkvz: Projection {
            buffer: &qkvz,
            kind: Kind::Q4K,
            rows: 12288,
        },
        ba: Projection {
            buffer: &ba,
            kind: Kind::Q8_0,
            rows: 64,
        },
        params: &params_buf,
        ssm_out: &ssm_out,
        ssm_out_kind: Kind::Q5K,
        ffn_mix: Mixer {
            gamma: &ffn_gamma,
            down_buf: &ffn_down,
            down_kind: Kind::Q8_0,
            down_rows: 260,
            up_buf: &ffn_up,
            up_kind: Kind::Q4K,
        },
    };
    let routers = [
        Projection {
            buffer: &router0,
            kind: Kind::F32,
            rows: 256,
        },
        Projection {
            buffer: &router1,
            kind: Kind::F32,
            rows: 256,
        },
    ];
    let silu = |x: f32| x / (1.0 + (-x).exp());
    let sigmoid = |x: f32| 1.0 / (1.0 + (-x).exp());
    let streams: Vec<Vec<f32>> = (0..8)
        .map(|_| (0..8192).map(|_| byte() as f32 / 128.0 - 1.0).collect())
        .collect();
    let mut staged = FloatBuffer::zeros(pmoe_metal::DELTA_FLOATS)?;
    let init_state: Vec<f32> = (0..32 * 128 * 128 + 3 * 8192)
        .map(|_| (byte() as f32 / 128.0 - 1.0) * 0.1)
        .collect();

    for n in [1usize, 2, 3, 5, 8] {
        let xs: Vec<&[f32]> = streams[..n].iter().map(Vec::as_slice).collect();
        let mut gpu_state = FloatBuffer::from_slice(&init_state)?;
        staged.fill(f32::NAN);
        let mut tape = pmoe_metal::DeltaTape::full();
        let gpu_res = delta_layer.run(
            &xs,
            pmoe_metal::DeltaUpdate::new(&mut gpu_state, &mut staged),
            &routers,
            Some(&mut tape),
        )?;

        assert_eq!(
            &*staged, &init_state,
            "committed state was modified in place"
        );
        assert!(
            gpu_state.iter().all(|x| x.is_finite()),
            "incomplete staged state"
        );
        // Reference: separate Metal mixer/projections + CPU Delta::step_state.
        let mut cpu_state = init_state.clone();
        let attn_projs = [
            Projection {
                buffer: &qkvz,
                kind: Kind::Q4K,
                rows: 12288,
            },
            Projection {
                buffer: &ba,
                kind: Kind::Q8_0,
                rows: 64,
            },
        ];
        let step1 = attn_mix.project(&xs, None, &attn_projs)?;
        let mut ys = Vec::with_capacity(n);
        let mut ref_replay_qkv = Vec::new();
        for t in 0..n {
            let mut z = step1.projected[0][t].clone();
            let ba_row = &step1.projected[1][t];
            let (qkv, z_gate) = z.split_at_mut(8192);
            if t + 1 < n {
                ref_replay_qkv.push(qkv.to_vec());
            }
            let (state, hist) = cpu_state.split_at_mut(32 * 128 * 128);
            for i in 0..8192 {
                let raw = qkv[i];
                let mut val = 0.0f32;
                for j in 0..3 {
                    val += hist[j * 8192 + i] * conv_vec[4 * i + j];
                }
                qkv[i] = silu(val + raw * conv_vec[4 * i + 3]);
                hist[i] = raw;
            }
            hist.rotate_left(8192);
            let (qk, v) = qkv.split_at_mut(4096);
            for h in qk.chunks_exact_mut(128) {
                let s = ((h.iter().map(|a| (a * a) as f64).sum::<f64>() as f32 + 1e-6) / 128.0)
                    .sqrt()
                    .recip();
                h.iter_mut()
                    .for_each(|x| *x = (*x * s) * 128f32.sqrt().recip());
            }
            let (q, k) = qk.split_at(2048);
            let mut out = vec![0.0f32; 4096];
            let inv_sqrt_128 = 128f32.sqrt().recip();
            for h in 0..32 {
                let at = (h % 16) * 128;
                let (qh, kh) = (&q[at..at + 128], &k[at..at + 128]);
                let beta = sigmoid(ba_row[h]);
                let alpha = ba_row[h + 32] + dt_vec[h];
                let sp = if alpha > 20.0 {
                    alpha
                } else {
                    alpha.exp().ln_1p()
                };
                let decay = (a_vec[h] * sp).exp();
                let s_head = &mut state[h * 16384..(h + 1) * 16384];
                let o_head = &mut out[h * 128..(h + 1) * 128];
                for j in 0..128 {
                    let row = &mut s_head[j * 128..(j + 1) * 128];
                    let mut dk = 0.0f32;
                    for c in 0..128 {
                        row[c] *= decay;
                        dk += row[c] * kh[c];
                    }
                    let d = beta * (v[h * 128 + j] - dk);
                    let mut dq = 0.0f32;
                    for c in 0..128 {
                        row[c] += d * kh[c];
                        dq += row[c] * qh[c];
                    }
                    o_head[j] = dq * inv_sqrt_128;
                }
                let sq: f32 = o_head.iter().map(|x| x * x).sum();
                let scale = (sq / 128.0 + 1e-6).sqrt().recip();
                for j in 0..128 {
                    o_head[j] = (o_head[j] * scale) * gamma_vec[j] * sigmoid(z_gate[h * 128 + j]);
                }
            }
            ys.push(out);
        }
        let y_refs: Vec<&[f32]> = ys.iter().map(Vec::as_slice).collect();
        let inj_refs: Vec<&[f32]> = step1.inject.iter().map(Vec::as_slice).collect();
        let blend = Blend {
            weight: &ssm_out,
            kind: Kind::Q5K,
            inputs: &y_refs,
            inject: &inj_refs,
        };
        let step2 = ffn_mix.project(&xs, Some(&blend), &routers)?;
        let ref_hs = step2.residual.unwrap();
        for t in 0..n {
            assert_close(
                &format!("delta hs n={n} t={t}"),
                &ref_hs[t],
                &gpu_res.hs[t],
                5e-3,
                0.99999,
            );
            assert_close(
                &format!("delta ffn_mixed n={n} t={t}"),
                &step2.mixed[t],
                &gpu_res.ffn_mixed[t],
                5e-3,
                0.99999,
            );
            assert_close(
                &format!("delta router0 n={n} t={t}"),
                &step2.projected[0][t],
                &gpu_res.projected[0][t],
                5e-3,
                0.99999,
            );
            assert_close(
                &format!("delta router1 n={n} t={t}"),
                &step2.projected[1][t],
                &gpu_res.projected[1][t],
                5e-3,
                0.99999,
            );
        }
        let max_state_diff = cpu_state
            .iter()
            .zip(gpu_state.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_hs_diff = ref_hs[0]
            .iter()
            .zip(gpu_res.hs[0].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "Delta parity n={n}: state_max_diff={max_state_diff:.3e} state_cos={:.9} hs_max_diff={max_hs_diff:.3e} hs_cos={:.9}",
            cosine(&cpu_state, &gpu_state),
            cosine(&ref_hs[0], &gpu_res.hs[0]),
        );
        assert_close(
            &format!("delta state n={n}"),
            &cpu_state,
            &gpu_state,
            1e-4,
            0.999999,
        );
        if n > 1 {
            for t in 0..n - 1 {
                assert_close(
                    "delta replay qkv",
                    &ref_replay_qkv[t],
                    tape.input(t),
                    1e-5,
                    0.999999,
                );
            }
        }
        let mut replayed = init_state.clone();
        let (state, hist) = replayed.split_at_mut(32 * 128 * 128);
        // Sizes 1 and 2 also exercise retaining part of the previous history.
        assert_eq!(tape.recorded(), n);
        tape.apply(state, hist, n);
        let changed = gpu_state
            .iter()
            .zip(&replayed)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        println!("delta replay n={n} changed={changed}");
        assert_eq!(
            changed, 0,
            "GPU replay did not reproduce the committed state"
        );
        // Timing comparison on Apple GPU: 1 fused GPU DeltaNet layer vs 2 Metal commands (without CPU Delta!).
        let mut samples = [Vec::new(), Vec::new()];
        for round in 0..10 {
            for mode in [round % 2, 1 - round % 2] {
                let start = std::time::Instant::now();
                if mode == 0 {
                    let s1 = attn_mix.project(&xs, None, &attn_projs)?;
                    let inj_r: Vec<&[f32]> = s1.inject.iter().map(Vec::as_slice).collect();
                    let bl = Blend {
                        weight: &ssm_out,
                        kind: Kind::Q5K,
                        inputs: &y_refs,
                        inject: &inj_r,
                    };
                    std::hint::black_box(ffn_mix.project(&xs, Some(&bl), &routers)?);
                } else {
                    std::hint::black_box(delta_layer.run(
                        &xs,
                        pmoe_metal::DeltaUpdate::new(&mut gpu_state, &mut staged),
                        &routers,
                        None,
                    )?);
                }
                if round > 0 {
                    samples[mode].push(start.elapsed().as_micros());
                }
            }
        }
        for s in &mut samples {
            s.sort_unstable();
        }
        eprintln!(
            "Delta full layer n={n} median_us two_cmd_no_cpu_delta={} fused_1cmd_with_gpu_delta={}",
            samples[0][4], samples[1][4]
        );
    }
    Ok(())
}

#[test]
fn fused_moe_delta_and_mixer_match_separate() -> Result<()> {
    use pmoe_metal::{
        DeltaLayer, FloatBuffer, Mixer, MoeExpertTask, MoeSharedSpec, Projection, moe_and_delta,
        moe_and_mixer,
    };
    activate()?;
    let mut seed = 882211u32;
    let mut byte = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 24) as u8
    };
    // Build 8 distinct experts (IQ2XXS gate/up, Q4K down) + shared expert (Q4K)
    let gk = Kind::IQ2XXS;
    let dk = Kind::Q4K;
    let gb = gk.bytes(2048)? * 512;
    let db = dk.bytes(512)? * 2048;
    let mut experts = Vec::new();
    for _ in 0..8 {
        let mut buf = Buffer::new(2 * gb + db)?;
        fill_quant(&mut buf[..gb], gk, &mut byte);
        fill_quant(&mut buf[gb..2 * gb], gk, &mut byte);
        fill_quant(&mut buf[2 * gb..], dk, &mut byte);
        experts.push(buf);
    }
    let mut matrix = |k: Kind, cols, rows| -> Result<Buffer> {
        let mut b = Buffer::new(k.bytes(cols)? * rows)?;
        fill_quant(&mut b, k, &mut byte);
        Ok(b)
    };
    let sh_g = matrix(Kind::Q4K, 2048, 512)?;
    let sh_u = matrix(Kind::Q4K, 2048, 512)?;
    let sh_d = matrix(Kind::Q4K, 512, 2048)?;
    let attn_gamma = matrix(Kind::F32, 8192, 1)?;
    let attn_down = matrix(Kind::Q8_0, 8192, 260)?;
    let attn_up = matrix(Kind::Q4K, 256, 8192)?;
    let ffn_gamma = matrix(Kind::F32, 8192, 1)?;
    let ffn_down = matrix(Kind::Q8_0, 8192, 260)?;
    let ffn_up = matrix(Kind::Q4K, 256, 8192)?;
    let qkvz = matrix(Kind::Q4K, 2048, 12288)?;
    let ba = matrix(Kind::Q8_0, 2048, 64)?;
    let ssm_out = matrix(Kind::Q5K, 4096, 2048)?;
    let router0 = matrix(Kind::F32, 2048, 256)?;
    let router1 = matrix(Kind::F32, 2048, 256)?;
    let qsa_q = matrix(Kind::Q4K, 2048, 8192)?;
    let qsa_k = matrix(Kind::Q8_0, 2048, 512)?;
    let qsa_v = matrix(Kind::Q5K, 2048, 512)?;
    let qsa_ik = matrix(Kind::BF16, 2048, 128)?;

    let mut packed_params = Vec::with_capacity(32960);
    for _ in 0..32 {
        packed_params.push(-0.05 - (byte() as f32 / 255.0) * 0.5);
    }
    for _ in 0..32 {
        packed_params.push((byte() as f32 / 128.0) - 1.0);
    }
    for _ in 0..128 {
        packed_params.push(0.5 + (byte() as f32 / 255.0));
    }
    for _ in 0..4 * 8192 {
        packed_params.push((byte() as f32 / 128.0 - 1.0) * 0.25);
    }
    let params_buf = FloatBuffer::from_slice(&packed_params)?;

    let attn_mix = Mixer {
        gamma: &attn_gamma,
        down_buf: &attn_down,
        down_kind: Kind::Q8_0,
        down_rows: 260,
        up_buf: &attn_up,
        up_kind: Kind::Q4K,
    };
    let delta_layer = DeltaLayer {
        attn_mix: Mixer {
            gamma: &attn_gamma,
            down_buf: &attn_down,
            down_kind: Kind::Q8_0,
            down_rows: 260,
            up_buf: &attn_up,
            up_kind: Kind::Q4K,
        },
        qkvz: Projection {
            buffer: &qkvz,
            kind: Kind::Q4K,
            rows: 12288,
        },
        ba: Projection {
            buffer: &ba,
            kind: Kind::Q8_0,
            rows: 64,
        },
        params: &params_buf,
        ssm_out: &ssm_out,
        ssm_out_kind: Kind::Q5K,
        ffn_mix: Mixer {
            gamma: &ffn_gamma,
            down_buf: &ffn_down,
            down_kind: Kind::Q8_0,
            down_rows: 260,
            up_buf: &ffn_up,
            up_kind: Kind::Q4K,
        },
    };
    let routers = [
        Projection {
            buffer: &router0,
            kind: Kind::F32,
            rows: 256,
        },
        Projection {
            buffer: &router1,
            kind: Kind::F32,
            rows: 256,
        },
    ];
    let qsa_projs = [
        Projection {
            buffer: &qsa_q,
            kind: Kind::Q4K,
            rows: 8192,
        },
        Projection {
            buffer: &qsa_k,
            kind: Kind::Q8_0,
            rows: 512,
        },
        Projection {
            buffer: &qsa_v,
            kind: Kind::Q5K,
            rows: 512,
        },
        Projection {
            buffer: &qsa_ik,
            kind: Kind::BF16,
            rows: 128,
        },
    ];

    let moe_xs_v: Vec<Vec<f32>> = (0..3)
        .map(|_| (0..2048).map(|_| byte() as f32 / 128.0 - 1.0).collect())
        .collect();
    let hs_v: Vec<Vec<f32>> = (0..3)
        .map(|_| (0..8192).map(|_| byte() as f32 / 128.0 - 1.0).collect())
        .collect();
    let inj_v: Vec<Vec<f32>> = (0..3)
        .map(|_| (0..4).map(|_| 0.5 + (byte() as f32 / 255.0)).collect())
        .collect();
    let mut staged = FloatBuffer::zeros(pmoe_metal::DELTA_FLOATS)?;
    let init_state: Vec<f32> = (0..32 * 128 * 128 + 3 * 8192)
        .map(|_| (byte() as f32 / 128.0 - 1.0) * 0.1)
        .collect();

    for n in [1usize, 3] {
        let moe_xs: Vec<&[f32]> = moe_xs_v[..n].iter().map(Vec::as_slice).collect();
        let hs: Vec<&[f32]> = hs_v[..n].iter().map(Vec::as_slice).collect();
        let inj: Vec<&[f32]> = inj_v[..n].iter().map(Vec::as_slice).collect();
        let alphas = vec![0.42f32; n];
        let shared = MoeSharedSpec {
            gate_buf: &sh_g,
            up_buf: &sh_u,
            down_buf: &sh_d,
            gate_kind: Kind::Q4K,
            up_kind: Kind::Q4K,
            down_kind: Kind::Q4K,
            alphas: &alphas,
        };
        let mut tasks = Vec::new();
        for t in 0..n {
            for e in 0..8 {
                tasks.push(MoeExpertTask {
                    buffer: &experts[e],
                    gate_offset: 0,
                    up_offset: gb,
                    down_offset: 2 * gb,
                    gate_kind: gk,
                    up_kind: gk,
                    down_kind: dk,
                    token: t,
                    rank: e,
                    weight: 0.125,
                });
            }
        }

        // 1) Reference: moe -> residual -> delta_layer.run
        let moe_y = moe(&moe_xs, &tasks, Some(&shared))?;
        let mut ref_post_hs = hs_v[..n].to_vec();
        for t in 0..n {
            for (stream, &g) in ref_post_hs[t].chunks_exact_mut(2048).zip(&inj_v[t]) {
                for (v, &y) in stream.iter_mut().zip(&moe_y[t]) {
                    *v += g * y;
                }
            }
        }
        let ref_post_refs: Vec<&[f32]> = ref_post_hs.iter().map(Vec::as_slice).collect();
        let mut ref_state = FloatBuffer::from_slice(&init_state)?;
        let ref_delta = delta_layer.run(
            &ref_post_refs,
            pmoe_metal::DeltaUpdate::new(&mut ref_state, &mut staged),
            &routers,
            None,
        )?;

        let mut chained_state = FloatBuffer::from_slice(&init_state)?;
        let mut chained_tape = pmoe_metal::DeltaTape::full();
        let chained_delta = moe_and_delta(
            &moe_xs,
            &tasks,
            Some(&shared),
            &inj,
            &hs,
            &delta_layer,
            pmoe_metal::DeltaUpdate::new(&mut chained_state, &mut staged),
            &routers,
            true,
            Some(&mut chained_tape),
        )?;
        let mut restored = init_state.clone();
        let (state, hist) = restored.split_at_mut(32 * 128 * 128);
        chained_tape.apply(state, hist, n);
        assert!(
            restored
                .iter()
                .zip(&*chained_state)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "chained replay diverged n={n}"
        );
        let chained_post = chained_delta.post_moe_hs.as_ref().unwrap();
        for t in 0..n {
            assert_close(
                &format!("moe_delta post_hs n={n} t={t}"),
                &ref_post_hs[t],
                &chained_post[t],
                1e-5,
                0.999999,
            );
            assert_close(
                &format!("moe_delta hs n={n} t={t}"),
                &ref_delta.hs[t],
                &chained_delta.hs[t],
                1e-4,
                0.999999,
            );
            assert_close(
                &format!("moe_delta ffn_mixed n={n} t={t}"),
                &ref_delta.ffn_mixed[t],
                &chained_delta.ffn_mixed[t],
                1e-4,
                0.999999,
            );
            assert_close(
                &format!("moe_delta router0 n={n} t={t}"),
                &ref_delta.projected[0][t],
                &chained_delta.projected[0][t],
                1e-4,
                0.999999,
            );
        }
        assert_close(
            &format!("moe_delta state n={n}"),
            &ref_state,
            &chained_state,
            1e-4,
            0.999999,
        );

        // 1b) The next layer reuses the quantized FFN input and residual left
        // resident by the previous chained command. Compare it with a full
        // CPU upload of the same activations (single-token handoff).
        if n == 1 {
            let next_xs: Vec<&[f32]> = chained_delta.ffn_mixed.iter().map(Vec::as_slice).collect();
            let next_inj: Vec<&[f32]> =
                chained_delta.ffn_inject.iter().map(Vec::as_slice).collect();
            let next_hs: Vec<&[f32]> = chained_delta.hs.iter().map(Vec::as_slice).collect();
            let mut state_cached = FloatBuffer::from_slice(&chained_state)?;
            let cached = pmoe_metal::moe_and_delta_cached(
                &next_xs,
                &tasks,
                Some(&shared),
                &next_inj,
                &next_hs,
                &delta_layer,
                pmoe_metal::DeltaUpdate::new(&mut state_cached, &mut staged),
                &routers,
                false,
                None,
                pmoe_metal::Carry {
                    residual: true,
                    ffn: true,
                },
            )?;
            let mut state_plain = FloatBuffer::from_slice(&chained_state)?;
            let plain = moe_and_delta(
                &next_xs,
                &tasks,
                Some(&shared),
                &next_inj,
                &next_hs,
                &delta_layer,
                pmoe_metal::DeltaUpdate::new(&mut state_plain, &mut staged),
                &routers,
                false,
                None,
            )?;
            for t in 0..n {
                assert_close(
                    "resident delta hs",
                    &plain.hs[t],
                    &cached.hs[t],
                    1e-4,
                    0.999999,
                );
                assert_close(
                    "resident delta ffn",
                    &plain.ffn_mixed[t],
                    &cached.ffn_mixed[t],
                    1e-4,
                    0.999999,
                );
                assert_close(
                    "resident delta router",
                    &plain.projected[0][t],
                    &cached.projected[0][t],
                    1e-4,
                    0.999999,
                );
            }
            assert_close(
                "resident delta state",
                &state_plain,
                &state_cached,
                1e-4,
                0.999999,
            );
        }

        // 2) Reference: moe -> residual -> attn_mix.project (QSA)
        let ref_qsa = attn_mix.project(&ref_post_refs, None, &qsa_projs)?;
        let chained_qsa = moe_and_mixer(
            &moe_xs,
            &tasks,
            Some(&shared),
            &inj,
            &hs,
            &attn_mix,
            &qsa_projs,
            false,
        )?;
        let chained_qsa_hs = chained_qsa.residual.as_ref().unwrap();
        for t in 0..n {
            assert_close(
                &format!("moe_mixer hs n={n} t={t}"),
                &ref_post_hs[t],
                &chained_qsa_hs[t],
                1e-5,
                0.999999,
            );
            assert_close(
                &format!("moe_mixer mixed n={n} t={t}"),
                &ref_qsa.mixed[t],
                &chained_qsa.mixed[t],
                1e-4,
                0.999999,
            );
            for p in 0..qsa_projs.len() {
                assert_close(
                    &format!("moe_mixer proj {p} n={n} t={t}"),
                    &ref_qsa.projected[p][t],
                    &chained_qsa.projected[p][t],
                    1e-4,
                    0.999999,
                );
            }
        }
        if n == 1 {
            let qsa_hs: Vec<&[f32]> = chained_qsa_hs.iter().map(Vec::as_slice).collect();
            let carried = attn_mix.project_cached(
                &qsa_hs,
                None,
                &qsa_projs,
                false,
                pmoe_metal::Carry {
                    residual: true,
                    ffn: false,
                },
            )?;
            assert_close(
                "resident mixer mixed",
                &chained_qsa.mixed[0],
                &carried.mixed[0],
                1e-5,
                0.999999,
            );
            for p in 0..qsa_projs.len() {
                assert_close(
                    &format!("resident mixer proj {p}"),
                    &chained_qsa.projected[p][0],
                    &carried.projected[p][0],
                    1e-5,
                    0.999999,
                );
            }
        }

        // Timing comparison: 2 separate cmds (moe + delta) vs 1 chained cmd (moe_and_delta)
        let mut samples = [Vec::new(), Vec::new()];
        for round in 0..10 {
            for mode in [round % 2, 1 - round % 2] {
                let start = std::time::Instant::now();
                if mode == 0 {
                    let y = moe(&moe_xs, &tasks, Some(&shared))?;
                    let mut tmp = hs_v[..n].to_vec();
                    for t in 0..n {
                        for (stream, &g) in tmp[t].chunks_exact_mut(2048).zip(&inj_v[t]) {
                            for (v, &yv) in stream.iter_mut().zip(&y[t]) {
                                *v += g * yv;
                            }
                        }
                    }
                    let tr: Vec<&[f32]> = tmp.iter().map(Vec::as_slice).collect();
                    std::hint::black_box(delta_layer.run(
                        &tr,
                        pmoe_metal::DeltaUpdate::new(&mut ref_state, &mut staged),
                        &routers,
                        None,
                    )?);
                } else {
                    std::hint::black_box(moe_and_delta(
                        &moe_xs,
                        &tasks,
                        Some(&shared),
                        &inj,
                        &hs,
                        &delta_layer,
                        pmoe_metal::DeltaUpdate::new(&mut chained_state, &mut staged),
                        &routers,
                        true,
                        None,
                    )?);
                }
                if round > 0 {
                    samples[mode].push(start.elapsed().as_micros());
                }
            }
        }
        for s in &mut samples {
            s.sort_unstable();
        }
        eprintln!(
            "MoE+Delta n={n} median_us separate_2cmd={} chained_1cmd={}",
            samples[0][4], samples[1][4]
        );
    }
    Ok(())
}

#[test]
fn sparse_q4_matches_ordered_cpu_attention() -> Result<()> {
    use pmoe_metal::{SparseQuery, sparse_attention};
    activate()?;
    let mut seed = 93627u32;
    let mut rand = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as f32 / 8388608. - 1.
    };
    let mut kv = vec![[0u8; 576]; 2051];
    for (i, row) in kv.iter_mut().enumerate() {
        let scale = if i % 17 == 3 { 6. } else { 1. };
        let floats: Vec<_> = (0..1024).map(|_| scale * rand()).collect();
        pmoe_quant::encode_q4(&floats, row)?;
    }
    let q: Vec<Vec<f32>> = (0..64)
        .map(|h| (0..256).map(|_| rand() * (h % 4) as f32).collect())
        .collect();
    let make = |t: usize, n: usize| SparseQuery {
        heads: std::array::from_fn(|h| q[t * 16 + h].as_slice()),
        rows: (0..n)
            .map(|i| kv[(i * 131 + t * 101) % kv.len()].as_slice())
            .collect(),
    };
    for lengths in [
        &[1, 31, 32, 33][..],
        &[63, 64, 65][..],
        &[511, 512][..],
        &[1024][..],
        &[2048][..],
        &[2051, 2049, 1023, 3][..],
    ] {
        let batch: Vec<_> = lengths
            .iter()
            .enumerate()
            .map(|(t, &n)| make(t, n))
            .collect();
        let mut us = Vec::new();
        let mut result = Vec::new();
        for _ in 0..7 {
            let start = std::time::Instant::now();
            result = sparse_attention(&batch)?;
            us.push(start.elapsed().as_micros());
        }
        us.sort_unstable();
        let mut max_error = 0f32;
        for (b, actual) in batch.iter().zip(&result) {
            for (h, head) in b.heads.iter().enumerate() {
                let input = Input::new(Kind::Q4_0, head);
                let mut peak = f32::NEG_INFINITY;
                let mut mass = 0.;
                let mut expected = [0f32; 256];
                let mut v = [0f32; 256];
                for row in &b.rows {
                    let off = 144 * (h / 8);
                    let score = input.dot(&row[off..off + 144]) / 16.;
                    if score > peak {
                        let factor = (peak - score).exp();
                        for x in &mut expected {
                            *x *= factor;
                        }
                        mass *= factor;
                        peak = score;
                    }
                    let prob = (score - peak).exp();
                    mass += prob;
                    Kind::Q4_0.decode(&row[288 + off..432 + off], &mut v)?;
                    for (x, y) in expected.iter_mut().zip(v) {
                        *x += prob * y;
                    }
                }
                for (x, &a) in expected.iter_mut().zip(&actual[h * 256..h * 256 + 256]) {
                    *x *= mass.recip();
                    max_error = max_error.max((*x - a).abs());
                    assert!(
                        a.is_finite() && (a - *x).abs() <= 0.00003f32 * x.abs().max(1.),
                        "sparse {lengths:?} h={h} got={a} expected={x}"
                    );
                }
            }
        }
        eprintln!(
            "sparse Q4 visible={lengths:?} median_us={} max_abs_error={max_error:.8}",
            us[3]
        );
    }
    for n in [0, 2052] {
        assert!(sparse_attention(&[make(0, n)]).is_err());
    }
    let mut bad = make(0, 4);
    bad.rows[1] = &kv[0][..575];
    assert!(sparse_attention(&[bad]).is_err());
    Ok(())
}
