//! Select 512 complete four-token pools. GPU sums only eliminate candidates
//! outside a conservative error interval. Resolve the boundary in CPU order.
use super::SELECT_POOLS;
use pmoe_metal::PoolQuery;
use pmoe_quant::Kind;
use rayon::prelude::*;

pub(super) fn score(k: &[f32; 128], query: &PoolQuery) -> f32 {
    let mut sums = [0f64; 4];
    for (&v, qs) in k.iter().zip(query) {
        for h in 0..4 {
            sums[h] += (v * qs[h]) as f64;
        }
    }
    sums.into_iter().map(|v| (v as f32).max(0.)).sum()
}

fn decode(key: &[u8; 72]) -> [f32; 128] {
    let mut x = [0.; 128];
    Kind::Q4_0.decode(key, &mut x).unwrap();
    x
}

/// Use the lower position on an exact tie. Return chronologically ordered
/// pools so the online attention accumulation sees the original traversal.
pub(super) fn rank(scores: &[f32]) -> Vec<usize> {
    let mut picked: Vec<_> = (0..scores.len()).collect();
    if picked.len() > SELECT_POOLS {
        picked.select_nth_unstable_by(SELECT_POOLS, |&a, &b| {
            scores[b].total_cmp(&scores[a]).then(a.cmp(&b))
        });
        picked.truncate(SELECT_POOLS);
    }
    picked.sort_unstable();
    picked
}

fn cpu(keys: &[[u8; 72]], q: &PoolQuery) -> Vec<usize> {
    rank(
        &keys
            .par_iter()
            .map(|k| score(&decode(k), q))
            .collect::<Vec<_>>(),
    )
}

// Each product is followed by at most 3 lane adds, 31 SIMD adds, ReLU
// and 3 head adds. 2^-15 times the L1 magnitude comfortably covers both
// rounding paths, including fused products and the magnitude's own rounding.
// A floor covers subnormal FP32 terms. The half key is expanded exactly.
fn margin(mag: f32) -> f64 {
    f64::from(mag) / 32768. + 1e-30
}

fn refine(bounds: &[[f32; 2]], exact: impl Fn(usize) -> f32) -> Option<Vec<usize>> {
    if bounds.len() <= SELECT_POOLS {
        return Some((0..bounds.len()).collect());
    }
    let mut norm = 0.0f32;
    for &[value, mag] in bounds {
        if !value.is_finite() || !mag.is_finite() || value < 0. || mag < 0. {
            return None;
        }
        norm = norm.max(mag);
    }
    let mut order: Vec<_> = (0..bounds.len()).collect();
    let pivot = *order
        .select_nth_unstable_by(SELECT_POOLS - 1, |&a, &b| {
            bounds[b][0].total_cmp(&bounds[a][0])
        })
        .1;
    let cutoff = f64::from(bounds[pivot][0]);
    // The true 512th score can move by at most max(error). Compare that
    // interval to each candidate's own error interval before excluding it.
    let outer = margin(norm);
    let mut keep = Vec::with_capacity(SELECT_POOLS);
    let mut uncertain = Vec::new();
    for (i, &[value, mag]) in bounds.iter().enumerate() {
        let diff = f64::from(value) - cutoff;
        let band = outer + margin(mag);
        if diff > band {
            keep.push(i);
        } else if diff >= -band {
            uncertain.push(i);
            // Degenerate inputs with a broad tie such as all zeros are
            // faster to rank in parallel using the full CPU path.
            if uncertain.len() > 1024 {
                return None;
            }
        }
    }
    let n = SELECT_POOLS.checked_sub(keep.len())?;
    if n > uncertain.len() {
        return None;
    }
    if n > 0 && n < uncertain.len() {
        let mut close: Vec<_> = uncertain.into_iter().map(|i| (i, exact(i))).collect();
        close.select_nth_unstable_by(n, |a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        keep.extend(close[..n].iter().map(|v| v.0));
    } else if n > 0 {
        keep.extend(uncertain);
    }
    keep.sort_unstable();
    Some(keep)
}

pub(super) fn select(
    keys: &[[u8; 72]],
    queries: &[PoolQuery],
    counts: &[u32],
    gpu: bool,
) -> Vec<Vec<usize>> {
    let estimates = gpu
        .then(|| pmoe_metal::pool_scores(keys, queries, counts).ok())
        .flatten();
    queries
        .iter()
        .zip(counts)
        .enumerate()
        .map(|(t, (q, &count))| {
            let prefix = &keys[..count as usize];
            if let Some(values) = &estimates {
                let start = t * keys.len();
                if let Some(picked) = refine(&values[start..start + prefix.len()], |i| {
                    score(&decode(&prefix[i]), q)
                }) {
                    return picked;
                }
            }
            cpu(prefix, q)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn borderline_ties_match_full_stable_ranking() {
        let mut seed = 543u32;
        for n in [513, 515, 725, 2048, 24576] {
            for scale in [0.00025f32, 0.25, 2.0, 300.0] {
                let mut random = || {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed >> 8) as f32 / 16777216.
                };
                let mut exact: Vec<_> =
                    (0..n).map(|_| (random() * 2000.).floor() * scale).collect();
                // Force repeated scores and flipped approximate ties.
                let threshold = exact[rank(&exact)[0]];
                for v in &mut exact[..n.min(32)] {
                    *v = threshold;
                }
                let approx: Vec<_> = exact
                    .iter()
                    .map(|&v| {
                        let mag = v + random() * scale * 2000.;
                        [
                            (v + (2. * random() - 1.) * margin(mag) as f32 * 0.99).max(0.),
                            mag,
                        ]
                    })
                    .collect();
                let mut reference = crate::math::top(&exact, SELECT_POOLS);
                reference.sort_unstable();
                assert_eq!(rank(&exact), reference);
                assert_eq!(refine(&approx, |i| exact[i]).unwrap(), reference);
            }
        }
        let mut flat = vec![[0.; 2]; 2048];
        assert!(refine(&flat, |_| unreachable!()).is_none());
        flat[0][0] = f32::NAN;
        assert!(refine(&flat, |_| unreachable!()).is_none());
        assert_eq!(
            refine(&flat[1..769], |_| 0.).unwrap(),
            (0..512).collect::<Vec<_>>()
        );
    }

    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    #[test]
    #[ignore = "requires Apple Metal"]
    fn compare_sparse_attention_pool_scoring() -> anyhow::Result<()> {
        crate::enable_metal()?;
        let mut seed = 81349u32;
        let mut sample = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / 8388608. - 1.
        };
        let mut keys = vec![[0u8; 72]; 24576];
        for (i, key) in keys.iter_mut().enumerate() {
            let scale = if i % 17 == 0 { 0.000008 } else { 1. };
            let v = std::array::from_fn::<_, 128, _>(|_| sample() * scale);
            pmoe_quant::encode_q4(&v, key)?;
        }
        // Duplicate groups across the ordering boundary.
        for i in (1..keys.len()).step_by(3) {
            keys[i] = keys[i - 1];
        }
        let all: Vec<PoolQuery> = (0..8)
            .map(|_| std::array::from_fn(|_| std::array::from_fn(|_| sample())))
            .collect();
        for span in [1024, 4096, 12288, 24576] {
            let rows = &keys[..span];
            for n in [1, 4, 8] {
                let counts: Vec<u32> = (0..n).map(|i| (span - (n - 1 - i) / 4) as u32).collect();
                let q = &all[..n];
                let gpu = pmoe_metal::pool_scores(rows, q, &counts)?;
                let oracle = select(rows, q, &counts, false);
                let mut close = 0;
                for (t, scores) in gpu.chunks_exact(span).enumerate() {
                    let count = counts[t] as usize;
                    assert!(scores[count..].iter().all(|v| *v == [0., 0.]));
                    let mut exact = Vec::with_capacity(count);
                    for (key, &[value, mag]) in rows.iter().zip(scores).take(count) {
                        let v = score(&decode(key), &q[t]);
                        let err = f64::from((v - value).abs());
                        assert!(
                            err <= margin(mag),
                            "pool error {err} at span {span}, mag {mag}"
                        );
                        exact.push(v);
                    }
                    let reads = std::cell::Cell::new(0);
                    let kept = refine(&scores[..count], |i| {
                        reads.set(reads.get() + 1);
                        exact[i]
                    })
                    .unwrap();
                    close += reads.get();
                    assert_eq!(kept, oracle[t]);
                }
                let mut times = [Vec::new(), Vec::new()];
                for trial in 0..7 {
                    for mode in [trial % 2, 1 - trial % 2] {
                        let start = std::time::Instant::now();
                        let picked = select(rows, q, &counts, mode == 1);
                        if trial > 1 {
                            times[mode].push(start.elapsed().as_micros());
                        }
                        assert_eq!(picked, oracle);
                    }
                }
                for t in &mut times {
                    t.sort_unstable();
                }
                eprintln!(
                    "pool scan n={n} keys={span} median_us cpu={} metal={} refined={close}",
                    times[0][2], times[1][2]
                );
            }
        }
        Ok(())
    }
}
