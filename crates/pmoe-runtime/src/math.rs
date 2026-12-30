use anyhow::{Result, ensure};
use pmoe_format::{Archive, Tensor};
use pmoe_quant::Input;
use rayon::prelude::*;

pub struct Matrix {
    pub shape: Tensor,
    pub data: pmoe_metal::Buffer,
}
pub fn projection(t: &Tensor, data: &[u8], x: &[f32]) -> Vec<f32> {
    assert_eq!(t.dims[0], x.len());
    assert_eq!(t.plane_size(), data.len());
    project_rows(t.kind, t.row_size(), data, x)
}

pub fn project_rows(kind: pmoe_quant::Kind, stride: usize, data: &[u8], x: &[f32]) -> Vec<f32> {
    let input = Input::new(kind, x);
    if data.len() / stride < 64 {
        data.chunks_exact(stride)
            .map(|row| input.dot(row))
            .collect()
    } else {
        data.par_chunks_exact(stride)
            .with_min_len(32)
            .map(|row| input.dot(row))
            .collect()
    }
}
impl Matrix {
    pub fn projection(&self) -> pmoe_metal::Projection<'_> {
        debug_assert_eq!(self.shape.dims[0], 2048);
        pmoe_metal::Projection {
            buffer: &self.data,
            kind: self.shape.kind,
            rows: self.shape.rows(),
        }
    }
    pub fn load(a: &Archive, name: &str, cols: usize, rows: usize) -> Result<Self> {
        let shape = a.tensor(name)?.clone();
        ensure!(
            shape.dims[0] == cols && shape.rows() == rows && shape.planes() == 1,
            "wrong shape for {name}: {:?}",
            shape.dims
        );
        let mut data = pmoe_metal::Buffer::new(shape.bytes)?;
        pmoe_format::read_at(&a.file, shape.offset, &mut data)?;
        Ok(Self { shape, data })
    }
    pub fn mv(&self, x: &[f32]) -> Vec<f32> {
        if pmoe_metal::can_dispatch()
            && pmoe_metal::supported(self.shape.kind)
            && self.shape.rows() >= 256
        {
            let job = pmoe_metal::Job {
                buffer: &self.data,
                kind: self.shape.kind,
                offset: 0,
                rows: self.shape.rows(),
                x,
            };
            if let Ok(mut v) = pmoe_metal::batch(&[job]) {
                return v.remove(0);
            }
        }
        projection(&self.shape, &self.data, x)
    }
    /// Encode independent projections in matrix-major order so adjacent
    /// tokens can reuse weights and the caller waits for one command buffer.
    pub fn group<const N: usize>(matrices: [&Self; N], xs: &[&[f32]]) -> [Vec<Vec<f32>>; N] {
        if pmoe_metal::can_dispatch()
            && !xs.is_empty()
            && xs.len() <= 8
            && N * xs.len() <= 128
            && matrices.iter().all(|m| {
                pmoe_metal::supported(m.shape.kind)
                    && m.shape.dims[0] <= 10240
                    && (!matches!(m.shape.kind, pmoe_quant::Kind::F32 | pmoe_quant::Kind::BF16)
                        || m.shape.dims[0].is_multiple_of(4))
            })
        {
            let total_out: usize = matrices
                .iter()
                .map(|m| m.shape.rows().saturating_mul(4).next_multiple_of(256))
                .sum::<usize>()
                .saturating_mul(xs.len());
            let total_act: usize = matrices
                .iter()
                .map(|m| {
                    let elem =
                        if matches!(m.shape.kind, pmoe_quant::Kind::F32 | pmoe_quant::Kind::BF16) {
                            4
                        } else {
                            1
                        };
                    m.shape.dims[0].saturating_mul(elem).next_multiple_of(256)
                })
                .sum::<usize>()
                .saturating_mul(xs.len());
            if total_out <= 8 * 1024 * 1024 && total_act <= 1024 * 1024 {
                let mut jobs = Vec::with_capacity(N * xs.len());
                for m in matrices {
                    for &x in xs {
                        jobs.push(pmoe_metal::Job {
                            buffer: &m.data,
                            kind: m.shape.kind,
                            offset: 0,
                            rows: m.shape.rows(),
                            x,
                        });
                    }
                }
                if let Ok(rows) = pmoe_metal::batch(&jobs) {
                    let mut rows = rows.into_iter();
                    return std::array::from_fn(|_| rows.by_ref().take(xs.len()).collect());
                }
            }
        }
        matrices.map(|m| m.mv_batch(xs))
    }
    pub fn many(&self, xs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        self.mv_batch(&xs.iter().map(Vec::as_slice).collect::<Vec<_>>())
    }
    pub fn mv_batch(&self, xs: &[&[f32]]) -> Vec<Vec<f32>> {
        if xs.is_empty() {
            return vec![];
        }
        if xs.len() == 1 {
            return vec![self.mv(xs[0])];
        }
        let rows = self.shape.rows();
        let out_bytes = rows.saturating_mul(4).next_multiple_of(256);
        if pmoe_metal::can_dispatch()
            && pmoe_metal::supported(self.shape.kind)
            && rows >= 256
            && xs.len() <= 16
            && out_bytes.saturating_mul(xs.len()) <= 8 * 1024 * 1024
        {
            let jobs: Vec<_> = xs
                .iter()
                .map(|x| pmoe_metal::Job {
                    buffer: &self.data,
                    kind: self.shape.kind,
                    offset: 0,
                    rows,
                    x,
                })
                .collect();
            if let Ok(v) = pmoe_metal::batch(&jobs) {
                return v;
            }
        }
        xs.iter()
            .map(|x| projection(&self.shape, &self.data, x))
            .collect()
    }
}
pub fn vector(a: &Archive, name: &str, n: usize) -> Result<Vec<f32>> {
    let t = a.tensor(name)?;
    ensure!(
        t.dims.iter().product::<usize>() == n,
        "wrong shape for {name}"
    );
    let mut dst = vec![0.; n];
    t.kind.decode(&a.load(name)?, &mut dst)?;
    Ok(dst)
}
pub fn dot(x: &[f32], y: &[f32]) -> f32 {
    assert_eq!(x.len(), y.len());
    let mut acc = [0f32; 4];
    let (xc, xr) = x.as_chunks::<4>();
    let (yc, yr) = y.as_chunks::<4>();
    for (a, b) in xc.iter().zip(yc) {
        acc[0] += a[0] * b[0];
        acc[1] += a[1] * b[1];
        acc[2] += a[2] * b[2];
        acc[3] += a[3] * b[3];
    }
    let mut sum = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    for (&a, &b) in xr.iter().zip(yr) {
        sum += a * b;
    }
    sum
}
pub fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}
pub fn silu(x: f32) -> f32 {
    x / (1. + (-x).exp())
}
pub fn norm(x: &mut [f32], w: &[f32]) {
    assert_eq!(x.len(), w.len());
    let mut acc = [0f32; 4];
    let (xc, xr) = x.as_chunks::<4>();
    for a in xc {
        acc[0] += a[0] * a[0];
        acc[1] += a[1] * a[1];
        acc[2] += a[2] * a[2];
        acc[3] += a[3] * a[3];
    }
    let mut sq = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    for &a in xr {
        sq += a * a;
    }
    let scale = (sq / x.len() as f32 + 1e-6).sqrt().recip();
    for (v, a) in x.iter_mut().zip(w) {
        *v = (*v * scale) * a;
    }
}
pub fn softmax(x: &mut [f32]) {
    let peak = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0f64;
    for val in &mut *x {
        *val = (*val - peak).exp();
        sum += *val as f64;
    }
    let scale = sum.recip() as f32;
    for val in x {
        *val *= scale;
    }
}
pub fn top(scores: &[f32], count: usize) -> Vec<usize> {
    let by_score = |&a: &usize, &b: &usize| scores[b].total_cmp(&scores[a]).then(a.cmp(&b));
    // Draft selection only needs 16 candidates and routing only 8 of 256.
    // A full permutation allocates per layer, between two GPU commands,
    // and adds random reads to what is otherwise a linear scan.
    if count == 0 {
        return Vec::new();
    }
    if count <= 16 && scores.len() > count * 4 {
        let mut best: Vec<_> = (0..count).collect();
        best.sort_unstable_by(by_score);
        let mut floor = scores[best[count - 1]];
        for (i, &v) in scores.iter().enumerate().skip(count) {
            // Earlier indices win ties, including duplicate infinities / NaNs.
            if v.total_cmp(&floor).is_gt() {
                let j = best.partition_point(|&id| !scores[id].total_cmp(&v).is_lt());
                best.copy_within(j..count - 1, j + 1);
                best[j] = i;
                floor = scores[best[count - 1]];
            }
        }
        return best;
    }
    let mut idx: Vec<_> = (0..scores.len()).collect();
    if count < idx.len() {
        idx.select_nth_unstable_by(count, by_score);
        idx.truncate(count);
    }
    idx.sort_unstable_by(by_score);
    idx
}
pub fn rotate(x: &mut [f32], pos: usize, dim: usize, base: f32) {
    let stride = dim / 2;
    let mut theta = pos as f32;
    let ratio = base.powf(-2. / dim as f32);
    for i in 0..stride {
        let (s, c) = theta.sin_cos();
        let (a, b) = (x[i], x[i + stride]);
        x[i] = a * c - b * s;
        x[i + stride] = a * s + b * c;
        theta *= ratio;
    }
}
pub fn hadamard(x: &mut [f32]) {
    let n = x.len();
    assert!(n.is_power_of_two() && n <= 256);
    let scale = (n as f32).sqrt().recip();
    for v in &mut *x {
        *v *= scale;
    }
    let mut size = 1;
    while size < n {
        for row in x.chunks_exact_mut(size * 2) {
            let (left, right) = row.split_at_mut(size);
            for (a, b) in left.iter_mut().zip(right) {
                (*a, *b) = (*a + *b, *a - *b);
            }
        }
        size *= 2;
    }
}
pub fn conv(x: &mut [f32], hist: &mut [f32], w: &[f32], dil: usize) {
    let n = x.len();
    assert_eq!(hist.len(), dil * 3 * n);
    for i in 0..n {
        let raw = x[i];
        let mut value = 0.;
        for j in 0..3 {
            value += hist[j * dil * n + i] * w[4 * i + j];
        }
        x[i] = silu(value + raw * w[4 * i + 3]);
        // Oldest sample has now been consumed. Rotate after replacing it.
        hist[i] = raw;
    }
    hist.rotate_left(n);
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn small_top_matches_full_ranking() {
        let mut seed = 12494u32;
        let random: Vec<_> = (0..9837)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                f32::from_bits(seed)
            })
            .collect();
        let ascending: Vec<_> = (0..4150).map(|v| (v / 4) as f32).collect();
        let mut uneven = vec![-0.; 4096];
        uneven[256..512].fill(0.);
        uneven[2999] = f32::INFINITY;
        // Router-sized input with heavy ties, plus NaN scores.
        let mut router: Vec<_> = (0..256).map(|i| ((i * 37) % 23) as f32).collect();
        router[3] = f32::NAN;
        router[200] = f32::NAN;
        for scores in [random, ascending, uneven, router] {
            let mut expected: Vec<_> = (0..scores.len()).collect();
            expected.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
            for count in [0, 1, 8, 15, 16, 17, 512] {
                assert_eq!(top(&scores, count), expected[..count.min(scores.len())]);
            }
        }
    }
    #[test]
    fn rotation_is_orthogonal() {
        let mut x: Vec<_> = (0..256).map(|i| (i % 29) as f32).collect();
        let expected = x.clone();
        hadamard(&mut x);
        hadamard(&mut x);
        assert_eq!(x, expected);
    }
    #[test]
    fn conv_tracks_history() {
        let mut hist = [0.; 9];
        for i in 1..=12 {
            let mut x = [i as f32];
            conv(&mut x, &mut hist, &[1., 0., 0., 0.], 3);
            assert_eq!(x[0], silu((i - 9).max(0) as f32));
        }
    }
}
