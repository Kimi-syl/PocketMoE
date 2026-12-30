//! A Metal buffer maps directly into the same bytes filled by positional I/O.
//! Metal execution is opt-in. A default Windows build needs no Apple SDK.
use anyhow::{Result, ensure};
use pmoe_quant::Kind;
use std::{
    ops::{Deref, DerefMut},
    sync::atomic::{AtomicU64, Ordering},
};
static GPU_NS: AtomicU64 = AtomicU64::new(0);
static FAILURES: AtomicU64 = AtomicU64::new(0);
static COMMANDS: AtomicU64 = AtomicU64::new(0);
static WALL_NS: AtomicU64 = AtomicU64::new(0);
static LAST_ERROR: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());
static PAUSED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Hide GPU execution while the app is in the background. Keep the shared
/// allocations live and CPU-readable so foregrounding needs no reload.
pub fn set_background(background: bool) {
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    {
        unsafe extern "C" {
            fn pm_gpu_background(background: bool);
        }
        // SAFETY: the native gate takes no borrowed memory and synchronizes
        // with the final command commit even if encoding has already started.
        unsafe { pm_gpu_background(background) };
    }
    PAUSED.store(background, Ordering::Release);
}
pub fn can_dispatch() -> bool {
    active() && !PAUSED.load(Ordering::Acquire)
}

#[derive(Default, Clone, Copy, Debug)]
pub struct Counters {
    pub commands: u64,
    pub failures: u64,
    pub wall_ns: u64,
    pub gpu_ns: u64,
}
impl Counters {
    pub fn read() -> Self {
        Self {
            commands: COMMANDS.load(Ordering::Relaxed),
            failures: failures(),
            wall_ns: WALL_NS.load(Ordering::Relaxed),
            gpu_ns: gpu_ns(),
        }
    }
    pub fn since(self, start: Self) -> Self {
        Self {
            commands: self.commands.saturating_sub(start.commands),
            failures: self.failures.saturating_sub(start.failures),
            wall_ns: self.wall_ns.saturating_sub(start.wall_ns),
            gpu_ns: self.gpu_ns.saturating_sub(start.gpu_ns),
        }
    }
}
pub fn last_error() -> String {
    LAST_ERROR.lock().unwrap_or_else(|e| e.into_inner()).clone()
}
#[cfg(all(feature = "metal", target_vendor = "apple"))]
fn measured<T>(op: impl FnOnce() -> Result<T>) -> Result<T> {
    ensure!(can_dispatch(), "Metal suspended in background");
    let start = std::time::Instant::now();
    let result = op();
    WALL_NS.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
    COMMANDS.fetch_add(1, Ordering::Relaxed);
    if let Err(e) = &result {
        *LAST_ERROR.lock().unwrap_or_else(|e| e.into_inner()) = format!("{e:#}");
        FAILURES.fetch_add(1, Ordering::Relaxed);
    }
    result
}
pub fn gpu_ns() -> u64 {
    GPU_NS.load(Ordering::Relaxed)
}
pub fn failures() -> u64 {
    FAILURES.load(Ordering::Relaxed)
}
#[cfg(all(feature = "metal", target_vendor = "apple"))]
mod apple;
#[cfg(all(feature = "metal", target_vendor = "apple"))]
pub use apple::{activate, active};
#[cfg(not(all(feature = "metal", target_vendor = "apple")))]
pub fn activate() -> Result<()> {
    anyhow::bail!("Metal requires the Apple build with --features metal")
}
#[cfg(not(all(feature = "metal", target_vendor = "apple")))]
pub fn active() -> bool {
    false
}

pub struct Buffer {
    inner: Allocation,
    len: usize,
}
enum Allocation {
    Host(Vec<u8>),
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    Shared(apple::Shared),
}
impl Buffer {
    pub fn new(capacity: usize) -> Result<Self> {
        ensure!(capacity > 0 && capacity <= 1 << 30, "invalid buffer length");
        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        if active() {
            return Ok(Self {
                inner: Allocation::Shared(apple::Shared::new(capacity)?),
                len: capacity,
            });
        }
        Ok(Self {
            inner: Allocation::Host(vec![0; capacity]),
            len: capacity,
        })
    }
    pub fn resize(&mut self, n: usize) {
        assert!(n <= self.capacity());
        self.len = n;
    }
    pub fn capacity(&self) -> usize {
        match &self.inner {
            Allocation::Host(v) => v.len(),
            #[cfg(all(feature = "metal", target_vendor = "apple"))]
            Allocation::Shared(v) => v.capacity,
        }
    }
}
impl Deref for Buffer {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match &self.inner {
            Allocation::Host(v) => &v[..self.len],
            #[cfg(all(feature = "metal", target_vendor = "apple"))]
            Allocation::Shared(v) => v.slice(self.len),
        }
    }
}
impl DerefMut for Buffer {
    fn deref_mut(&mut self) -> &mut [u8] {
        match &mut self.inner {
            Allocation::Host(v) => &mut v[..self.len],
            #[cfg(all(feature = "metal", target_vendor = "apple"))]
            Allocation::Shared(v) => v.slice_mut(self.len),
        }
    }
}

/// Zero-copy FP32 buffer backed by a page-aligned shared MTLBuffer when Metal
/// is active, or a regular Vec<f32> on CPU-only builds.
pub struct FloatBuffer {
    inner: FloatAllocation,
    len: usize,
}
enum FloatAllocation {
    Host(Vec<f32>),
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    Shared(apple::Shared),
}
impl FloatBuffer {
    pub fn zeros(len: usize) -> Result<Self> {
        ensure!(len > 0 && len <= (1 << 28), "invalid float buffer length");
        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        if active() {
            let shared = apple::Shared::new(len * 4)?;
            let mut buf = Self {
                inner: FloatAllocation::Shared(shared),
                len,
            };
            buf.fill(0.0);
            return Ok(buf);
        }
        Ok(Self {
            inner: FloatAllocation::Host(vec![0.0; len]),
            len,
        })
    }
    pub fn from_slice(src: &[f32]) -> Result<Self> {
        let mut buf = Self::zeros(src.len())?;
        buf.copy_from_slice(src);
        Ok(buf)
    }
    pub fn is_shared(&self) -> bool {
        match &self.inner {
            FloatAllocation::Host(_) => false,
            #[cfg(all(feature = "metal", target_vendor = "apple"))]
            FloatAllocation::Shared(_) => true,
        }
    }
}
impl Clone for FloatBuffer {
    fn clone(&self) -> Self {
        Self::from_slice(self).unwrap_or_else(|_| Self {
            inner: FloatAllocation::Host(self.to_vec()),
            len: self.len,
        })
    }
}
impl Deref for FloatBuffer {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        match &self.inner {
            FloatAllocation::Host(v) => &v[..self.len],
            #[cfg(all(feature = "metal", target_vendor = "apple"))]
            FloatAllocation::Shared(v) => v.f32_slice(self.len),
        }
    }
}
impl DerefMut for FloatBuffer {
    fn deref_mut(&mut self) -> &mut [f32] {
        match &mut self.inner {
            FloatAllocation::Host(v) => &mut v[..self.len],
            #[cfg(all(feature = "metal", target_vendor = "apple"))]
            FloatAllocation::Shared(v) => v.f32_slice_mut(self.len),
        }
    }
}
pub struct Job<'a> {
    pub buffer: &'a Buffer,
    pub offset: usize,
    pub rows: usize,
    pub kind: Kind,
    pub x: &'a [f32],
}
pub struct MoeExpertTask<'a> {
    pub buffer: &'a Buffer,
    pub gate_offset: usize,
    pub up_offset: usize,
    pub down_offset: usize,
    pub gate_kind: Kind,
    pub up_kind: Kind,
    pub down_kind: Kind,
    pub token: usize,
    /// Router order within this token. Matrix dispatch may group tasks by
    /// expert, but floating-point reduction must not depend on that grouping.
    pub rank: usize,
    pub weight: f32,
}
pub struct MoeSharedSpec<'a> {
    pub gate_buf: &'a Buffer,
    pub up_buf: &'a Buffer,
    pub down_buf: &'a Buffer,
    pub gate_kind: Kind,
    pub up_kind: Kind,
    pub down_kind: Kind,
    pub alphas: &'a [f32],
}
pub fn supported(k: Kind) -> bool {
    matches!(
        k,
        Kind::F32
            | Kind::BF16
            | Kind::Q8_0
            | Kind::Q4K
            | Kind::Q5K
            | Kind::IQ1M
            | Kind::IQ1S
            | Kind::IQ2XXS
            | Kind::IQ2XS
            | Kind::IQ2S
    )
}
/// Transposed 128-wide query for the four Qwen4 indexer heads.
pub type PoolQuery = [[f32; 4]; 128];
/// Return provisional scores and sums of absolute products. The caller
/// resolves near-cutoff candidates with the ordered CPU calculation. Outputs
/// are token-major on the largest span, with zeroes beyond each causal limit.
pub fn pool_scores(
    keys: &[[u8; 72]],
    queries: &[PoolQuery],
    counts: &[u32],
) -> Result<Vec<[f32; 2]>> {
    ensure!(
        can_dispatch()
            && (1..=24576).contains(&keys.len())
            && (1..=8).contains(&queries.len())
            && counts.len() == queries.len()
            && counts.iter().all(|&n| n > 0 && n as usize <= keys.len()),
        "invalid indexer batch"
    );
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    {
        measured(|| apple::dispatch_pool_scores(keys, queries, counts))
    }
    #[cfg(not(all(feature = "metal", target_vendor = "apple")))]
    anyhow::bail!("no Metal device")
}
/// One token's 16 normalized query heads and ordered visible KV rows.
/// A row contains two Q4_0 key heads followed by two Q4_0 value heads.
pub struct SparseQuery<'a> {
    pub heads: [&'a [f32]; 16],
    pub rows: Vec<&'a [u8]>,
}
pub fn sparse_attention(batch: &[SparseQuery<'_>]) -> Result<Vec<Vec<f32>>> {
    ensure!(
        (1..=4).contains(&batch.len()),
        "sparse batch must have 1..=4 tokens"
    );
    for item in batch {
        ensure!(
            item.heads.iter().all(|h| h.len() == 256)
                && (1..=2051).contains(&item.rows.len())
                && item.rows.iter().all(|r| r.len() == 576),
            "invalid sparse query or visible rows"
        );
    }
    ensure!(can_dispatch(), "Metal unavailable for sparse attention");
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    return measured(|| apple::dispatch_sparse(batch));
    #[cfg(not(all(feature = "metal", target_vendor = "apple")))]
    anyhow::bail!("no Metal device")
}

pub fn batch(jobs: &[Job<'_>]) -> Result<Vec<Vec<f32>>> {
    ensure!(
        active() && !jobs.is_empty() && jobs.len() <= 128,
        "invalid Metal dispatch"
    );
    for j in jobs {
        ensure!(
            supported(j.kind)
                && j.rows > 0
                && j.offset.is_multiple_of(match j.kind {
                    Kind::F32 => 16,
                    Kind::BF16 => 8,
                    Kind::Q4K | Kind::Q5K => 4,
                    _ => 2,
                })
                && !j.x.is_empty()
                && j.x.len() <= 10240
                && (!matches!(j.kind, Kind::F32 | Kind::BF16) || j.x.len().is_multiple_of(4)),
            "unsupported Metal matrix"
        );
        let bytes = j
            .kind
            .bytes(j.x.len())?
            .checked_mul(j.rows)
            .ok_or_else(|| anyhow::anyhow!("matrix overflow"))?;
        ensure!(
            j.offset
                .checked_add(bytes)
                .is_some_and(|n| n <= j.buffer.len()),
            "matrix outside buffer"
        );
    }
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    {
        measured(|| apple::dispatch(jobs))
    }
    #[cfg(not(all(feature = "metal", target_vendor = "apple")))]
    anyhow::bail!("no Metal device")
}

/// Fused on-GPU MoE execution: gate+up -> SwiGLU+quant -> down -> weighted sum
/// across routed experts (and optional shared expert) in one Metal command buffer.
pub fn moe(
    xs: &[&[f32]],
    tasks: &[MoeExpertTask<'_>],
    shared: Option<&MoeSharedSpec<'_>>,
) -> Result<Vec<Vec<f32>>> {
    // The tier-2 indirect kernel needs more work per row on the Apple runner.
    // Use the specialized pipelines by default and keep grouping for A/B tests.
    moe_with_grouping(xs, tasks, shared, false)
}

/// Validate MoE arguments shared across standalone and cross-layer chained dispatches.
fn validate_moe(
    xs: &[&[f32]],
    tasks: &[MoeExpertTask<'_>],
    shared: Option<&MoeSharedSpec<'_>>,
) -> Result<()> {
    ensure!(
        can_dispatch() && !xs.is_empty() && xs.len() <= 8 && !tasks.is_empty() && tasks.len() <= 64,
        "invalid Metal MoE dispatch"
    );
    for x in xs {
        ensure!(x.len() == 2048, "MoE input must be 2048 floats");
    }
    let routed_gate_kind = tasks[0].gate_kind;
    let routed_down_kind = tasks[0].down_kind;
    for t in tasks {
        ensure!(
            t.token < xs.len()
                && [t.gate_offset, t.up_offset, t.down_offset]
                    .iter()
                    .all(|n| n.is_multiple_of(4))
                && supported(t.gate_kind)
                && supported(t.up_kind)
                && supported(t.down_kind)
                && t.gate_kind.block().0 >= 32
                && t.down_kind.block().0 >= 32
                && t.gate_kind.block().0 == routed_gate_kind.block().0
                && t.up_kind.block().0 == routed_gate_kind.block().0
                && (t.down_kind == Kind::Q8_0) == (routed_down_kind == Kind::Q8_0),
            "unsupported Metal MoE expert format"
        );
        let gb = t.gate_kind.bytes(2048)? * 512;
        let ub = t.up_kind.bytes(2048)? * 512;
        let db = t.down_kind.bytes(512)? * 2048;
        ensure!(
            t.gate_offset
                .checked_add(gb)
                .is_some_and(|n| n <= t.buffer.len())
                && t.up_offset
                    .checked_add(ub)
                    .is_some_and(|n| n <= t.buffer.len())
                && t.down_offset
                    .checked_add(db)
                    .is_some_and(|n| n <= t.buffer.len()),
            "MoE expert slice outside buffer"
        );
    }
    if let Some(sh) = shared {
        ensure!(
            sh.alphas.len() == xs.len()
                && supported(sh.gate_kind)
                && supported(sh.up_kind)
                && supported(sh.down_kind)
                && sh.gate_kind.block().0 >= 32
                && sh.down_kind.block().0 >= 32
                && sh.gate_kind.block().0 == sh.up_kind.block().0,
            "unsupported Metal shared expert format"
        );
        ensure!(
            sh.gate_kind.bytes(2048)? * 512 <= sh.gate_buf.len()
                && sh.up_kind.bytes(2048)? * 512 <= sh.up_buf.len()
                && sh.down_kind.bytes(512)? * 2048 <= sh.down_buf.len(),
            "shared expert slice outside buffer"
        );
    }
    Ok(())
}

/// Explicitly select tier-2 grouping for parity and timing comparisons.
pub fn moe_with_grouping(
    xs: &[&[f32]],
    tasks: &[MoeExpertTask<'_>],
    shared: Option<&MoeSharedSpec<'_>>,
    grouped: bool,
) -> Result<Vec<Vec<f32>>> {
    validate_moe(xs, tasks, shared)?;
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    {
        measured(|| apple::dispatch_moe(xs, tasks, shared, grouped))
    }
    #[cfg(not(all(feature = "metal", target_vendor = "apple")))]
    {
        let _ = (xs, tasks, shared, grouped);
        anyhow::bail!("no Metal device")
    }
}

/// Fused on-GPU hyper-connection mixer: 4x RMSNorm + Q8_0 quant -> down ->
/// silu(*0.25) + quant -> up -> weighted sigmoid combine in one command buffer.
pub fn mixer(
    gamma: &Buffer,
    down_buf: &Buffer,
    down_kind: Kind,
    down_rows: usize,
    up_buf: &Buffer,
    up_kind: Kind,
    xs: &[&[f32]],
) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>)> {
    let (mixed, inject, _, _) = mixer_with_routers(
        gamma, down_buf, down_kind, down_rows, up_buf, up_kind, None, None, xs,
    )?;
    Ok((mixed, inject))
}

/// Fused mixer + up to two optional F32 router projections (current + next layer)
/// reading the combined 2048-dim output directly on GPU in one command buffer.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn mixer_with_routers(
    gamma: &Buffer,
    down_buf: &Buffer,
    down_kind: Kind,
    down_rows: usize,
    up_buf: &Buffer,
    up_kind: Kind,
    r0: Option<(&Buffer, usize)>,
    r1: Option<(&Buffer, usize)>,
    xs: &[&[f32]],
) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<Vec<f32>>)> {
    ensure!(r0.is_some() || r1.is_none(), "missing first router");
    let projections: Vec<_> = [r0, r1]
        .into_iter()
        .flatten()
        .map(|(buffer, rows)| Projection {
            buffer,
            rows,
            kind: Kind::F32,
        })
        .collect();
    let mix = Mixer {
        gamma,
        down_buf,
        down_kind,
        down_rows,
        up_buf,
        up_kind,
    };
    let result = mix.project(xs, None, &projections)?;
    let mut outputs = result.projected.into_iter();
    Ok((
        result.mixed,
        result.inject,
        outputs.next().unwrap_or_default(),
        outputs.next().unwrap_or_default(),
    ))
}

/// Activations already resident in the backend scratch arena from the
/// immediately preceding successful chained command. `residual` reuses the
/// 8-stream residual in place; `ffn` reuses its quantized MoE input and is
/// available for single-token decode. Callers keep passing CPU inputs for
/// fallback and validation; the backend skips re-uploading them.
#[derive(Clone, Copy, Debug, Default)]
pub struct Carry {
    pub residual: bool,
    pub ffn: bool,
}
impl Carry {
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    pub(crate) fn bits(self) -> u32 {
        u32::from(self.residual) | (u32::from(self.ffn) << 1)
    }
}

/// One 2048-column projection from the mixed representation.
#[derive(Clone, Copy)]
pub struct Projection<'a> {
    pub buffer: &'a Buffer,
    pub kind: Kind,
    pub rows: usize,
}

/// Optional attention output projection (4096 -> 2048) followed by residual
/// injection into four streams. Caller-owned state is unchanged on failure.
pub struct Blend<'a> {
    pub weight: &'a Buffer,
    pub kind: Kind,
    pub inputs: &'a [&'a [f32]],
    pub inject: &'a [&'a [f32]],
}

pub struct Mixer<'a> {
    pub gamma: &'a Buffer,
    pub down_buf: &'a Buffer,
    pub down_kind: Kind,
    pub down_rows: usize,
    pub up_buf: &'a Buffer,
    pub up_kind: Kind,
}
pub struct MixResult {
    pub mixed: Vec<Vec<f32>>,
    pub inject: Vec<Vec<f32>>,
    pub projected: Vec<Vec<Vec<f32>>>,
    pub residual: Option<Vec<Vec<f32>>>,
}

impl Mixer<'_> {
    /// One device submission for optional attention output, residual, mixer
    /// and up to five independent projections. All offsets are 256 B aligned.
    pub fn project(
        &self,
        xs: &[&[f32]],
        blend: Option<&Blend<'_>>,
        projections: &[Projection<'_>],
    ) -> Result<MixResult> {
        self.project_cached(xs, blend, projections, false, Carry::default())
    }
    /// `cache_ffn` keeps the quantized FFN input resident for the next MoE.
    pub fn project_cached(
        &self,
        xs: &[&[f32]],
        blend: Option<&Blend<'_>>,
        projections: &[Projection<'_>],
        cache_ffn: bool,
        carry: Carry,
    ) -> Result<MixResult> {
        ensure!(
            can_dispatch()
                && !carry.ffn
                && !xs.is_empty()
                && xs.len() <= 8
                && xs.iter().all(|x| x.len() == 8192)
                && self.gamma.len() == 8192 * 4
                && self.down_kind == Kind::Q8_0
                && matches!(self.down_rows, 256 | 260)
                && matches!(self.up_kind, Kind::Q8_0 | Kind::Q4K | Kind::Q5K)
                && self.down_kind.bytes(8192)? * self.down_rows <= self.down_buf.len()
                && self.up_kind.bytes(256)? * 8192 <= self.up_buf.len(),
            "invalid Metal mixer dispatch"
        );
        if let Some(b) = blend {
            ensure!(
                matches!(b.kind, Kind::Q4K | Kind::Q5K)
                    && b.weight.len() >= b.kind.bytes(4096)? * 2048
                    && b.inputs.len() == xs.len()
                    && b.inject.len() == xs.len()
                    && b.inputs.iter().all(|x| x.len() == 4096)
                    && b.inject.iter().all(|x| x.len() == 4),
                "invalid mixer residual"
            );
        }
        ensure!(projections.len() <= 5, "too many mixer projections");
        let mut bytes = xs.len() * 2048 * 4 + 256;
        for p in projections {
            ensure!(
                matches!(
                    p.kind,
                    Kind::F32 | Kind::BF16 | Kind::Q8_0 | Kind::Q4K | Kind::Q5K
                ) && (1..=248320).contains(&p.rows)
                    && p.rows * p.kind.bytes(2048)? <= p.buffer.len(),
                "invalid mixer projection"
            );
            bytes += (xs.len() * p.rows * 4).next_multiple_of(256);
        }
        ensure!(
            bytes <= 8 * 1024 * 1024,
            "mixer output exceeds scratch space"
        );
        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        {
            measured(|| apple::dispatch_mixer(self, xs, blend, projections, cache_ffn, carry))
        }
        #[cfg(not(all(feature = "metal", target_vendor = "apple")))]
        {
            let _ = (cache_ffn, carry);
            anyhow::bail!("no Metal device")
        }
    }
}

/// Static DFlash2 draft block weights and CPU-side norms/convolution bases.
/// Every matrix is Q8_0 (2048-wide attention, 6144-wide FFN).
pub struct DraftBlock<'a> {
    pub gamma_attn: &'a [f32],
    pub gamma_ffn: &'a [f32],
    pub gamma_q: &'a [f32],
    pub gamma_k: &'a [f32],
    pub base_attn: &'a [f32],
    pub base_ffn: &'a [f32],
    pub attn_proj: &'a Buffer,
    pub q: &'a Buffer,
    pub k: &'a Buffer,
    pub v: &'a Buffer,
    pub out: &'a Buffer,
    pub ffn_proj: &'a Buffer,
    pub gate: &'a Buffer,
    pub up: &'a Buffer,
    pub down: &'a Buffer,
}

/// Run one complete DFlash2 draft block, including causal sliding-window
/// attention over flat `[K(256), V(256)]` context pairs, in one Metal command.
/// `h` is modified only after the command completes.
pub fn draft_block(
    block: &DraftBlock<'_>,
    h: &mut [f32],
    tokens: usize,
    pos: usize,
    context: &[f32],
) -> Result<()> {
    ensure!(
        can_dispatch()
            && (1..=8).contains(&tokens)
            && h.len() == tokens * 2048
            && block.gamma_attn.len() == 2048
            && block.gamma_ffn.len() == 2048
            && block.gamma_q.len() == 128
            && block.gamma_k.len() == 128
            && block.base_attn.len() == 8192
            && block.base_ffn.len() == 8192
            && context.len().is_multiple_of(512)
            && context.len() <= 2048 * 512,
        "invalid Metal DFlash2 draft block dispatch"
    );
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    {
        measured(|| apple::dispatch_draft_block(block, h, tokens, pos, context))
    }
    #[cfg(not(all(feature = "metal", target_vendor = "apple")))]
    {
        let _ = (block, h, tokens, pos, context);
        anyhow::bail!("no Metal device")
    }
}

/// Fused DeltaNet layer specification: executes attn_mix -> [qkvz, ba] ->
/// One DeltaNet layer's FP32 matrix followed by three raw convolution rows.
pub const DELTA_FLOATS: usize = 32 * 128 * 128 + 3 * 8192;

/// Both buffers must stay alive until the command has completed. A GPU error
/// can occur after any kernel. The old state is read only and CPU recovery
/// can safely reuse it. Publication is a pointer swap, never a 2 MiB copy.
pub struct DeltaUpdate<'a> {
    live: &'a mut FloatBuffer,
    staged: &'a mut FloatBuffer,
}
impl<'a> DeltaUpdate<'a> {
    pub fn new(live: &'a mut FloatBuffer, staged: &'a mut FloatBuffer) -> Self {
        Self { live, staged }
    }

    #[cfg(any(test, all(feature = "metal", target_vendor = "apple")))]
    fn execute<T>(self, f: impl FnOnce(&FloatBuffer, &mut FloatBuffer) -> Result<T>) -> Result<T> {
        let result = f(self.live, self.staged)?;
        std::mem::swap(self.live, self.staged);
        Ok(result)
    }
}

#[cfg(test)]
#[test]
fn delta_failure_does_not_publish_partial_writes() -> Result<()> {
    let mut live = FloatBuffer::from_slice(&[2., 3., 7.])?;
    let mut scratch = FloatBuffer::zeros(3)?;
    let fail: Result<()> = DeltaUpdate::new(&mut live, &mut scratch).execute(|old, dst| {
        dst[0] = old[0] + 1.;
        dst[2] = 0.;
        anyhow::bail!("command failed after writing part of the state")
    });
    assert!(fail.is_err());
    assert_eq!(&*live, &[2., 3., 7.]);
    DeltaUpdate::new(&mut live, &mut scratch).execute(|old, dst| {
        for (d, s) in dst.iter_mut().zip(old.iter()) {
            *d = *s + 1.;
        }
        Ok(())
    })?;
    assert_eq!(&*live, &[3., 4., 8.]);
    assert_eq!(&*scratch, &[2., 3., 7.]);
    Ok(())
}

/// DeltaNet recurrent state step (conv1d + qk norm + 32x128x128 recurrence +
/// RMSNorm/SiLU gate) -> ssm_out -> residual -> ffn_mix -> routers in ONE
/// Metal command buffer without CPU readbacks or intermediate waits.
pub struct DeltaLayer<'a> {
    pub attn_mix: Mixer<'a>,
    pub qkvz: Projection<'a>,
    pub ba: Projection<'a>,
    pub params: &'a FloatBuffer,
    pub ssm_out: &'a Buffer,
    pub ssm_out_kind: Kind,
    pub ffn_mix: Mixer<'a>,
}

/// For each draft position, retain the original convolution input, the
/// normalized key, row innovations and head decays. These are the *actual*
/// operands used on Metal. Recomputing sigmoid/softplus or the SIMD reductions
/// on CPU can change the next token after a rejection.
const TAPE_ROW: usize = 8192 + 2048 + 4096 + 32;

#[derive(Default)]
pub struct DeltaTape {
    data: Option<FloatBuffer>,
    valid: usize,
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    include_final: bool,
}
impl DeltaTape {
    /// Also record the final row, for comparing a full replay to live state.
    /// Normal verification can only reject before that row.
    pub fn full() -> Self {
        Self {
            #[cfg(all(feature = "metal", target_vendor = "apple"))]
            include_final: true,
            ..Self::default()
        }
    }
    pub fn clear(&mut self) {
        self.valid = 0;
    }
    pub fn recorded(&self) -> usize {
        self.valid
    }
    fn row(&self, t: usize) -> &[f32] {
        assert!(t < self.valid);
        &self.data.as_ref().unwrap()[t * TAPE_ROW..(t + 1) * TAPE_ROW]
    }
    pub fn input(&self, t: usize) -> &[f32] {
        &self.row(t)[..8192]
    }
    /// Restore an accepted prefix from the state preceding the batch. Keep
    /// each row hot while applying consecutive updates, in the shader's order.
    pub fn apply(&self, state: &mut [f32], hist: &mut [f32], count: usize) {
        assert!(count <= self.valid && state.len() == 32 * 128 * 128 && hist.len() == 3 * 8192);
        if count == 0 {
            return;
        }
        let keep = 3usize.saturating_sub(count);
        if keep > 0 {
            hist.copy_within(count * 8192.., 0);
        }
        for (i, t) in (count.saturating_sub(3)..count).enumerate() {
            hist[(i + keep) * 8192..(i + keep + 1) * 8192].copy_from_slice(self.input(t));
        }
        let steps = &self.data.as_ref().unwrap()[..count * TAPE_ROW];
        for (h, head) in state.chunks_exact_mut(128 * 128).enumerate() {
            for step in steps.chunks_exact(TAPE_ROW) {
                let at = 8192 + (h % 16) * 128;
                let key = &step[at..at + 128];
                let start = 10240 + h * 128;
                let decay = step[14336 + h];
                for (row, &d) in head.chunks_exact_mut(128).zip(&step[start..start + 128]) {
                    for (r, &k) in row.iter_mut().zip(key) {
                        *r = d.mul_add(k, *r * decay);
                    }
                }
            }
        }
    }
}

#[test]
fn delta_tape_preserves_prefix_order_and_convolution_history() -> Result<()> {
    let mut entries = FloatBuffer::zeros(TAPE_ROW * 7)?;
    for t in 0..7 {
        let step = &mut entries[t * TAPE_ROW..(t + 1) * TAPE_ROW];
        step[..8192].fill(10. + t as f32);
        for (i, k) in step[8192..10240].iter_mut().enumerate() {
            *k = (t + i + 1) as f32 * 0.0001;
        }
        for (i, d) in step[10240..14336].iter_mut().enumerate() {
            *d = (t + i) as f32 * 0.01;
        }
        for (i, decay) in step[14336..].iter_mut().enumerate() {
            *decay = (1. + (i + t) as f32) * 0.01;
        }
    }
    let tape = DeltaTape {
        data: Some(entries),
        valid: 7,
        ..Default::default()
    };
    let mut expected = vec![0.5f32; 32 * 128 * 128];
    let original: Vec<f32> = (1..=3)
        .flat_map(|v| std::iter::repeat_n(v as f32, 8192))
        .collect();
    let mut history = original.clone();
    for count in 0..=7 {
        if count > 0 {
            let t = count - 1;
            for (idx, v) in expected.iter_mut().enumerate() {
                let h = idx / (128 * 128);
                let decay = (1. + (h + t) as f32) * 0.01;
                let k = (t + (h % 16) * 128 + idx % 128 + 1) as f32 * 0.0001;
                let d = (t + idx / 128) as f32 * 0.01;
                *v = d.mul_add(k, *v * decay);
            }
            history.rotate_left(8192);
            history[16384..].fill(10. + t as f32);
        }
        let mut live = vec![0.5; expected.len()];
        let mut hist = original.clone();
        tape.apply(&mut live, &mut hist, count);
        assert_eq!(live, expected);
        assert_eq!(hist, history);
    }
    Ok(())
}

pub struct DeltaLayerResult {
    pub hs: Vec<Vec<f32>>,
    pub post_moe_hs: Option<Vec<Vec<f32>>>,
    pub ffn_mixed: Vec<Vec<f32>>,
    pub ffn_inject: Vec<Vec<f32>>,
    pub projected: Vec<Vec<Vec<f32>>>,
}

impl DeltaLayer<'_> {
    fn validate(
        &self,
        xs: &[&[f32]],
        state: &DeltaUpdate<'_>,
        projections: &[Projection<'_>],
    ) -> Result<()> {
        ensure!(
            can_dispatch()
                && !xs.is_empty()
                && xs.len() <= 8
                && xs.iter().all(|x| x.len() == 8192)
                && state.live.is_shared()
                && state.staged.is_shared()
                && self.params.is_shared()
                && self.params.len() == 32960
                && state.live.len() == DELTA_FLOATS
                && state.staged.len() == DELTA_FLOATS
                && self.attn_mix.gamma.len() == 8192 * 4
                && self.attn_mix.down_kind == Kind::Q8_0
                && self.attn_mix.down_rows == 260
                && matches!(self.attn_mix.up_kind, Kind::Q8_0 | Kind::Q4K | Kind::Q5K)
                && self.attn_mix.down_kind.bytes(8192)? * 260 <= self.attn_mix.down_buf.len()
                && self.attn_mix.up_kind.bytes(256)? * 8192 <= self.attn_mix.up_buf.len()
                && self.ffn_mix.gamma.len() == 8192 * 4
                && self.ffn_mix.down_kind == Kind::Q8_0
                && self.ffn_mix.down_rows == 260
                && matches!(self.ffn_mix.up_kind, Kind::Q8_0 | Kind::Q4K | Kind::Q5K)
                && self.ffn_mix.down_kind.bytes(8192)? * 260 <= self.ffn_mix.down_buf.len()
                && self.ffn_mix.up_kind.bytes(256)? * 8192 <= self.ffn_mix.up_buf.len()
                && self.qkvz.rows == 12288
                && matches!(self.qkvz.kind, Kind::Q8_0 | Kind::Q4K | Kind::Q5K)
                && self.qkvz.kind.bytes(2048)? * 12288 <= self.qkvz.buffer.len()
                && self.ba.rows == 64
                && matches!(
                    self.ba.kind,
                    Kind::F32 | Kind::BF16 | Kind::Q8_0 | Kind::Q4K | Kind::Q5K
                )
                && self.ba.kind.bytes(2048)? * 64 <= self.ba.buffer.len()
                && matches!(self.ssm_out_kind, Kind::Q4K | Kind::Q5K)
                && self.ssm_out.len() >= self.ssm_out_kind.bytes(4096)? * 2048
                && projections.len() <= 3,
            "invalid Metal DeltaLayer dispatch"
        );
        for p in projections {
            ensure!(
                matches!(
                    p.kind,
                    Kind::F32 | Kind::BF16 | Kind::Q8_0 | Kind::Q4K | Kind::Q5K
                ) && (1..=2048).contains(&p.rows)
                    && p.rows * p.kind.bytes(2048)? <= p.buffer.len(),
                "invalid DeltaLayer projection"
            );
        }
        Ok(())
    }

    pub fn run(
        &self,
        xs: &[&[f32]],
        state: DeltaUpdate<'_>,
        projections: &[Projection<'_>],
        replay: Option<&mut DeltaTape>,
    ) -> Result<DeltaLayerResult> {
        self.run_cached(xs, state, projections, replay, Carry::default())
    }
    /// Reuse a residual left resident by the immediately preceding command.
    pub fn run_cached(
        &self,
        xs: &[&[f32]],
        state: DeltaUpdate<'_>,
        projections: &[Projection<'_>],
        replay: Option<&mut DeltaTape>,
        carry: Carry,
    ) -> Result<DeltaLayerResult> {
        self.validate(xs, &state, projections)?;
        ensure!(!carry.ffn, "invalid Metal DeltaLayer carry");
        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        {
            state.execute(|live, staged| {
                measured(|| {
                    apple::dispatch_delta_layer(self, xs, live, staged, projections, replay, carry)
                })
            })
        }
        #[cfg(not(all(feature = "metal", target_vendor = "apple")))]
        {
            let _ = (xs, state, projections, replay, carry);
            anyhow::bail!("no Metal device")
        }
    }
}

/// Chain layer[i].moe + residual into hs + layer[i+1].delta_layer in ONE Metal command buffer.
#[allow(clippy::too_many_arguments)]
pub fn moe_and_delta(
    moe_xs: &[&[f32]],
    tasks: &[MoeExpertTask<'_>],
    shared: Option<&MoeSharedSpec<'_>>,
    ffn_inject: &[&[f32]],
    hs: &[&[f32]],
    next_delta: &DeltaLayer<'_>,
    state: DeltaUpdate<'_>,
    projections: &[Projection<'_>],
    save_post_hs: bool,
    replay: Option<&mut DeltaTape>,
) -> Result<DeltaLayerResult> {
    moe_and_delta_cached(
        moe_xs,
        tasks,
        shared,
        ffn_inject,
        hs,
        next_delta,
        state,
        projections,
        save_post_hs,
        replay,
        Carry::default(),
    )
}
/// Chained MoE + DeltaNet with reusable resident residual / quantized FFN input.
#[allow(clippy::too_many_arguments)]
pub fn moe_and_delta_cached(
    moe_xs: &[&[f32]],
    tasks: &[MoeExpertTask<'_>],
    shared: Option<&MoeSharedSpec<'_>>,
    ffn_inject: &[&[f32]],
    hs: &[&[f32]],
    next_delta: &DeltaLayer<'_>,
    state: DeltaUpdate<'_>,
    projections: &[Projection<'_>],
    save_post_hs: bool,
    replay: Option<&mut DeltaTape>,
    carry: Carry,
) -> Result<DeltaLayerResult> {
    validate_moe(moe_xs, tasks, shared)?;
    ensure!(
        hs.len() == moe_xs.len()
            && ffn_inject.len() == moe_xs.len()
            && ffn_inject.iter().all(|g| g.len() == 4),
        "invalid Metal moe_and_delta inputs"
    );
    next_delta.validate(hs, &state, projections)?;
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    {
        state.execute(|live, staged| {
            measured(|| {
                apple::dispatch_moe_and_delta(
                    moe_xs,
                    tasks,
                    shared,
                    ffn_inject,
                    hs,
                    next_delta,
                    live,
                    staged,
                    projections,
                    save_post_hs,
                    replay,
                    carry,
                )
            })
        })
    }
    #[cfg(not(all(feature = "metal", target_vendor = "apple")))]
    {
        let _ = (
            moe_xs,
            tasks,
            shared,
            ffn_inject,
            hs,
            next_delta,
            state,
            projections,
            save_post_hs,
            replay,
            carry,
        );
        anyhow::bail!("no Metal device")
    }
}

/// Chain layer[i].moe + residual into hs + layer[i+1].mixer + projections in ONE Metal command buffer.
#[allow(clippy::too_many_arguments)]
pub fn moe_and_mixer(
    moe_xs: &[&[f32]],
    tasks: &[MoeExpertTask<'_>],
    shared: Option<&MoeSharedSpec<'_>>,
    ffn_inject: &[&[f32]],
    hs: &[&[f32]],
    next_mix: &Mixer<'_>,
    projections: &[Projection<'_>],
    save_post_hs: bool,
) -> Result<MixResult> {
    moe_and_mixer_cached(
        moe_xs,
        tasks,
        shared,
        ffn_inject,
        hs,
        next_mix,
        projections,
        save_post_hs,
        Carry::default(),
    )
}
/// Chained MoE + attention-input mixer with a reusable resident residual.
#[allow(clippy::too_many_arguments)]
pub fn moe_and_mixer_cached(
    moe_xs: &[&[f32]],
    tasks: &[MoeExpertTask<'_>],
    shared: Option<&MoeSharedSpec<'_>>,
    ffn_inject: &[&[f32]],
    hs: &[&[f32]],
    next_mix: &Mixer<'_>,
    projections: &[Projection<'_>],
    save_post_hs: bool,
    carry: Carry,
) -> Result<MixResult> {
    validate_moe(moe_xs, tasks, shared)?;
    ensure!(
        hs.len() == moe_xs.len()
            && hs.iter().all(|x| x.len() == 8192)
            && ffn_inject.len() == moe_xs.len()
            && ffn_inject.iter().all(|g| g.len() == 4)
            && next_mix.gamma.len() == 8192 * 4
            && next_mix.down_kind == Kind::Q8_0
            && matches!(next_mix.down_rows, 256 | 260)
            && matches!(next_mix.up_kind, Kind::Q8_0 | Kind::Q4K | Kind::Q5K)
            && next_mix.down_kind.bytes(8192)? * next_mix.down_rows <= next_mix.down_buf.len()
            && next_mix.up_kind.bytes(256)? * 8192 <= next_mix.up_buf.len()
            && projections.len() <= 5,
        "invalid Metal moe_and_mixer dispatch"
    );
    let mut bytes = hs.len() * 2048 * 4 + 256;
    for p in projections {
        ensure!(
            matches!(
                p.kind,
                Kind::F32 | Kind::BF16 | Kind::Q8_0 | Kind::Q4K | Kind::Q5K
            ) && (1..=248320).contains(&p.rows)
                && p.rows * p.kind.bytes(2048)? <= p.buffer.len(),
            "invalid moe_and_mixer projection"
        );
        bytes += (hs.len() * p.rows * 4).next_multiple_of(256);
    }
    ensure!(
        bytes <= 8 * 1024 * 1024,
        "moe_and_mixer output exceeds scratch space"
    );
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    {
        measured(|| {
            apple::dispatch_moe_and_mixer(
                moe_xs,
                tasks,
                shared,
                ffn_inject,
                hs,
                next_mix,
                projections,
                save_post_hs,
                carry,
            )
        })
    }
    #[cfg(not(all(feature = "metal", target_vendor = "apple")))]
    {
        let _ = (
            moe_xs,
            tasks,
            shared,
            ffn_inject,
            hs,
            next_mix,
            projections,
            save_post_hs,
            carry,
        );
        anyhow::bail!("no Metal device")
    }
}
