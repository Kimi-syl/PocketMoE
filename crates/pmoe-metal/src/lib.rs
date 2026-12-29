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
            | Kind::IQ2XXS
            | Kind::IQ2XS
            | Kind::IQ2S
    )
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
    ensure!(
        active() && !xs.is_empty() && xs.len() <= 8 && !tasks.is_empty() && tasks.len() <= 64,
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
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    {
        measured(|| apple::dispatch_moe(xs, tasks, shared))
    }
    #[cfg(not(all(feature = "metal", target_vendor = "apple")))]
    {
        let _ = (xs, tasks, shared);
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
    ensure!(
        active()
            && !xs.is_empty()
            && xs.len() <= 8
            && gamma.len() == 8192 * 4
            && down_kind == Kind::Q8_0
            && (down_rows == 256 || down_rows == 260)
            && matches!(up_kind, Kind::Q8_0 | Kind::Q4K | Kind::Q5K),
        "invalid Metal mixer dispatch"
    );
    for x in xs {
        ensure!(x.len() == 8192, "mixer input must be 8192 floats");
    }
    ensure!(
        down_kind.bytes(8192)? * down_rows <= down_buf.len()
            && up_kind.bytes(256)? * 8192 <= up_buf.len(),
        "mixer matrix outside buffer"
    );
    if let Some((buf, rows)) = r0 {
        ensure!(
            rows > 0 && rows * 2048 * 4 <= buf.len(),
            "r0 outside buffer"
        );
    }
    if let Some((buf, rows)) = r1 {
        ensure!(
            r0.is_some() && rows > 0 && rows * 2048 * 4 <= buf.len(),
            "r1 outside buffer"
        );
    }
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    {
        measured(|| {
            apple::dispatch_mixer_route(
                gamma, down_buf, down_kind, down_rows, up_buf, up_kind, r0, r1, xs,
            )
        })
    }
    #[cfg(not(all(feature = "metal", target_vendor = "apple")))]
    {
        let _ = (
            gamma, down_buf, down_kind, down_rows, up_buf, up_kind, r0, r1, xs,
        );
        anyhow::bail!("no Metal device")
    }
}
