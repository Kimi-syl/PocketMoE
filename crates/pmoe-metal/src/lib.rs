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
pub fn supported(k: Kind) -> bool {
    matches!(
        k,
        Kind::Q8_0 | Kind::Q4K | Kind::Q5K | Kind::IQ1M | Kind::IQ2XXS | Kind::IQ2XS | Kind::IQ2S
    )
}
pub fn batch(jobs: &[Job<'_>]) -> Result<Vec<Vec<f32>>> {
    ensure!(
        active() && !jobs.is_empty() && jobs.len() <= 128,
        "invalid Metal dispatch"
    );
    for j in jobs {
        ensure!(
            supported(j.kind) && j.rows > 0 && !j.x.is_empty() && j.x.len() <= 10240,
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
        let r = apple::dispatch(jobs);
        if r.is_err() {
            FAILURES.fetch_add(1, Ordering::Relaxed);
        }
        r
    }
    #[cfg(not(all(feature = "metal", target_vendor = "apple")))]
    anyhow::bail!("no Metal device")
}
