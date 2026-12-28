use super::*;
use anyhow::Context;
use pmoe_quant::Input;
use std::{ffi::c_void, ptr::NonNull, sync::OnceLock};

#[repr(C)]
struct RawJob {
    handle: *mut c_void,
    offset: u32,
    kind: u32,
    rows: u32,
    cols: u32,
    stride: u32,
    q: *const i8,
    d: *const f32,
    result: *mut f32,
}
unsafe extern "C" {
    fn pm_gpu_init(grids: *const i8, len: usize) -> bool;
    fn pm_gpu_alloc(cap: usize, ptr: *mut *mut u8) -> *mut c_void;
    fn pm_gpu_free(handle: *mut c_void);
    fn pm_gpu_batch(jobs: *const RawJob, count: usize, time: *mut u64) -> bool;
}
static READY: OnceLock<bool> = OnceLock::new();
pub fn activate() -> Result<()> {
    let ok = READY.get_or_init(|| {
        let grids = pmoe_quant::grids();
        // SAFETY: init synchronously copies the table into its own MTLBuffer.
        unsafe { pm_gpu_init(grids.as_ptr(), grids.len()) }
    });
    ensure!(*ok, "Metal unavailable or shader library could not load");
    Ok(())
}
pub fn active() -> bool {
    READY.get().copied().unwrap_or(false)
}
pub(super) struct Shared {
    handle: NonNull<c_void>,
    ptr: NonNull<u8>,
    pub(super) capacity: usize,
}
// SAFETY: Shared owns one retained shared-storage MTLBuffer. Only &mut
// provides CPU write access. GPU jobs synchronously borrow read-only buffers.
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}
impl Shared {
    pub(super) fn new(capacity: usize) -> Result<Self> {
        let mut p = std::ptr::null_mut();
        // SAFETY: out parameter is valid, pm_gpu_alloc returns a retained
        // buffer and a pointer valid until pm_gpu_free.
        let handle = NonNull::new(unsafe { pm_gpu_alloc(capacity, &mut p) })
            .context("Metal allocation failed")?;
        Ok(Self {
            handle,
            ptr: NonNull::new(p).context("no shared CPU mapping")?,
            capacity,
        })
    }
    pub(super) fn slice(&self, len: usize) -> &[u8] {
        assert!(len <= self.capacity);
        // SAFETY: mapping lifetime and bounds follow this borrow.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), len) }
    }
    pub(super) fn slice_mut(&mut self, len: usize) -> &mut [u8] {
        assert!(len <= self.capacity);
        // SAFETY: the exclusive borrow precludes outstanding CPU or GPU readers.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), len) }
    }
}
impl Drop for Shared {
    fn drop(&mut self) {
        // SAFETY: the last owner releases the retained handle exactly once.
        unsafe { pm_gpu_free(self.handle.as_ptr()) }
    }
}
pub(super) fn dispatch(jobs: &[Job<'_>]) -> Result<Vec<Vec<f32>>> {
    // A token fans out to eight experts and both gate/up projections.
    // Only reuse identical live slices with the same quantization kind.
    let mut inputs = Vec::with_capacity(jobs.len());
    let mut unique: Vec<&Job<'_>> = Vec::new();
    let indices: Vec<_> = jobs
        .iter()
        .map(|j| {
            if let Some(i) = unique
                .iter()
                .position(|a| a.kind == j.kind && std::ptr::eq(a.x, j.x))
            {
                return i;
            }
            let i = inputs.len();
            unique.push(j);
            inputs.push(Input::new(j.kind, j.x));
            i
        })
        .collect();
    let mut result: Vec<_> = jobs.iter().map(|j| vec![0.; j.rows]).collect();
    let raw: Vec<_> = jobs
        .iter()
        .zip(indices)
        .zip(&mut result)
        .map(|((j, a), r)| -> Result<_> {
            let Allocation::Shared(buf) = &j.buffer.inner else {
                anyhow::bail!("matrix created before Metal activation")
            };
            let (q, d) = inputs[a].quantized();
            Ok(RawJob {
                handle: buf.handle.as_ptr(),
                offset: j.offset.try_into()?,
                kind: j.kind as u32,
                rows: j.rows.try_into()?,
                cols: j.x.len().try_into()?,
                stride: j.kind.bytes(j.x.len())?.try_into()?,
                q: q.as_ptr(),
                d: d.as_ptr(),
                result: r.as_mut_ptr(),
            })
        })
        .collect::<Result<_>>()?;
    let mut ns = 0;
    // SAFETY: descriptors and all borrowed buffers outlive the synchronous
    // call. Each result allocation has exactly rows floats and no aliases.
    ensure!(
        unsafe { pm_gpu_batch(raw.as_ptr(), raw.len(), &mut ns) },
        "Metal command failed"
    );
    GPU_NS.fetch_add(ns, Ordering::Relaxed);
    Ok(result)
}
