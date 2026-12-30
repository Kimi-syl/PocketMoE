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
#[repr(C)]
struct RawMoeTask {
    handle: *mut c_void,
    gate_offset: u32,
    up_offset: u32,
    down_offset: u32,
    gate_kind: u32,
    up_kind: u32,
    down_kind: u32,
    gate_stride: u32,
    up_stride: u32,
    down_stride: u32,
    token: u32,
    weight: f32,
    rank: u32,
}
#[repr(C)]
struct RawMoeShared {
    gate_handle: *mut c_void,
    up_handle: *mut c_void,
    down_handle: *mut c_void,
    gate_offset: u32,
    up_offset: u32,
    down_offset: u32,
    gate_kind: u32,
    up_kind: u32,
    down_kind: u32,
    gate_stride: u32,
    up_stride: u32,
    down_stride: u32,
}
#[repr(C)]
struct RawMoeTokenIn {
    routed_q: *const i8,
    routed_d: *const f32,
    routed_d_bytes: u32,
    shared_q: *const i8,
    shared_d: *const f32,
    shared_d_bytes: u32,
    shared_alpha: f32,
}
#[repr(C)]
struct RawProjection {
    handle: *mut c_void,
    kind: u32,
    rows: u32,
    stride: u32,
    result: *mut f32,
}
#[repr(C)]
struct RawBlend {
    handle: *mut c_void,
    kind: u32,
    stride: u32,
    inputs: *const f32,
    inject: *const f32,
}
#[repr(C)]
struct RawMixerSpec {
    gamma_handle: *mut c_void,
    down_handle: *mut c_void,
    down_kind: u32,
    down_rows: u32,
    down_stride: u32,
    up_handle: *mut c_void,
    up_kind: u32,
    up_stride: u32,
}
#[repr(C)]
struct RawDraftSpec {
    gamma_attn: *const f32,
    gamma_ffn: *const f32,
    gamma_q: *const f32,
    gamma_k: *const f32,
    base_attn: *const f32,
    base_ffn: *const f32,
    attn_proj: *mut c_void,
    q: *mut c_void,
    k: *mut c_void,
    v: *mut c_void,
    out: *mut c_void,
    ffn_proj: *mut c_void,
    gate: *mut c_void,
    up: *mut c_void,
    down: *mut c_void,
}
#[repr(C)]
struct RawDeltaSpec {
    attn_mix: RawMixerSpec,
    qkvz_handle: *mut c_void,
    qkvz_kind: u32,
    qkvz_stride: u32,
    ba_handle: *mut c_void,
    ba_kind: u32,
    ba_stride: u32,
    params_handle: *mut c_void,
    ssm_out_handle: *mut c_void,
    ssm_out_kind: u32,
    ssm_out_stride: u32,
    ffn_mix: RawMixerSpec,
}
unsafe extern "C" {
    fn pm_gpu_pools(
        keys: *const u8,
        span: usize,
        queries: *const f32,
        counts: *const u32,
        tokens: usize,
        output: *mut f32,
        ns: *mut u64,
    ) -> bool;
    fn pm_gpu_sparse(
        rows: *const *const u8,
        counts: *const u32,
        q: *const i8,
        d: *const f32,
        tokens: usize,
        result: *mut f32,
        ns: *mut u64,
    ) -> bool;
    fn pm_gpu_draft_block(
        spec: *const RawDraftSpec,
        h: *mut f32,
        tokens: usize,
        pos: usize,
        context: *const f32,
        ctx_count: usize,
        ns: *mut u64,
    ) -> bool;
    fn pm_gpu_error() -> *const std::ffi::c_char;
    fn pm_gpu_init(grids: *const i8, len: usize) -> bool;
    fn pm_gpu_alloc(cap: usize, ptr: *mut *mut u8) -> *mut c_void;
    fn pm_gpu_free(handle: *mut c_void);
    fn pm_gpu_batch(jobs: *const RawJob, count: usize, time: *mut u64) -> bool;
    fn pm_gpu_moe(
        in_cols: u32,
        hidden_rows: u32,
        out_rows: u32,
        tokens_in: *const RawMoeTokenIn,
        token_count: usize,
        tasks: *const RawMoeTask,
        task_count: usize,
        shared: *const RawMoeShared,
        grouped: bool,
        out: *mut f32,
        time: *mut u64,
    ) -> bool;
    fn pm_gpu_mixer(
        gamma_handle: *mut c_void,
        down_handle: *mut c_void,
        down_kind: u32,
        down_rows: u32,
        down_stride: u32,
        up_handle: *mut c_void,
        up_kind: u32,
        up_stride: u32,
        blend: *const RawBlend,
        projections: *const RawProjection,
        count: usize,
        x_in: *mut f32,
        token_count: usize,
        mixed_out: *mut f32,
        inject_out: *mut f32,
        cache_ffn: bool,
        carry: u32,
        time: *mut u64,
    ) -> bool;
    fn pm_gpu_delta_layer(
        spec: *const RawDeltaSpec,
        state_handle: *mut c_void,
        staged_handle: *mut c_void,
        projections: *const RawProjection,
        count: usize,
        x_in: *mut f32,
        token_count: usize,
        mixed_out: *mut f32,
        inject_out: *mut f32,
        tape: *mut c_void,
        replay_count: u32,
        carry: u32,
        time: *mut u64,
    ) -> bool;
    fn pm_gpu_moe_delta(
        tokens_in: *const RawMoeTokenIn,
        token_count: usize,
        tasks: *const RawMoeTask,
        task_count: usize,
        shared: *const RawMoeShared,
        ffn_inject: *const f32,
        next_spec: *const RawDeltaSpec,
        state_handle: *mut c_void,
        staged_handle: *mut c_void,
        projections: *const RawProjection,
        count: usize,
        x_in: *mut f32,
        post_hs_out: *mut f32,
        mixed_out: *mut f32,
        inject_out: *mut f32,
        tape: *mut c_void,
        replay_count: u32,
        carry: u32,
        time: *mut u64,
    ) -> bool;
    fn pm_gpu_moe_mixer(
        tokens_in: *const RawMoeTokenIn,
        token_count: usize,
        tasks: *const RawMoeTask,
        task_count: usize,
        shared: *const RawMoeShared,
        ffn_inject: *const f32,
        next_mix: *const RawMixerSpec,
        projections: *const RawProjection,
        count: usize,
        x_in: *mut f32,
        post_hs_out: *mut f32,
        mixed_out: *mut f32,
        inject_out: *mut f32,
        carry: u32,
        time: *mut u64,
    ) -> bool;
}
fn command_error() -> String {
    // SAFETY: the backend returns a NUL-terminated thread-local string. Copy
    // it before another command on this thread can change the diagnostic.
    unsafe { std::ffi::CStr::from_ptr(pm_gpu_error()) }
        .to_string_lossy()
        .into_owned()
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
    pub(super) fn f32_slice(&self, len: usize) -> &[f32] {
        assert!(len * 4 <= self.capacity);
        // SAFETY: Metal shared buffers are page-aligned (>= 4096 B).
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr().cast::<f32>(), len) }
    }
    pub(super) fn f32_slice_mut(&mut self, len: usize) -> &mut [f32] {
        assert!(len * 4 <= self.capacity);
        // SAFETY: Metal shared buffers are page-aligned and exclusively borrowed.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr().cast::<f32>(), len) }
    }
}
impl Drop for Shared {
    fn drop(&mut self) {
        // SAFETY: the last owner releases the retained handle exactly once.
        unsafe { pm_gpu_free(self.handle.as_ptr()) }
    }
}
fn shared_handle(buf: &Buffer) -> Result<*mut c_void> {
    let Allocation::Shared(shared) = &buf.inner else {
        anyhow::bail!("buffer created before Metal activation")
    };
    Ok(shared.handle.as_ptr())
}
fn float_handle(buf: &FloatBuffer) -> Result<*mut c_void> {
    let FloatAllocation::Shared(shared) = &buf.inner else {
        anyhow::bail!("float buffer created before Metal activation")
    };
    Ok(shared.handle.as_ptr())
}
pub(super) fn dispatch_pool_scores(
    keys: &[[u8; 72]],
    queries: &[super::PoolQuery],
    counts: &[u32],
) -> Result<Vec<[f32; 2]>> {
    let mut values = vec![[0.; 2]; keys.len() * queries.len()];
    let mut ns = 0;
    // SAFETY: caller checked the shapes and bounds. Nested fixed-size
    // arrays have packed row-major storage. All slices outlive the call.
    ensure!(
        unsafe {
            pm_gpu_pools(
                keys.as_ptr().cast(),
                keys.len(),
                queries.as_ptr().cast(),
                counts.as_ptr(),
                queries.len(),
                values.as_mut_ptr().cast(),
                &mut ns,
            )
        },
        "Metal indexer failed: {}",
        command_error()
    );
    GPU_NS.fetch_add(ns, Ordering::Relaxed);
    Ok(values)
}

pub(super) fn dispatch_sparse(batch: &[SparseQuery<'_>]) -> Result<Vec<Vec<f32>>> {
    let mut q = Vec::with_capacity(batch.len() * 4096);
    let mut d = Vec::with_capacity(batch.len() * 128);
    let mut counts = [0u32; 4];
    let mut rows = Vec::with_capacity(batch.iter().map(|b| b.rows.len()).sum());
    for (i, b) in batch.iter().enumerate() {
        for head in b.heads {
            let input = Input::new(Kind::Q4_0, head);
            let (values, scales) = input.quantized();
            q.extend_from_slice(values);
            d.extend_from_slice(scales);
        }
        counts[i] = b.rows.len().try_into()?;
        rows.extend(b.rows.iter().map(|r| r.as_ptr()));
    }
    let mut result = vec![0.; 4096 * batch.len()];
    let mut ns = 0;
    // SAFETY: sparse_attention checked the widths and row counts. The
    // synchronous command consumes all rows before returning to the caller.
    ensure!(
        unsafe {
            pm_gpu_sparse(
                rows.as_ptr(),
                counts.as_ptr(),
                q.as_ptr(),
                d.as_ptr(),
                batch.len(),
                result.as_mut_ptr(),
                &mut ns,
            )
        },
        "Metal sparse attention failed: {}",
        command_error()
    );
    GPU_NS.fetch_add(ns, Ordering::Relaxed);
    ensure!(
        result.iter().all(|x| x.is_finite()),
        "non-finite sparse attention output"
    );
    Ok(split_rows(result, 4096))
}
pub(super) fn dispatch(jobs: &[Job<'_>]) -> Result<Vec<Vec<f32>>> {
    // A token fans out to eight experts and both gate/up projections.
    // Only reuse identical live slices with the same quantization kind.
    // F32 and BF16 pass raw f32 activations straight to Metal (no CPU quantization).
    let mut inputs: Vec<Option<Input<'_>>> = Vec::with_capacity(jobs.len());
    let mut unique: Vec<&Job<'_>> = Vec::new();
    let indices: Vec<_> = jobs
        .iter()
        .map(|j| {
            if matches!(j.kind, Kind::F32 | Kind::BF16) {
                return usize::MAX;
            }
            if let Some(i) = unique
                .iter()
                .position(|a| a.kind == j.kind && std::ptr::eq(a.x, j.x))
            {
                return i;
            }
            let i = inputs.len();
            unique.push(j);
            inputs.push(Some(Input::new(j.kind, j.x)));
            i
        })
        .collect();
    let mut result: Vec<_> = jobs.iter().map(|j| vec![0.; j.rows]).collect();
    let raw: Vec<_> = jobs
        .iter()
        .zip(indices)
        .zip(&mut result)
        .map(|((j, a), r)| -> Result<_> {
            let (q_ptr, d_ptr) = if matches!(j.kind, Kind::F32 | Kind::BF16) {
                (j.x.as_ptr().cast::<i8>(), std::ptr::null())
            } else {
                let (q, d) = inputs[a].as_ref().unwrap().quantized();
                (q.as_ptr(), d.as_ptr())
            };
            Ok(RawJob {
                handle: shared_handle(j.buffer)?,
                offset: j.offset.try_into()?,
                kind: j.kind as u32,
                rows: j.rows.try_into()?,
                cols: j.x.len().try_into()?,
                stride: j.kind.bytes(j.x.len())?.try_into()?,
                q: q_ptr,
                d: d_ptr,
                result: r.as_mut_ptr(),
            })
        })
        .collect::<Result<_>>()?;
    let mut ns = 0;
    // SAFETY: descriptors and all borrowed buffers outlive the synchronous
    // call. Each result allocation has exactly rows floats and no aliases.
    ensure!(
        unsafe { pm_gpu_batch(raw.as_ptr(), raw.len(), &mut ns) },
        "Metal command failed: {}",
        command_error()
    );
    GPU_NS.fetch_add(ns, Ordering::Relaxed);
    Ok(result)
}

pub(super) fn dispatch_draft_block(
    block: &DraftBlock<'_>,
    h: &mut [f32],
    tokens: usize,
    pos: usize,
    context: &[f32],
) -> Result<()> {
    let spec = RawDraftSpec {
        gamma_attn: block.gamma_attn.as_ptr(),
        gamma_ffn: block.gamma_ffn.as_ptr(),
        gamma_q: block.gamma_q.as_ptr(),
        gamma_k: block.gamma_k.as_ptr(),
        base_attn: block.base_attn.as_ptr(),
        base_ffn: block.base_ffn.as_ptr(),
        attn_proj: shared_handle(block.attn_proj)?,
        q: shared_handle(block.q)?,
        k: shared_handle(block.k)?,
        v: shared_handle(block.v)?,
        out: shared_handle(block.out)?,
        ffn_proj: shared_handle(block.ffn_proj)?,
        gate: shared_handle(block.gate)?,
        up: shared_handle(block.up)?,
        down: shared_handle(block.down)?,
    };
    let mut ns = 0u64;
    ensure!(
        unsafe {
            pm_gpu_draft_block(
                &spec,
                h.as_mut_ptr(),
                tokens,
                pos,
                if context.is_empty() {
                    std::ptr::null()
                } else {
                    context.as_ptr()
                },
                context.len() / 512,
                &mut ns,
            )
        },
        "Metal DFlash2 draft block failed: {}",
        command_error()
    );
    GPU_NS.fetch_add(ns, Ordering::Relaxed);
    Ok(())
}

pub(super) fn dispatch_moe(
    xs: &[&[f32]],
    tasks: &[MoeExpertTask<'_>],
    shared: Option<&MoeSharedSpec<'_>>,
    grouped: bool,
) -> Result<Vec<Vec<f32>>> {
    let routed_kind = tasks[0].gate_kind;
    let routed_inputs: Vec<_> = xs.iter().map(|x| Input::new(routed_kind, x)).collect();
    let same_shared = shared.is_some_and(|s| s.gate_kind.block().0 == routed_kind.block().0);
    let shared_inputs: Vec<_> = match shared {
        Some(s) if !same_shared => xs.iter().map(|x| Input::new(s.gate_kind, x)).collect(),
        _ => vec![],
    };
    let raw_tokens: Vec<_> = (0..xs.len())
        .map(|t| {
            let (rq, rd) = routed_inputs[t].quantized();
            let (sq, sd, alpha) = if let Some(s) = shared {
                let (q, d) = if same_shared {
                    (rq, rd)
                } else {
                    shared_inputs[t].quantized()
                };
                (q.as_ptr(), d.as_ptr(), s.alphas[t])
            } else {
                (std::ptr::null(), std::ptr::null(), 0.0)
            };
            let sd_bytes = if shared.is_some() {
                if same_shared {
                    std::mem::size_of_val(rd)
                } else {
                    std::mem::size_of_val(shared_inputs[t].quantized().1)
                }
            } else {
                0
            };
            RawMoeTokenIn {
                routed_q: rq.as_ptr(),
                routed_d: rd.as_ptr(),
                routed_d_bytes: std::mem::size_of_val(rd) as u32,
                shared_q: sq,
                shared_d: sd,
                shared_d_bytes: sd_bytes as u32,
                shared_alpha: alpha,
            }
        })
        .collect();
    let raw_tasks: Vec<_> = tasks
        .iter()
        .map(|t| -> Result<_> {
            Ok(RawMoeTask {
                handle: shared_handle(t.buffer)?,
                gate_offset: t.gate_offset.try_into()?,
                up_offset: t.up_offset.try_into()?,
                down_offset: t.down_offset.try_into()?,
                gate_kind: t.gate_kind as u32,
                up_kind: t.up_kind as u32,
                down_kind: t.down_kind as u32,
                gate_stride: t.gate_kind.bytes(2048)?.try_into()?,
                up_stride: t.up_kind.bytes(2048)?.try_into()?,
                down_stride: t.down_kind.bytes(512)?.try_into()?,
                token: t.token.try_into()?,
                weight: t.weight,
                rank: t.rank.try_into()?,
            })
        })
        .collect::<Result<_>>()?;
    let raw_shared = match shared {
        Some(s) => Some(RawMoeShared {
            gate_handle: shared_handle(s.gate_buf)?,
            up_handle: shared_handle(s.up_buf)?,
            down_handle: shared_handle(s.down_buf)?,
            gate_offset: 0,
            up_offset: 0,
            down_offset: 0,
            gate_kind: s.gate_kind as u32,
            up_kind: s.up_kind as u32,
            down_kind: s.down_kind as u32,
            gate_stride: s.gate_kind.bytes(2048)?.try_into()?,
            up_stride: s.up_kind.bytes(2048)?.try_into()?,
            down_stride: s.down_kind.bytes(512)?.try_into()?,
        }),
        None => None,
    };
    let mut flat = vec![0f32; xs.len() * 2048];
    let mut ns = 0u64;
    ensure!(
        unsafe {
            pm_gpu_moe(
                2048,
                512,
                2048,
                raw_tokens.as_ptr(),
                raw_tokens.len(),
                raw_tasks.as_ptr(),
                raw_tasks.len(),
                raw_shared
                    .as_ref()
                    .map_or(std::ptr::null(), |s| s as *const _),
                grouped,
                flat.as_mut_ptr(),
                &mut ns,
            )
        },
        "Metal fused MoE command failed: {}",
        command_error()
    );
    GPU_NS.fetch_add(ns, Ordering::Relaxed);
    Ok(flat.chunks_exact(2048).map(|c| c.to_vec()).collect())
}

pub(super) fn dispatch_mixer(
    mix: &Mixer<'_>,
    xs: &[&[f32]],
    blend: Option<&Blend<'_>>,
    projections: &[Projection<'_>],
    cache_ffn: bool,
    carry: Carry,
) -> Result<MixResult> {
    let n = xs.len();
    let flatten = |rows: &[&[f32]]| rows.concat();
    let mut input = flatten(xs);
    let mut mixed = vec![0f32; n * 2048];
    let mut inject = vec![0f32; if mix.down_rows == 260 { n * 4 } else { 0 }];
    let mut outputs: Vec<_> = projections.iter().map(|p| vec![0f32; n * p.rows]).collect();
    let raw: Vec<_> = projections
        .iter()
        .zip(&mut outputs)
        .map(|(p, v)| -> Result<_> {
            Ok(RawProjection {
                handle: shared_handle(p.buffer)?,
                kind: p.kind as u32,
                rows: p.rows.try_into()?,
                stride: p.kind.bytes(2048)?.try_into()?,
                result: v.as_mut_ptr(),
            })
        })
        .collect::<Result<_>>()?;
    let (values, gates);
    let source = if let Some(b) = blend {
        values = flatten(b.inputs);
        gates = flatten(b.inject);
        Some(RawBlend {
            handle: shared_handle(b.weight)?,
            kind: b.kind as u32,
            stride: b.kind.bytes(4096)?.try_into()?,
            inputs: values.as_ptr(),
            inject: gates.as_ptr(),
        })
    } else {
        None
    };
    let mut ns = 0;
    // SAFETY: all shapes, slices and scratch sizes were checked in project().
    // The call completes before any of the backing allocations can be dropped.
    ensure!(
        unsafe {
            pm_gpu_mixer(
                shared_handle(mix.gamma)?,
                shared_handle(mix.down_buf)?,
                mix.down_kind as u32,
                mix.down_rows as u32,
                mix.down_kind.bytes(8192)?.try_into()?,
                shared_handle(mix.up_buf)?,
                mix.up_kind as u32,
                mix.up_kind.bytes(256)?.try_into()?,
                source.as_ref().map_or(std::ptr::null(), std::ptr::from_ref),
                raw.as_ptr(),
                raw.len(),
                input.as_mut_ptr(),
                n,
                mixed.as_mut_ptr(),
                if inject.is_empty() {
                    std::ptr::null_mut()
                } else {
                    inject.as_mut_ptr()
                },
                cache_ffn,
                carry.bits(),
                &mut ns,
            )
        },
        "Metal fused mixer command failed: {}",
        command_error()
    );
    GPU_NS.fetch_add(ns, Ordering::Relaxed);
    let split = |mut flat: Vec<f32>, cols: usize| -> Vec<Vec<f32>> {
        if n == 1 {
            return vec![flat];
        }
        let last = flat.split_off((n - 1) * cols);
        let mut rows: Vec<_> = flat.chunks_exact(cols).map(<[f32]>::to_vec).collect();
        rows.push(last);
        rows
    };
    Ok(MixResult {
        mixed: split(mixed, 2048),
        inject: if inject.is_empty() {
            vec![vec![]; n]
        } else {
            split(inject, 4)
        },
        projected: outputs
            .into_iter()
            .zip(projections)
            .map(|(v, p)| split(v, p.rows))
            .collect(),
        residual: blend.map(|_| split(input, 8192)),
    })
}

fn tape_output(tape: Option<&mut DeltaTape>, n: usize) -> Result<(*mut c_void, u32)> {
    let Some(t) = tape else {
        return Ok((std::ptr::null_mut(), 0));
    };
    t.clear();
    let count = if t.include_final {
        n
    } else {
        n.saturating_sub(1)
    };
    if count == 0 {
        return Ok((std::ptr::null_mut(), 0));
    }
    if t.data.as_ref().is_none_or(|b| b.len() < count * TAPE_ROW) {
        t.data = Some(FloatBuffer::zeros(count * TAPE_ROW)?);
    }
    Ok((float_handle(t.data.as_ref().unwrap())?, count.try_into()?))
}

pub(super) fn dispatch_delta_layer(
    layer: &DeltaLayer<'_>,
    xs: &[&[f32]],
    state: &FloatBuffer,
    staged: &mut FloatBuffer,
    projections: &[Projection<'_>],
    mut tape: Option<&mut DeltaTape>,
    carry: Carry,
) -> Result<DeltaLayerResult> {
    let n = xs.len();
    let mut input = xs.concat();
    let mut mixed = vec![0f32; n * 2048];
    let mut inject = vec![0f32; n * 4];
    let mut outputs: Vec<_> = projections.iter().map(|p| vec![0f32; n * p.rows]).collect();
    let raw: Vec<_> = projections
        .iter()
        .zip(&mut outputs)
        .map(|(p, v)| -> Result<_> {
            Ok(RawProjection {
                handle: shared_handle(p.buffer)?,
                kind: p.kind as u32,
                rows: p.rows.try_into()?,
                stride: p.kind.bytes(2048)?.try_into()?,
                result: v.as_mut_ptr(),
            })
        })
        .collect::<Result<_>>()?;
    let make_mix = |m: &Mixer<'_>| -> Result<RawMixerSpec> {
        Ok(RawMixerSpec {
            gamma_handle: shared_handle(m.gamma)?,
            down_handle: shared_handle(m.down_buf)?,
            down_kind: m.down_kind as u32,
            down_rows: m.down_rows as u32,
            down_stride: m.down_kind.bytes(8192)?.try_into()?,
            up_handle: shared_handle(m.up_buf)?,
            up_kind: m.up_kind as u32,
            up_stride: m.up_kind.bytes(256)?.try_into()?,
        })
    };
    let spec = RawDeltaSpec {
        attn_mix: make_mix(&layer.attn_mix)?,
        qkvz_handle: shared_handle(layer.qkvz.buffer)?,
        qkvz_kind: layer.qkvz.kind as u32,
        qkvz_stride: layer.qkvz.kind.bytes(2048)?.try_into()?,
        ba_handle: shared_handle(layer.ba.buffer)?,
        ba_kind: layer.ba.kind as u32,
        ba_stride: layer.ba.kind.bytes(2048)?.try_into()?,
        params_handle: float_handle(layer.params)?,
        ssm_out_handle: shared_handle(layer.ssm_out)?,
        ssm_out_kind: layer.ssm_out_kind as u32,
        ssm_out_stride: layer.ssm_out_kind.bytes(4096)?.try_into()?,
        ffn_mix: make_mix(&layer.ffn_mix)?,
    };
    let (record, rows) = tape_output(tape.as_deref_mut(), n)?;
    let mut ns = 0u64;
    ensure!(
        unsafe {
            pm_gpu_delta_layer(
                &spec,
                float_handle(state)?,
                float_handle(staged)?,
                raw.as_ptr(),
                raw.len(),
                input.as_mut_ptr(),
                n,
                mixed.as_mut_ptr(),
                inject.as_mut_ptr(),
                record,
                rows,
                carry.bits(),
                &mut ns,
            )
        },
        "Metal fused DeltaNet layer failed: {}",
        command_error()
    );
    GPU_NS.fetch_add(ns, Ordering::Relaxed);
    let split = |mut flat: Vec<f32>, cols: usize| -> Vec<Vec<f32>> {
        if flat.is_empty() {
            return vec![];
        }
        let count = flat.len() / cols;
        if count == 1 {
            return vec![flat];
        }
        let last = flat.split_off((count - 1) * cols);
        let mut rows: Vec<_> = flat.chunks_exact(cols).map(<[f32]>::to_vec).collect();
        rows.push(last);
        rows
    };
    if let Some(t) = tape {
        t.valid = rows as usize;
    }
    Ok(DeltaLayerResult {
        hs: split(input, 8192),
        post_moe_hs: None,
        ffn_mixed: split(mixed, 2048),
        ffn_inject: split(inject, 4),
        projected: outputs
            .into_iter()
            .zip(projections)
            .map(|(v, p)| split(v, p.rows))
            .collect(),
    })
}

fn build_moe_raw<'a>(
    xs: &'a [&'a [f32]],
    tasks: &'a [MoeExpertTask<'a>],
    shared: Option<&'a MoeSharedSpec<'a>>,
    cached_ffn: bool,
) -> Result<(
    Vec<Input<'a>>,
    Vec<Input<'a>>,
    Vec<RawMoeTask>,
    Option<RawMoeShared>,
)> {
    let routed_kind = tasks[0].gate_kind;
    let (routed_inputs, shared_inputs) = if cached_ffn {
        (vec![], vec![])
    } else {
        let routed = xs.iter().map(|x| Input::new(routed_kind, x)).collect();
        let same_shared = shared.is_some_and(|s| s.gate_kind.block().0 == routed_kind.block().0);
        let shared = match shared {
            Some(s) if !same_shared => xs.iter().map(|x| Input::new(s.gate_kind, x)).collect(),
            _ => vec![],
        };
        (routed, shared)
    };
    let raw_tasks: Vec<_> = tasks
        .iter()
        .map(|t| -> Result<_> {
            Ok(RawMoeTask {
                handle: shared_handle(t.buffer)?,
                gate_offset: t.gate_offset.try_into()?,
                up_offset: t.up_offset.try_into()?,
                down_offset: t.down_offset.try_into()?,
                gate_kind: t.gate_kind as u32,
                up_kind: t.up_kind as u32,
                down_kind: t.down_kind as u32,
                gate_stride: t.gate_kind.bytes(2048)?.try_into()?,
                up_stride: t.up_kind.bytes(2048)?.try_into()?,
                down_stride: t.down_kind.bytes(512)?.try_into()?,
                token: t.token.try_into()?,
                weight: t.weight,
                rank: t.rank.try_into()?,
            })
        })
        .collect::<Result<_>>()?;
    let raw_shared = match shared {
        Some(s) => Some(RawMoeShared {
            gate_handle: shared_handle(s.gate_buf)?,
            up_handle: shared_handle(s.up_buf)?,
            down_handle: shared_handle(s.down_buf)?,
            gate_offset: 0,
            up_offset: 0,
            down_offset: 0,
            gate_kind: s.gate_kind as u32,
            up_kind: s.up_kind as u32,
            down_kind: s.down_kind as u32,
            gate_stride: s.gate_kind.bytes(2048)?.try_into()?,
            up_stride: s.up_kind.bytes(2048)?.try_into()?,
            down_stride: s.down_kind.bytes(512)?.try_into()?,
        }),
        None => None,
    };
    Ok((routed_inputs, shared_inputs, raw_tasks, raw_shared))
}

fn build_moe_tokens(
    routed_inputs: &[Input<'_>],
    shared_inputs: &[Input<'_>],
    shared: Option<&MoeSharedSpec<'_>>,
    cached_ffn: bool,
) -> Vec<RawMoeTokenIn> {
    if cached_ffn {
        return vec![RawMoeTokenIn {
            routed_q: std::ptr::null(),
            routed_d: std::ptr::null(),
            routed_d_bytes: 0,
            shared_q: std::ptr::null(),
            shared_d: std::ptr::null(),
            shared_d_bytes: 0,
            shared_alpha: shared.map_or(0.0, |s| s.alphas[0]),
        }];
    }
    let same_shared = shared.is_some() && shared_inputs.is_empty();
    (0..routed_inputs.len())
        .map(|t| {
            let (rq, rd) = routed_inputs[t].quantized();
            let (sq, sd, alpha, sd_bytes) = if let Some(s) = shared {
                let (q, d) = if same_shared {
                    (rq, rd)
                } else {
                    shared_inputs[t].quantized()
                };
                (
                    q.as_ptr(),
                    d.as_ptr(),
                    s.alphas[t],
                    std::mem::size_of_val(d),
                )
            } else {
                (std::ptr::null(), std::ptr::null(), 0.0, 0)
            };
            RawMoeTokenIn {
                routed_q: rq.as_ptr(),
                routed_d: rd.as_ptr(),
                routed_d_bytes: std::mem::size_of_val(rd) as u32,
                shared_q: sq,
                shared_d: sd,
                shared_d_bytes: sd_bytes as u32,
                shared_alpha: alpha,
            }
        })
        .collect()
}

fn make_raw_mix(m: &Mixer<'_>) -> Result<RawMixerSpec> {
    Ok(RawMixerSpec {
        gamma_handle: shared_handle(m.gamma)?,
        down_handle: shared_handle(m.down_buf)?,
        down_kind: m.down_kind as u32,
        down_rows: m.down_rows as u32,
        down_stride: m.down_kind.bytes(8192)?.try_into()?,
        up_handle: shared_handle(m.up_buf)?,
        up_kind: m.up_kind as u32,
        up_stride: m.up_kind.bytes(256)?.try_into()?,
    })
}

fn split_rows(mut flat: Vec<f32>, cols: usize) -> Vec<Vec<f32>> {
    if flat.is_empty() {
        return vec![];
    }
    let count = flat.len() / cols;
    if count == 1 {
        return vec![flat];
    }
    let last = flat.split_off((count - 1) * cols);
    let mut rows: Vec<_> = flat.chunks_exact(cols).map(<[f32]>::to_vec).collect();
    rows.push(last);
    rows
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_moe_and_delta(
    moe_xs: &[&[f32]],
    tasks: &[MoeExpertTask<'_>],
    shared: Option<&MoeSharedSpec<'_>>,
    ffn_inject: &[&[f32]],
    hs: &[&[f32]],
    next_delta: &DeltaLayer<'_>,
    state: &FloatBuffer,
    staged: &mut FloatBuffer,
    projections: &[Projection<'_>],
    save_post_hs: bool,
    mut tape: Option<&mut DeltaTape>,
    carry: Carry,
) -> Result<DeltaLayerResult> {
    let n = hs.len();
    let (routed_inputs, shared_inputs, raw_tasks, raw_shared) =
        build_moe_raw(moe_xs, tasks, shared, carry.ffn)?;
    let raw_tokens = build_moe_tokens(&routed_inputs, &shared_inputs, shared, carry.ffn);
    let inject_flat = ffn_inject.concat();
    let mut input = hs.concat();
    let mut post_hs = if save_post_hs {
        vec![0f32; n * 8192]
    } else {
        vec![]
    };
    let mut mixed = vec![0f32; n * 2048];
    let mut inject = vec![0f32; n * 4];
    let mut outputs: Vec<_> = projections.iter().map(|p| vec![0f32; n * p.rows]).collect();
    let raw_projs: Vec<_> = projections
        .iter()
        .zip(&mut outputs)
        .map(|(p, v)| -> Result<_> {
            Ok(RawProjection {
                handle: shared_handle(p.buffer)?,
                kind: p.kind as u32,
                rows: p.rows.try_into()?,
                stride: p.kind.bytes(2048)?.try_into()?,
                result: v.as_mut_ptr(),
            })
        })
        .collect::<Result<_>>()?;
    let spec = RawDeltaSpec {
        attn_mix: make_raw_mix(&next_delta.attn_mix)?,
        qkvz_handle: shared_handle(next_delta.qkvz.buffer)?,
        qkvz_kind: next_delta.qkvz.kind as u32,
        qkvz_stride: next_delta.qkvz.kind.bytes(2048)?.try_into()?,
        ba_handle: shared_handle(next_delta.ba.buffer)?,
        ba_kind: next_delta.ba.kind as u32,
        ba_stride: next_delta.ba.kind.bytes(2048)?.try_into()?,
        params_handle: float_handle(next_delta.params)?,
        ssm_out_handle: shared_handle(next_delta.ssm_out)?,
        ssm_out_kind: next_delta.ssm_out_kind as u32,
        ssm_out_stride: next_delta.ssm_out_kind.bytes(4096)?.try_into()?,
        ffn_mix: make_raw_mix(&next_delta.ffn_mix)?,
    };
    let (record, rows) = tape_output(tape.as_deref_mut(), n)?;
    let mut ns = 0u64;
    ensure!(
        unsafe {
            pm_gpu_moe_delta(
                raw_tokens.as_ptr(),
                n,
                raw_tasks.as_ptr(),
                raw_tasks.len(),
                raw_shared
                    .as_ref()
                    .map_or(std::ptr::null(), std::ptr::from_ref),
                inject_flat.as_ptr(),
                &spec,
                float_handle(state)?,
                float_handle(staged)?,
                raw_projs.as_ptr(),
                raw_projs.len(),
                input.as_mut_ptr(),
                if save_post_hs {
                    post_hs.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                },
                mixed.as_mut_ptr(),
                inject.as_mut_ptr(),
                record,
                rows,
                carry.bits(),
                &mut ns,
            )
        },
        "Metal fused MoE+DeltaNet command failed: {}",
        command_error()
    );
    GPU_NS.fetch_add(ns, Ordering::Relaxed);
    if let Some(t) = tape {
        t.valid = rows as usize;
    }
    Ok(DeltaLayerResult {
        hs: split_rows(input, 8192),
        post_moe_hs: save_post_hs.then(|| split_rows(post_hs, 8192)),
        ffn_mixed: split_rows(mixed, 2048),
        ffn_inject: split_rows(inject, 4),
        projected: outputs
            .into_iter()
            .zip(projections)
            .map(|(v, p)| split_rows(v, p.rows))
            .collect(),
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_moe_and_mixer(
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
    let n = hs.len();
    let (routed_inputs, shared_inputs, raw_tasks, raw_shared) =
        build_moe_raw(moe_xs, tasks, shared, carry.ffn)?;
    let raw_tokens = build_moe_tokens(&routed_inputs, &shared_inputs, shared, carry.ffn);
    let inject_flat = ffn_inject.concat();
    let mut input = hs.concat();
    let mut post_hs = if save_post_hs {
        vec![0f32; n * 8192]
    } else {
        vec![]
    };
    let mut mixed = vec![0f32; n * 2048];
    let mut inject = vec![0f32; if next_mix.down_rows == 260 { n * 4 } else { 0 }];
    let mut outputs: Vec<_> = projections.iter().map(|p| vec![0f32; n * p.rows]).collect();
    let raw_projs: Vec<_> = projections
        .iter()
        .zip(&mut outputs)
        .map(|(p, v)| -> Result<_> {
            Ok(RawProjection {
                handle: shared_handle(p.buffer)?,
                kind: p.kind as u32,
                rows: p.rows.try_into()?,
                stride: p.kind.bytes(2048)?.try_into()?,
                result: v.as_mut_ptr(),
            })
        })
        .collect::<Result<_>>()?;
    let raw_mix = make_raw_mix(next_mix)?;
    let mut ns = 0u64;
    ensure!(
        unsafe {
            pm_gpu_moe_mixer(
                raw_tokens.as_ptr(),
                n,
                raw_tasks.as_ptr(),
                raw_tasks.len(),
                raw_shared
                    .as_ref()
                    .map_or(std::ptr::null(), std::ptr::from_ref),
                inject_flat.as_ptr(),
                &raw_mix,
                raw_projs.as_ptr(),
                raw_projs.len(),
                input.as_mut_ptr(),
                if save_post_hs {
                    post_hs.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                },
                mixed.as_mut_ptr(),
                if inject.is_empty() {
                    std::ptr::null_mut()
                } else {
                    inject.as_mut_ptr()
                },
                carry.bits(),
                &mut ns,
            )
        },
        "Metal fused MoE+Mixer command failed: {}",
        command_error()
    );
    GPU_NS.fetch_add(ns, Ordering::Relaxed);
    Ok(MixResult {
        mixed: split_rows(mixed, 2048),
        inject: if inject.is_empty() {
            vec![vec![]; n]
        } else {
            split_rows(inject, 4)
        },
        projected: outputs
            .into_iter()
            .zip(projections)
            .map(|(v, p)| split_rows(v, p.rows))
            .collect(),
        residual: Some(if save_post_hs {
            split_rows(post_hs, 8192)
        } else {
            split_rows(input, 8192)
        }),
    })
}
