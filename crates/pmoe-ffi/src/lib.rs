//! C entry points. See include/pocketmoe.h for pointer lifetime and threading rules.
use anyhow::{Context, Result, ensure};
use pmoe_runtime::{
    Draft, GpuCounters, Model, ProbeMode, Session, Turn, Workload, enable_metal, using_metal,
};
use std::{
    cell::RefCell,
    ffi::{CStr, CString, c_char, c_void},
    panic::{AssertUnwindSafe, catch_unwind},
    path::PathBuf,
    sync::{
        Arc, Mutex, MutexGuard,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

thread_local! {static LAST:RefCell<CString>=RefCell::new(CString::default());}
fn boundary<T>(fallback: T, body: impl FnOnce() -> Result<T>) -> T {
    LAST.with(|s| *s.borrow_mut() = CString::default());
    let message = match catch_unwind(AssertUnwindSafe(body)) {
        Ok(Ok(value)) => return value,
        Ok(Err(e)) => format!("{e:#}"),
        Err(_) => "PocketMoE internal panic".into(),
    };
    LAST.with(|s| *s.borrow_mut() = CString::new(message.replace('\0', " ")).unwrap());
    fallback
}
#[unsafe(no_mangle)]
pub extern "C" fn pmoe_error() -> *const c_char {
    LAST.with(|s| s.borrow().as_ptr())
}

#[repr(C)]
pub struct Config {
    abi: u32,
    capacity: u32,
    cache_mib: u32,
    io_workers: u32,
    flags: u32,
    draft_max: u32,
    first: *const c_char,
    ple: *const c_char,
    draft: *const c_char,
    checkpoint_dir: *const c_char,
}
#[derive(Default)]
#[repr(C)]
pub struct Stats {
    prompt: u64,
    cached: u64,
    compacted: u64,
    generated: u64,
    proposed: u64,
    accepted: u64,
    rounds: u64,
    prefill_us: u64,
    decode_us: u64,
    first_token_us: u64,
    epoch: u64,
    stopped: u32,
    metal: u32,
}
#[repr(C)]
pub struct Layer {
    total_us: u64,
    read_us: u64,
    metal_us: u64,
    hits: u64,
    prefetch_hits: u64,
    prefetched: u64,
    requests: u64,
    free_bytes: u64,
}
#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct Profile {
    prefill_commands: u64,
    prefill_gpu_us: u64,
    decode_commands: u64,
    decode_gpu_us: u64,
    decode_dispatch_us: u64,
    decode_attention_us: u64,
    decode_expert_us: u64,
    decode_ready_us: u64,
    failures: u64,
}

impl Profile {
    fn measured(
        prefill: GpuCounters,
        decode: GpuCounters,
        layers: &[pmoe_runtime::LayerMetrics],
    ) -> Self {
        Profile {
            prefill_commands: prefill.commands,
            prefill_gpu_us: prefill.gpu_ns / 1000,
            decode_commands: decode.commands,
            decode_gpu_us: decode.gpu_ns / 1000,
            decode_dispatch_us: decode.wall_ns / 1000,
            decode_attention_us: layers.iter().map(|m| m.attention_us).sum(),
            decode_expert_us: layers.iter().map(|m| m.expert_us).sum(),
            decode_ready_us: layers.iter().map(|m| m.ready_us).sum(),
            failures: prefill.failures + decode.failures,
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn pmoe_set_background(background: u32) {
    pmoe_runtime::set_background(background != 0);
}

#[unsafe(no_mangle)]
pub extern "C" fn pmoe_gpu_diagnostic() -> *const c_char {
    LAST.with(|s| {
        *s.borrow_mut() = CString::new(pmoe_runtime::last_gpu_error().replace('\0', " ")).unwrap();
        s.borrow().as_ptr()
    })
}

type Emit = unsafe extern "C" fn(*mut c_void, u32, *const u8, usize) -> i32;
pub struct Handle {
    session: Mutex<Session>,
    profile: Mutex<Profile>,
    stop: AtomicBool,
    pressure: Arc<AtomicBool>,
}
impl Handle {
    fn lock(&self) -> Result<MutexGuard<'_, Session>> {
        self.session
            .lock()
            .map_err(|_| anyhow::anyhow!("session must be reopened after a panic"))
    }
}
unsafe fn path(p: *const c_char) -> Result<PathBuf> {
    ensure!(!p.is_null(), "missing path");
    // SAFETY: C caller owns each NUL-terminated string until this call returns.
    Ok(PathBuf::from(unsafe { CStr::from_ptr(p) }.to_str()?))
}

/// # Safety
/// Pass a valid config with live NUL-terminated path strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pmoe_open(config: *const Config) -> *mut Handle {
    boundary(std::ptr::null_mut(), || {
        let c = unsafe { config.as_ref() }.context("missing config")?;
        ensure!(
            c.abi == 1 && c.flags & !15 == 0 && c.draft_max <= 6,
            "invalid ABI or configuration"
        );
        ensure!(
            (1..=98304).contains(&c.capacity) && (1..=8192).contains(&c.cache_mib),
            "invalid context or cache"
        );
        let first = unsafe { path(c.first)? };
        let ple = unsafe { path(c.ple)? };
        let cp = if c.checkpoint_dir.is_null() {
            None
        } else {
            Some(unsafe { path(c.checkpoint_dir)? })
        };
        if c.flags & 1 != 0 {
            enable_metal()?;
        }
        ensure!(
            using_metal() == (c.flags & 1 != 0),
            "choose one backend per process after Metal activation"
        );
        let mut m = Model::open(
            first,
            ple,
            (c.cache_mib as usize) << 20,
            c.io_workers as usize,
        )?;
        m.prefetch = c.flags & 2 != 0;
        let draft = if c.draft.is_null() {
            None
        } else {
            let mut d = Draft::open(unsafe { path(c.draft)? })?;
            d.policy
                .set_limit((c.draft_max > 0).then_some(c.draft_max as usize))?;
            Some(d)
        };
        let mut session = Session::new(m, c.capacity as usize, draft, cp.as_deref())?;
        session.model.set_auto_cache(c.flags & 4 != 0);
        session.set_prompt_lookup(c.flags & 8 != 0);
        Ok(Box::into_raw(Box::new(Handle {
            pressure: session.model.pressure_signal(),
            session: Mutex::new(session),
            profile: Mutex::default(),
            stop: AtomicBool::new(false),
        })))
    })
}
/// # Safety
/// Only close an open handle once, after all in-flight calls finish.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pmoe_close(p: *mut Handle) {
    if !p.is_null() {
        boundary((), || {
            drop(unsafe { Box::from_raw(p) });
            Ok(())
        })
    }
}
/// # Safety
/// Handle must be null or live until this call returns.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pmoe_stop(p: *const Handle) {
    if let Some(h) = unsafe { p.as_ref() } {
        h.stop.store(true, Ordering::Release);
    }
}
/// # Safety
/// The handle stays live. Never wait for a concurrent generation to finish.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pmoe_memory_pressure(p: *const Handle) {
    if let Some(h) = unsafe { p.as_ref() } {
        h.pressure.store(true, Ordering::Release);
        boundary((), || {
            if let Ok(mut s) = h.session.try_lock() {
                s.service_pressure();
            }
            Ok(())
        });
    }
}

#[repr(C)]
pub struct Cache {
    resident_bytes: u64,
    budget_bytes: u64,
    max_bytes: u64,
    trims: u64,
}

/// # Safety
/// Pass a live handle and a writable cache report outside token callbacks.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pmoe_cache_status(p: *const Handle, out: *mut Cache) -> i32 {
    boundary(-1, || {
        let h = unsafe { p.as_ref() }.context("missing handle")?;
        let state = h.lock()?.model.cache_status();
        *unsafe { out.as_mut() }.context("missing cache report")? = Cache {
            resident_bytes: state.resident_bytes as u64,
            budget_bytes: state.budget_bytes as u64,
            max_bytes: state.max_bytes as u64,
            trims: state.trims,
        };
        Ok(0)
    })
}

#[repr(C)]
#[derive(Default)]
pub struct ProbeReport {
    profile: Profile,
    prompt_tokens: u64,
    prefill_us: u64,
    first_token_us: u64,
    decode_us: u64,
    hits: u64,
    requests: u64,
    proposed: u64,
    accepted: u64,
    lookup_proposed: u64,
    lookup_accepted: u64,
    generated: u32,
    stopped: u32,
    ids: [u32; 16],
}

/// # Safety
/// Pass a live handle and writable report outside token callbacks.
/// Uses a built-in prompt, carries no user transcript into the trial.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pmoe_probe(
    p: *const Handle,
    mode: u32,
    task: u32,
    out: *mut ProbeReport,
) -> i32 {
    boundary(-1, || {
        let h = unsafe { p.as_ref() }.context("missing handle")?;
        let out = unsafe { out.as_mut() }.context("missing probe report")?;
        *out = ProbeReport::default();
        let mode = match mode {
            0 => ProbeMode::Direct,
            1 => ProbeMode::Adaptive,
            2 => ProbeMode::History,
            _ => anyhow::bail!("invalid benchmark mode"),
        };
        let task = match task {
            0 => Workload::Agent,
            1 => Workload::Copy,
            _ => anyhow::bail!("invalid benchmark prompt"),
        };
        let mut s = h.lock()?;
        h.stop.store(false, Ordering::Release);
        let probe = s.probe(mode, task, || h.stop.load(Ordering::Acquire))?;
        let turn = &probe.turn;
        ensure!(
            turn.output.len() <= out.ids.len(),
            "benchmark exceeded its token limit"
        );
        out.profile = Profile::measured(probe.prefill, probe.decode, &probe.layers);
        out.prompt_tokens = turn.evaluated as u64;
        out.prefill_us = turn.prefill_us;
        out.first_token_us = probe.first_token_us;
        out.decode_us = turn.decode_us;
        out.hits = probe.layers.iter().map(|l| l.cache_hits as u64).sum();
        out.requests = probe.layers.iter().map(|l| l.requests).sum();
        out.proposed = turn.proposed as u64;
        out.accepted = turn.accepted as u64;
        out.lookup_proposed = probe.lookup_proposed as u64;
        out.lookup_accepted = probe.lookup_accepted as u64;
        out.generated = turn.output.len() as u32;
        out.stopped = probe.stopped as u32;
        out.ids[..turn.output.len()].copy_from_slice(&turn.output);
        Ok(0)
    })
}

/// # Safety
/// Valid handle, initialized prompt bytes, writable stats and a callback whose
/// user data remains live. The callback must not reenter except for stop.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pmoe_run(
    p: *const Handle,
    prompt: *const u8,
    len: usize,
    max_tokens: u32,
    flags: u32,
    emit: Option<Emit>,
    user: *mut c_void,
    out: *mut Stats,
) -> i32 {
    boundary(-1, || {
        let h = unsafe { p.as_ref() }.context("missing handle")?;
        let stats = unsafe { out.as_mut() }.context("missing stats")?;
        *stats = Stats::default();
        ensure!(
            flags & !7 == 0 && len <= 16 << 20 && (len == 0 || !prompt.is_null()),
            "invalid prompt or flags"
        );
        let mut s = h.lock()?;
        h.stop.store(false, Ordering::Release);
        let stopped = || h.stop.load(Ordering::Acquire);
        let start = Instant::now();
        let unlimited = max_tokens == 0;
        let reserve = if unlimited { 1 } else { max_tokens as usize };
        let start_gpu = GpuCounters::read();
        let mut turn = if flags & 4 != 0 {
            ensure!(len == 0, "resume does not accept a prompt");
            if reserve + s.sequence().pos() > s.sequence().capacity() {
                return Ok(1);
            }
            Turn {
                prefix: s.sequence().pos(),
                ..Default::default()
            }
        } else {
            ensure!(len != 0, "empty prompt");
            let text = std::str::from_utf8(unsafe { std::slice::from_raw_parts(prompt, len) })?;
            let ids = s.tokenize_prompt(text, flags & 2 != 0, reserve)?;
            stats.prompt = ids.len() as u64;
            if reserve > s.sequence().capacity()
                || (flags & 1 == 0 && ids.len() + reserve > s.sequence().capacity())
            {
                return Ok(1);
            }
            s.prefill_until(&ids, reserve, stopped)?
        };
        stats.prompt = (turn.prefix + turn.evaluated) as u64;
        stats.cached = turn.prefix as u64;
        stats.compacted = turn.compacted as u64;
        stats.prefill_us = turn.prefill_us;
        // pmoe_layer describes this decode only, even on a reused epoch.
        s.model.totals = std::array::from_fn(|layer| pmoe_runtime::LayerMetrics {
            layer,
            ..Default::default()
        });
        let after_prefill = GpuCounters::read();
        if !stopped() {
            let gen_limit = if unlimited {
                s.sequence().capacity().saturating_sub(s.sequence().pos())
            } else {
                reserve
            };
            s.generate(&mut turn, gen_limit, |id, bytes| {
                if stats.first_token_us == 0 {
                    stats.first_token_us = start.elapsed().as_micros() as u64;
                }
                if let Some(cb) = emit
                    && unsafe { cb(user, id, bytes.as_ptr(), bytes.len()) } == 0
                {
                    h.stop.store(true, Ordering::Release);
                }
                !stopped()
            })?;
        }
        let prefill = after_prefill.since(start_gpu);
        let decode = GpuCounters::read().since(after_prefill);
        *h.profile.lock().unwrap() = Profile::measured(prefill, decode, &s.model.totals);
        s.service_pressure();
        stats.generated = turn.output.len() as u64;
        stats.proposed = turn.proposed as u64;
        stats.accepted = turn.accepted as u64;
        stats.rounds = turn.rounds as u64;
        stats.decode_us = turn.decode_us;
        stats.epoch = s.epoch();
        stats.stopped = stopped() as u32;
        stats.metal = using_metal() as u32;
        Ok(0)
    })
}
/// # Safety
/// p must be a live handle and out must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pmoe_layer(p: *const Handle, i: u32, out: *mut Layer) -> i32 {
    boundary(-1, || {
        let s = unsafe { p.as_ref() }.context("missing handle")?.lock()?;
        let l = s
            .model
            .totals
            .get(i as usize)
            .context("layer must be 0..39")?;
        *unsafe { out.as_mut() }.context("missing telemetry destination")? = Layer {
            total_us: l.total_us,
            read_us: l.read_us,
            metal_us: l.metal_us,
            hits: l.cache_hits as u64,
            prefetch_hits: l.prefetch_hits as u64,
            prefetched: l.prefetched as u64,
            requests: l.requests,
            free_bytes: l.free_bytes as u64,
        };
        Ok(0)
    })
}
/// # Safety
/// p must be a live handle and out must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pmoe_profile(p: *const Handle, out: *mut Profile) -> i32 {
    boundary(-1, || {
        let h = unsafe { p.as_ref() }.context("missing handle")?;
        *unsafe { out.as_mut() }.context("missing profile destination")? =
            *h.profile.lock().unwrap();
        Ok(0)
    })
}
macro_rules! control {
    ($name:ident,$action:expr) => {
        /// # Safety
        /// p must be a live handle with no concurrent close.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(p: *const Handle) -> i32 {
            boundary(-1, || {
                let mut s = unsafe { p.as_ref() }.context("missing handle")?.lock()?;
                ($action)(&mut *s)?;
                Ok(0)
            })
        }
    };
}
control!(pmoe_checkpoint, |s: &mut Session| s.save());
control!(pmoe_restore, |s: &mut Session| s.restore());
control!(pmoe_reset, |s: &mut Session| -> Result<()> {
    s.reset();
    Ok(())
});
/// # Safety
/// Both paths must be NUL-terminated UTF-8 strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pmoe_pack(first: *const c_char, dest: *const c_char) -> i32 {
    boundary(-1, || {
        pmoe_format::pack(unsafe { path(first)? }, unsafe { path(dest)? })?;
        Ok(0)
    })
}
/// # Safety
/// Both paths must be NUL-terminated UTF-8 strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pmoe_compare(first: *const c_char, packed: *const c_char) -> i32 {
    boundary(-1, || {
        pmoe_format::compare(unsafe { path(first)? }, unsafe { path(packed)? })?;
        Ok(0)
    })
}
/// # Safety
/// Both paths must be NUL-terminated UTF-8 strings. `bits` must be 1, 2 or 3.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pmoe_compact_ple(
    second: *const c_char,
    dest: *const c_char,
    bits: u32,
) -> i32 {
    boundary(-1, || {
        let bits = u8::try_from(bits).context("invalid PLE bit width")?;
        pmoe_format::ple::convert(unsafe { path(second)? }, unsafe { path(dest)? }, bits)?;
        Ok(0)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_layout_and_argument_errors() {
        assert_eq!(std::mem::size_of::<Profile>(), 72);
        assert_eq!(std::mem::size_of::<ProbeReport>(), 224);
        assert_eq!(std::mem::offset_of!(ProbeReport, ids), 160);
        assert_eq!(std::mem::size_of::<Cache>(), 32);
        // SAFETY: these entry points explicitly handle a null handle.
        unsafe {
            pmoe_memory_pressure(std::ptr::null());
            assert_eq!(pmoe_probe(std::ptr::null(), 0, 0, std::ptr::null_mut()), -1);
            assert_eq!(
                pmoe_cache_status(std::ptr::null(), std::ptr::null_mut()),
                -1
            );
        }
    }

    #[test]
    #[ignore = "requires Qwen4, PLE and DFlash2"]
    fn isolated_probes_preserve_live_turn() -> Result<()> {
        let packed = CString::new(std::env::var("PMOE_PACKED")?)?;
        let ple = CString::new(std::env::var("PMOE_PLE")?)?;
        let draft = CString::new(std::env::var("PMOE_DRAFT")?)?;
        let dir = tempfile::tempdir()?;
        let cp = CString::new(dir.path().to_string_lossy().as_bytes())?;
        let metal = std::env::var_os("PMOE_METAL").is_some();
        let config = Config {
            abi: 1,
            capacity: 1024,
            cache_mib: 1536,
            io_workers: 4,
            flags: 2 | u32::from(metal),
            draft_max: 3,
            first: packed.as_ptr(),
            ple: ple.as_ptr(),
            draft: draft.as_ptr(),
            checkpoint_dir: cp.as_ptr(),
        };
        // SAFETY: all paths and buffers outlive the calls, no concurrent close.
        let p = unsafe { pmoe_open(&config) };
        assert!(!p.is_null(), "{:?}", unsafe {
            CStr::from_ptr(pmoe_error())
        });
        let handle = unsafe { Box::from_raw(p) };
        let p = &*handle as *const Handle;
        let prompt = b"fn main() {\n";
        let mut stats = Stats::default();
        unsafe {
            assert_eq!(
                pmoe_run(
                    p,
                    prompt.as_ptr(),
                    prompt.len(),
                    4,
                    0,
                    None,
                    std::ptr::null_mut(),
                    &mut stats
                ),
                0
            );
        }
        let (mut saved_state, mut check_state) = (vec![], vec![]);
        let (tokens, anchor, guesses, profile, epoch) = {
            let mut s = handle.lock()?;
            s.sequence().snapshot_state(&mut saved_state);
            let anchor = s.sequence().next_greedy.unwrap();
            let session = &mut *s;
            let guesses = session
                .draft
                .as_mut()
                .unwrap()
                .propose(&session.model, anchor, 3)?;
            (
                session.sequence().tokens().to_vec(),
                anchor,
                guesses,
                handle.profile.lock().unwrap().decode_commands,
                session.epoch(),
            )
        };
        let manifest = dir.path().join("pmoe-state-v1/current.pstate");
        let durable = std::fs::read(&manifest)?;
        let mut report = ProbeReport::default();
        assert_eq!(unsafe { pmoe_probe(p, 3, 0, &mut report) }, -1);
        assert_eq!(unsafe { pmoe_probe(p, 0, 2, &mut report) }, -1);
        for task in [0, 1] {
            let mut reference = Vec::new();
            for mode in [0, 1, 2] {
                assert_eq!(unsafe { pmoe_probe(p, mode, task, &mut report) }, 0);
                assert_eq!(report.stopped, 0);
                if mode == 2 {
                    assert_eq!(report.lookup_proposed, report.proposed);
                    assert_eq!(report.lookup_accepted, report.accepted);
                    if task == 1 && !metal {
                        assert!(report.lookup_accepted > 0);
                    }
                }
                assert!(report.generated > 0 && report.generated <= 16);
                assert_eq!(report.profile.failures, 0);
                assert!(
                    report.requests > 0 && report.hits <= report.requests && report.decode_us > 0
                );
                let ids = &report.ids[..report.generated as usize];
                if mode == 0 {
                    reference = ids.to_vec();
                }
                assert_eq!(ids, &reference);
                eprintln!(
                    "isolated task={task} mode={mode} prompt={} n={} tps={:.3} accepted={}/{} lookup={}/{}",
                    report.prompt_tokens,
                    report.generated,
                    report.generated as f64 * 1e6 / report.decode_us as f64,
                    report.accepted,
                    report.proposed,
                    report.lookup_accepted,
                    report.lookup_proposed
                );
            }
        }
        let mut s = handle.lock()?;
        let cancelled = s.probe(ProbeMode::Adaptive, Workload::Agent, || true)?;
        assert!(cancelled.stopped && cancelled.turn.output.is_empty());
        s.sequence().snapshot_state(&mut check_state);
        assert!(saved_state == check_state);
        assert_eq!(s.sequence().tokens(), tokens);
        assert_eq!(s.sequence().next_greedy, Some(anchor));
        assert_eq!(s.epoch(), epoch);
        assert_eq!(s.save()?.bytes_written, 0);
        assert_eq!(std::fs::read(&manifest)?, durable);
        assert_eq!(handle.profile.lock().unwrap().decode_commands, profile);
        let s = &mut *s;
        let d = s.draft.as_mut().unwrap();
        assert_eq!(d.policy.length(), 3);
        assert_eq!(d.propose(&s.model, anchor, 3)?, guesses);
        Ok(())
    }
}
