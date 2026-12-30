//! The cache is expendable. KV pages and live recurrent state are not.
use pmoe_cache::Ring;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

const MIB: usize = 1 << 20;
const LOW: usize = 384 * MIB;
const HEADROOM: usize = 576 * MIB;
const HIGH: usize = 832 * MIB;
const HOLD: usize = 40 * 16;

#[derive(Default)]
pub(super) struct Budget {
    pub(super) automatic: bool,
    pub(super) pressure: Arc<AtomicBool>,
    pub(super) trims: u64,
    pub(super) discard_scratch: bool,
    pub(super) hold: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct CacheStatus {
    pub resident_bytes: usize,
    pub budget_bytes: usize,
    pub max_bytes: usize,
    pub trims: u64,
}

pub(super) fn available() -> Option<usize> {
    #[cfg(target_os = "ios")]
    {
        unsafe extern "C" {
            fn os_proc_available_memory() -> usize;
        }
        // SAFETY: Apple's advisory process query has no arguments.
        Some(unsafe { os_proc_available_memory() })
    }
    #[cfg(not(target_os = "ios"))]
    {
        None
    }
}

impl Budget {
    fn desired(
        &mut self,
        free: Option<usize>,
        resident: usize,
        limit: usize,
        ceiling: usize,
        stride: usize,
    ) -> usize {
        // Keep enough room for a full verify batch and lookahead. Respect
        // smaller explicit configurations even during an emergency.
        let floor = 96.min(ceiling);
        let live = resident.min(limit);
        let warned = self.pressure.swap(false, Ordering::AcqRel);
        let mut next = limit;
        if warned {
            self.discard_scratch = true;
            self.hold = HOLD;
            next = live.saturating_sub((live / 3).max((256 * MIB).div_ceil(stride)));
        } else {
            self.hold = self.hold.saturating_sub(1);
        }
        if let Some(free) = free {
            if free < LOW {
                // Free committed slots. Lowering only an unused upper bound
                // would do nothing for a session whose KV has grown. Poll
                // runs at every layer boundary, though, and the free-memory
                // figure lags slot release: subtracting the full headroom
                // deficit again each layer would ratchet the cache to its
                // floor within one token. Shrink once per hold window,
                // unless free memory is critically low.
                if self.hold == 0 || free < LOW / 2 {
                    next = next.min(live.saturating_sub((HEADROOM - free).div_ceil(stride)));
                    self.discard_scratch = true;
                    self.hold = HOLD;
                }
            } else if self.automatic && !warned && self.hold == 0 {
                let safe = live.saturating_add(free.saturating_sub(HEADROOM) / stride);
                if safe < limit {
                    // Constrain uncommitted growth without resizing every
                    // layer as pages are faulted in.
                    if limit - safe > (64 * MIB).div_ceil(stride) {
                        next = safe;
                    }
                } else if free > HIGH && limit < ceiling {
                    next = safe.min(limit + (128 * MIB).div_ceil(stride));
                }
            }
        }
        next.clamp(floor, ceiling)
    }
    pub(super) fn poll(&mut self, ring: &mut Ring, free: Option<usize>) {
        let limit = ring.capacity();
        let next = self.desired(
            free,
            ring.resident(),
            limit,
            ring.max_capacity(),
            ring.bytes_per_slot(),
        );
        if next != limit {
            if next < ring.resident() {
                self.trims += 1;
            }
            ring.resize(next);
        }
    }
}

impl crate::Model {
    /// Automatic growth is opt-in. Explicit limits still respond to an
    /// OS warning, but are never raised without opting in to auto sizing.
    pub fn set_auto_cache(&mut self, enabled: bool) {
        self.budget.automatic = enabled;
        self.budget.poll(&mut self.ring, available());
    }
    pub fn pressure_signal(&self) -> Arc<AtomicBool> {
        self.budget.pressure.clone()
    }
    pub fn cache_status(&self) -> CacheStatus {
        let slot = self.ring.bytes_per_slot();
        CacheStatus {
            resident_bytes: slot * self.ring.resident(),
            budget_bytes: slot * self.ring.capacity(),
            max_bytes: slot * self.ring.max_capacity(),
            trims: self.budget.trims,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn warning_trims_live_even_below_cap_and_prevents_immediate_refill() {
        let mut b = Budget {
            automatic: true,
            ..Default::default()
        };
        b.pressure.store(true, Ordering::Release);
        let n = b.desired(None, 900, 2800, 2800, MIB);
        assert_eq!(n, 600);
        assert!(b.discard_scratch);
        for _ in 1..HOLD {
            assert_eq!(b.desired(Some(1400 * MIB), n, n, 2800, MIB), n);
        }
        assert_eq!(b.desired(Some(1400 * MIB), n, n, 2800, MIB), n + 128);
    }
    #[test]
    fn budgets_keep_a_pinned_batch_and_never_exceed_configuration() {
        let mut b = Budget {
            automatic: true,
            ..Default::default()
        };
        assert_eq!(b.desired(Some(1600 * MIB), 0, 2800, 2800, MIB), 1024);
        assert_eq!(b.desired(Some(720 * MIB), 850, 1024, 2800, MIB), 1024);
        assert_eq!(b.desired(Some(3000 * MIB), 850, 1024, 1050, MIB), 1050);
        assert_eq!(b.desired(Some(320 * MIB), 850, 1024, 2800, MIB), 594);
        assert_eq!(b.desired(Some(0), 200, 1024, 2800, MIB), 96);
        assert_eq!(b.desired(Some(0), 24, 24, 24, MIB), 24);
        let mut manual = Budget::default();
        assert_eq!(manual.desired(Some(720 * MIB), 600, 1400, 1400, MIB), 1400);
        manual.pressure.store(true, Ordering::Release);
        assert_eq!(manual.desired(None, 600, 1400, 1400, MIB), 344);
    }

    #[test]
    fn low_free_shrink_does_not_ratchet_every_layer() {
        let mut b = Budget {
            automatic: true,
            ..Default::default()
        };
        let n = b.desired(Some(320 * MIB), 850, 1024, 2800, MIB);
        assert_eq!(n, 594);
        // The free figure has not caught up with the released slots yet.
        // Per-layer polls at the same reading must hold the new size, not
        // subtract the same deficit 40 times per token.
        for _ in 0..100 {
            assert_eq!(b.desired(Some(320 * MIB), n, n, 2800, MIB), n);
        }
        // Still low after the hold window: shrink again.
        let mut shrunk = n;
        for _ in 0..HOLD {
            shrunk = b.desired(Some(320 * MIB), shrunk, shrunk, 2800, MIB);
        }
        assert!(shrunk < n, "persistent pressure must keep trimming");
        // Critically low memory bypasses the hold immediately.
        let mut b = Budget {
            automatic: true,
            ..Default::default()
        };
        let n = b.desired(Some(320 * MIB), 850, 1024, 2800, MIB);
        assert!(b.desired(Some(100 * MIB), n, n, 2800, MIB) < n);
    }
}
