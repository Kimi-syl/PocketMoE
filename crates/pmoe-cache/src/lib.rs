//! Bounded asynchronous expert storage. In-flight reads and live leases pin
//! their slot. A slot cannot be recycled while a consumer still holds it.
use anyhow::{Context, Result, bail, ensure};
use pmoe_format::{Archive, Tensor, read_at};
use std::{
    collections::HashMap,
    fs::File,
    sync::{Arc, Condvar, Mutex, mpsc},
    thread,
    time::{Duration, Instant},
};

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct Key(pub usize, pub usize);
struct Content {
    bytes: pmoe_metal::Buffer,
    ready: bool,
    error: Option<String>,
    elapsed: Duration,
}
struct Slot {
    content: Mutex<Content>,
    ready: Condvar,
}
struct Entry {
    slot: Arc<Slot>,
    referenced: u64,
    predicted: bool,
    uses: u32,
}
pub struct Lease {
    slot: Arc<Slot>,
    pub hit: bool,
    pub predicted: bool,
}
pub struct Guard<'a>(std::sync::MutexGuard<'a, Content>, pub Duration);
impl Guard<'_> {
    pub fn buffer(&self) -> &pmoe_metal::Buffer {
        &self.0.bytes
    }
}
impl Lease {
    /// Nonblocking scheduling hint. Consumers must still call ready/read
    /// to propagate an I/O error and hold the slot while using its bytes.
    pub fn is_ready(&self) -> bool {
        self.slot.content.try_lock().is_ok_and(|data| data.ready)
    }
    pub fn ready(&self) -> Result<Guard<'_>> {
        let data = self.slot.content.lock().unwrap();
        let data = self.slot.ready.wait_while(data, |d| !d.ready).unwrap();
        if let Some(e) = &data.error {
            bail!("expert read: {e}")
        }
        let elapsed = if self.hit && !self.predicted {
            Duration::ZERO
        } else {
            data.elapsed
        };
        Ok(Guard(data, elapsed))
    }
    pub fn read<T>(&self, f: impl FnOnce(&[u8]) -> T) -> Result<(T, Duration)> {
        let guard = self.ready()?;
        Ok((f(guard.buffer()), guard.1))
    }
}
type Job = (Key, Arc<Slot>);
const GHOST_WINDOW: u64 = 64;
// Score predictions only on the immediately following visit. A later cache
// hit cannot have hidden the I/O for the intended decode step.
#[derive(Default, Clone)]
struct Lookahead {
    queued: Vec<usize>,
    active: Vec<usize>,
    issued: usize,
    useful: usize,
    limit: Option<usize>,
}
impl Lookahead {
    fn advance(&mut self) {
        if self.issued >= 24 {
            self.limit = if self.useful * 4 < self.issued {
                Some(1)
            } else if self.useful * 2 < self.issued {
                Some(3)
            } else {
                None
            };
            self.issued = 0;
            self.useful = 0;
        }
        std::mem::swap(&mut self.queued, &mut self.active);
        self.queued.clear();
        self.issued += self.active.len();
    }
    fn demand(&mut self, id: usize) {
        if let Some(i) = self.active.iter().position(|&x| x == id) {
            self.active.swap_remove(i);
            self.useful += 1;
        }
    }
}
pub struct Ring {
    lookahead: Vec<Lookahead>,
    sender: Option<mpsc::SyncSender<Job>>,
    workers: Vec<thread::JoinHandle<()>>,
    capacity: usize,
    stride: usize,
    entries: HashMap<Key, Entry>,
    layer_counts: Vec<usize>,
    layer_steps: Vec<u64>,
    ghost_step: Vec<Vec<u64>>,
    ghost_hits: Vec<Vec<u16>>,
    layer_recent: Vec<usize>,
    tick: u64,
    planes: Arc<Vec<[Tensor; 3]>>,
    packed: bool,
}
fn fill(file: &File, p: &[Tensor; 3], idx: usize, packed: bool, bytes: &mut [u8]) -> Result<()> {
    if packed {
        read_at(file, p[0].plane(idx)?, bytes)?;
    } else {
        let mut at = 0;
        for t in p {
            let end = at + t.plane_size();
            read_at(file, t.plane(idx)?, &mut bytes[at..end])?;
            at = end;
        }
    }
    Ok(())
}
impl Ring {
    pub fn new(archive: &Archive, layers: usize, budget: usize, threads: usize) -> Result<Self> {
        ensure!(
            (1..=32).contains(&threads) && (1..=256).contains(&layers),
            "invalid ring configuration"
        );
        let planes = Arc::new(
            (0..layers)
                .map(|i| archive.expert(i))
                .collect::<Result<Vec<_>>>()?,
        );
        let stride = planes
            .iter()
            .map(|p| p.iter().map(Tensor::plane_size).sum::<usize>())
            .max()
            .unwrap();
        let capacity = (budget / stride).min(planes.iter().map(|p| p[0].planes()).sum());
        ensure!(
            capacity >= 1,
            "expert budget too small, need {stride} bytes per slot"
        );
        let (sender, receiver) = mpsc::sync_channel::<Job>(capacity);
        let rx = Arc::new(Mutex::new(receiver));
        let packed = archive.packed;
        let mut workers = Vec::new();
        for n in 0..threads {
            let file = archive.file.try_clone()?;
            let rx = rx.clone();
            let projections = planes.clone();
            workers.push(
                thread::Builder::new()
                    .name(format!("pmoe-io-{n}"))
                    .spawn(move || {
                        loop {
                            let Ok((Key(layer, id), slot)) = ({ rx.lock().unwrap().recv() }) else {
                                break;
                            };
                            let mut data = slot.content.lock().unwrap();
                            let start = Instant::now();
                            data.error =
                                fill(&file, &projections[layer], id, packed, &mut data.bytes)
                                    .err()
                                    .map(|e| e.to_string());
                            data.elapsed = start.elapsed();
                            data.ready = true;
                            slot.ready.notify_all();
                        }
                    })?,
            );
        }
        let ghost_step = planes.iter().map(|p| vec![0u64; p[0].planes()]).collect();
        let ghost_hits = planes.iter().map(|p| vec![0u16; p[0].planes()]).collect();
        Ok(Self {
            sender: Some(sender),
            workers,
            capacity,
            stride,
            entries: HashMap::new(),
            lookahead: vec![Lookahead::default(); layers],
            layer_counts: vec![0; layers],
            layer_steps: vec![0; layers],
            ghost_step,
            ghost_hits,
            layer_recent: vec![0; layers],
            tick: 0,
            planes,
            packed,
        })
    }
    pub fn capacity(&self) -> usize {
        self.capacity
    }
    pub fn bytes_per_slot(&self) -> usize {
        self.stride
    }
    pub fn is_packed(&self) -> bool {
        self.packed
    }
    /// Advance a layer's step counter and refresh its 64-step active working-set
    /// estimate so eviction adapts smoothly between compact decode and agent phase shifts.
    pub fn begin_layer(&mut self, layer: usize) {
        if layer >= self.layer_steps.len() {
            return;
        }
        self.lookahead[layer].advance();
        let step = self.layer_steps[layer] + 1;
        self.layer_steps[layer] = step;
        if step.is_multiple_of(GHOST_WINDOW) {
            for h in &mut self.ghost_hits[layer] {
                *h >>= 1;
            }
        }
        let cutoff = step.saturating_sub(GHOST_WINDOW);
        self.layer_recent[layer] = self.ghost_step[layer]
            .iter()
            .filter(|&&s| s > cutoff)
            .count();
    }
    pub fn request(&mut self, key: Key) -> Result<Lease> {
        self.schedule(key, false)?
            .context("all expert slots are pinned")
    }
    pub fn prefetch(&mut self, key: Key) -> Result<bool> {
        if self.entries.contains_key(&key) {
            return Ok(false);
        }
        let state = self.lookahead.get(key.0).context("invalid layer")?;
        if state.limit.is_some_and(|n| state.queued.len() >= n) {
            return Ok(false);
        }
        if self.schedule(key, true)?.is_none() {
            return Ok(false);
        }
        self.lookahead[key.0].queued.push(key.1);
        Ok(true)
    }
    fn eviction_score(&self, key: Key, e: &Entry, quota: usize) -> u64 {
        if e.predicted {
            return e.referenced.saturating_sub(self.capacity as u64);
        }
        let recent = self.layer_recent[key.0];
        let low = quota.saturating_add(24);
        let high = quota.saturating_add(80);
        // Compact working set -> keep frequent hot experts; phase shift -> pure recency.
        let freq_scale = if recent <= low {
            16u64
        } else if recent >= high {
            0u64
        } else {
            16 * (high - recent) as u64 / (high - low) as u64
        };
        let freq = self.ghost_hits[key.0][key.1].max(e.uses as u16).min(16) as u64;
        // Scale bonus above one full token sweep (~layers * 8 ticks) so hot experts
        // survive loop wrap-around even when capacity < layers * 8.
        let sweep = (self.capacity.max(self.layer_counts.len() * 8)) as u64;
        let bonus = (sweep * freq * freq_scale) / (4 * 16);
        e.referenced.saturating_add(bonus)
    }
    fn pick_victim(&self, target_layer: usize) -> Option<Key> {
        let layers = self.layer_counts.len().max(1);
        let quota = (self.capacity / layers).max(1);
        let mut over_quota: Option<(Key, u64)> = None;
        let mut same_layer: Option<(Key, u64)> = None;
        let mut any_layer: Option<(Key, u64)> = None;
        for (&k, e) in &self.entries {
            if Arc::strong_count(&e.slot) != 1 {
                continue;
            }
            let score = self.eviction_score(k, e, quota);
            let update = |best: &mut Option<(Key, u64)>| {
                if best.is_none_or(|(_, s)| score < s) {
                    *best = Some((k, score));
                }
            };
            if self.layer_counts[k.0] > quota {
                update(&mut over_quota);
            }
            if k.0 == target_layer {
                update(&mut same_layer);
            }
            update(&mut any_layer);
        }
        over_quota.or(same_layer).or(any_layer).map(|(k, _)| k)
    }
    fn schedule(&mut self, key: Key, predict: bool) -> Result<Option<Lease>> {
        let p = self.planes.get(key.0).context("invalid layer")?;
        ensure!(key.1 < p[0].planes(), "invalid expert");
        self.tick += 1;
        if !predict {
            self.lookahead[key.0].demand(key.1);
            let step = self.layer_steps[key.0].max(1);
            self.ghost_step[key.0][key.1] = step;
            let h = &mut self.ghost_hits[key.0][key.1];
            *h = h.saturating_add(1).min(32);
        }
        if let Some(e) = self.entries.get_mut(&key) {
            let predicted = e.predicted;
            e.referenced = self.tick;
            e.predicted = false;
            e.uses = e.uses.saturating_add(1);
            return Ok(Some(Lease {
                slot: e.slot.clone(),
                hit: true,
                predicted,
            }));
        }
        let size = p.iter().map(Tensor::plane_size).sum();
        let mut bytes = if self.entries.len() == self.capacity {
            let Some(victim) = self.pick_victim(key.0) else {
                return Ok(None);
            };
            let old = self.entries.remove(&victim).unwrap();
            self.layer_counts[victim.0] -= 1;
            Arc::try_unwrap(old.slot)
                .ok()
                .unwrap()
                .content
                .into_inner()
                .unwrap()
                .bytes
        } else {
            pmoe_metal::Buffer::new(self.stride)?
        };
        bytes.resize(size);
        let slot = Arc::new(Slot {
            content: Mutex::new(Content {
                bytes,
                ready: false,
                error: None,
                elapsed: Duration::ZERO,
            }),
            ready: Condvar::new(),
        });
        self.sender
            .as_ref()
            .unwrap()
            .send((key, slot.clone()))
            .map_err(|_| anyhow::anyhow!("expert worker stopped"))?;
        self.entries.insert(
            key,
            Entry {
                slot: slot.clone(),
                referenced: self.tick,
                predicted: predict,
                uses: if predict { 0 } else { 1 },
            },
        );
        self.layer_counts[key.0] += 1;
        Ok(Some(Lease {
            slot,
            hit: false,
            predicted: false,
        }))
    }
}
impl Drop for Ring {
    fn drop(&mut self) {
        drop(self.sender.take());
        for t in self.workers.drain(..) {
            let _ = t.join();
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lookahead_limits_waste_and_recovers() {
        let mut state = Lookahead::default();
        for _ in 0..3 {
            state.queued.extend(0..8);
            state.advance();
            state.demand(0);
            state.demand(0);
        }
        state.advance();
        assert_eq!(state.limit, Some(1));
        state.demand(1);
        assert_eq!(state.useful, 0);
        for _ in 0..24 {
            state.queued.push(2);
            state.advance();
            state.demand(2);
        }
        state.advance();
        assert_eq!(state.limit, None);
    }
    #[test]
    fn per_layer_eviction_prevents_loop_thrashing() {
        // Simulate 4 layers x 8 experts/step = 32 requests/step with capacity = 24
        // (6 slots/layer). Flat LRU would achieve 0% hits on repeated hot experts;
        // per-layer residency retains each layer's 4 hot experts across tokens.
        let capacity = 24usize;
        let layers = 4usize;
        let mut ring = Ring {
            sender: None,
            workers: vec![],
            capacity,
            stride: 64,
            entries: HashMap::new(),
            lookahead: vec![Lookahead::default(); layers],
            layer_counts: vec![0; layers],
            layer_steps: vec![0; layers],
            ghost_step: vec![vec![0; 256]; layers],
            ghost_hits: vec![vec![0; 256]; layers],
            layer_recent: vec![0; layers],
            tick: 0,
            planes: Arc::new(vec![]),
            packed: false,
        };
        let make_slot = || {
            Arc::new(Slot {
                content: Mutex::new(Content {
                    bytes: pmoe_metal::Buffer::new(64).unwrap(),
                    ready: true,
                    error: None,
                    elapsed: Duration::ZERO,
                }),
                ready: Condvar::new(),
            })
        };
        let mut hits = 0usize;
        let mut reqs = 0usize;
        for step in 0..10usize {
            for layer in 0..layers {
                ring.begin_layer(layer);
                // 4 hot experts (0..4) + 4 cold rotating experts per layer.
                let batch = [
                    0,
                    1,
                    2,
                    3,
                    10 + (step * 4) % 40,
                    11 + (step * 4) % 40,
                    12 + (step * 4) % 40,
                    13 + (step * 4) % 40,
                ];
                let mut pinned = Vec::new();
                for eid in batch {
                    let key = Key(layer, eid);
                    ring.tick += 1;
                    ring.ghost_step[layer][eid] = ring.layer_steps[layer];
                    ring.ghost_hits[layer][eid] =
                        ring.ghost_hits[layer][eid].saturating_add(1).min(32);
                    if step >= 2 {
                        reqs += 1;
                    }
                    if let Some(e) = ring.entries.get_mut(&key) {
                        e.referenced = ring.tick;
                        e.uses += 1;
                        if step >= 2 {
                            hits += 1;
                        }
                        pinned.push(e.slot.clone());
                    } else {
                        if ring.entries.len() == ring.capacity {
                            let victim = ring.pick_victim(layer).expect("unpinned victim");
                            ring.entries.remove(&victim);
                            ring.layer_counts[victim.0] -= 1;
                        }
                        let slot = make_slot();
                        pinned.push(slot.clone());
                        ring.entries.insert(
                            key,
                            Entry {
                                slot,
                                referenced: ring.tick,
                                predicted: false,
                                uses: 1,
                            },
                        );
                        ring.layer_counts[layer] += 1;
                    }
                }
                drop(pinned);
            }
        }
        assert!(
            hits * 100 / reqs >= 45,
            "expected >=45% hit rate on hot experts, got {hits}/{reqs}"
        );
    }
    #[test]
    #[ignore = "requires original and packed Qwen4"]
    fn pinned_prefetch() -> Result<()> {
        let src = Archive::open(std::env::var("PMOE_GGUF")?)?;
        let packed = Archive::open(std::env::var("PMOE_PACKED")?)?;
        let mut a = Ring::new(&src, 40, 4 << 20, 2)?;
        let mut b = Ring::new(&packed, 40, 4 << 20, 3)?;
        let mut pinned = Vec::new();
        for n in 0..a.capacity() {
            let key = Key(n, 255 - n);
            assert!(b.prefetch(key)?);
            let x = a.request(key)?;
            let y = b.request(key)?;
            assert!(y.predicted);
            let data = x.read(|r| r.to_vec())?.0;
            assert!(y.read(|r| r == data)?.0);
            pinned.push(x);
        }
        assert!(a.request(Key(39, 0)).is_err());
        drop(pinned);
        let _ = a.request(Key(39, 0))?.read(|_| ())?;
        Ok(())
    }
}
