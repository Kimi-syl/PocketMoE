//! Bounded asynchronous expert storage. In-flight reads and live leases pin
//! their slot. A slot cannot be recycled while a consumer still holds it.
use anyhow::{Context, Result, bail, ensure};
use pmoe_format::{Archive, Tensor, read_at};
use std::{
    collections::{HashMap, VecDeque},
    fs::File,
    sync::{Arc, Condvar, Mutex},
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
/// The flag records whether the job counts against the prefetch
/// concurrency cap; a promoted job is demand work from then on.
type Job = (Key, Arc<Slot>, bool);
#[derive(Default)]
struct QueueState {
    demand: VecDeque<Job>,
    prefetch: VecDeque<Job>,
    closed: bool,
    active_prefetch: usize,
}
/// Workers always pop a demand miss before any queued lookahead read, and
/// at most `workers - 1` of them run lookahead reads at once, so a demand
/// miss never waits for every worker to finish a speculative read first.
/// The state is bounded by the cache capacity: every queued job already
/// owns a slot.
struct WorkQueue {
    state: Mutex<QueueState>,
    ready: Condvar,
    prefetch_cap: usize,
}
impl Default for WorkQueue {
    fn default() -> Self {
        Self {
            state: Mutex::default(),
            ready: Condvar::new(),
            prefetch_cap: usize::MAX,
        }
    }
}
impl WorkQueue {
    fn new(workers: usize) -> Self {
        Self {
            prefetch_cap: workers.saturating_sub(1).max(1),
            ..Self::default()
        }
    }
    fn submit(&self, job: (Key, Arc<Slot>), demand: bool) -> Result<()> {
        let mut state = self.state.lock().unwrap();
        if state.closed {
            bail!("expert worker stopped");
        }
        let job = (job.0, job.1, demand);
        if demand {
            state.demand.push_back(job);
        } else {
            state.prefetch.push_back(job);
        }
        self.ready.notify_one();
        Ok(())
    }
    /// A demanded expert whose lookahead read is still queued must not wait
    /// behind the remaining speculative reads: move it to the demand queue.
    /// Returns false when the read is already running or already resident.
    fn promote(&self, key: Key) -> bool {
        let mut state = self.state.lock().unwrap();
        let Some(at) = state.prefetch.iter().position(|job| job.0 == key) else {
            return false;
        };
        let mut job = state.prefetch.remove(at).unwrap();
        job.2 = true;
        state.demand.push_back(job);
        self.ready.notify_one();
        true
    }
    fn poll(&self, state: &mut QueueState) -> Option<Job> {
        if let Some(job) = state.demand.pop_front() {
            return Some(job);
        }
        if state.active_prefetch < self.prefetch_cap
            && let Some(job) = state.prefetch.pop_front()
        {
            state.active_prefetch += 1;
            return Some(job);
        }
        None
    }
    #[cfg(test)]
    fn try_next(&self) -> Option<Job> {
        self.poll(&mut self.state.lock().unwrap())
    }
    fn next(&self) -> Option<Job> {
        let mut state = self.state.lock().unwrap();
        loop {
            if let Some(job) = self.poll(&mut state) {
                return Some(job);
            }
            // Queued lookahead above the cap still drains after close: a
            // finishing worker calls done(), which wakes a waiter here.
            if state.closed && state.prefetch.is_empty() {
                return None;
            }
            state = self.ready.wait(state).unwrap();
        }
    }
    fn done(&self, demand: bool) {
        if demand {
            return;
        }
        let mut state = self.state.lock().unwrap();
        state.active_prefetch = state.active_prefetch.saturating_sub(1);
        self.ready.notify_one();
    }
    fn close(&self) {
        self.state.lock().unwrap().closed = true;
        self.ready.notify_all();
    }
}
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
    fn demand(&mut self, id: usize) -> bool {
        if let Some(i) = self.active.iter().position(|&x| x == id) {
            self.active.swap_remove(i);
            self.useful += 1;
            return true;
        }
        false
    }
}
pub struct Ring {
    lookahead: Vec<Lookahead>,
    queue: Option<Arc<WorkQueue>>,
    workers: Vec<thread::JoinHandle<()>>,
    capacity: usize,
    ceiling: usize,
    stride: usize,
    entries: Vec<HashMap<usize, Entry>>,
    resident: usize,
    // Lowest score including pins. A dropped lease must become eligible
    // without an explicit notification or a cache-wide scan.
    minima: Vec<Option<(u64, usize)>>,
    layer_steps: Vec<u64>,
    ghost_step: Vec<Vec<u64>>,
    ghost_hits: Vec<Vec<u16>>,
    layer_recent: Vec<usize>,
    tick: u64,
    planes: Arc<Vec<[Tensor; 3]>>,
    packed: bool,
    // Online prerouter (Edge0-style routing prediction, learned on device
    // instead of trained offline): cooc[(layer * experts + cur) * experts
    // + next] counts how often expert `next` at layer+1 followed expert
    // `cur` at layer in single-token decode. Saturating u8 with periodic
    // halving keeps it at ~2.6 MiB for 40 layers x 256 experts and lets
    // stale phase-shift patterns fade.
    experts: usize,
    cooc: Vec<u8>,
    cooc_updates: Vec<u32>,
    pending: Vec<Vec<usize>>,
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
        let queue = Arc::new(WorkQueue::new(threads));
        let packed = archive.packed;
        let mut workers = Vec::new();
        for n in 0..threads {
            let file = archive.file.try_clone()?;
            let queue = queue.clone();
            let projections = planes.clone();
            workers.push(
                thread::Builder::new()
                    .name(format!("pmoe-io-{n}"))
                    .spawn(move || {
                        while let Some((Key(layer, id), slot, demand)) = queue.next() {
                            let mut data = slot.content.lock().unwrap();
                            let start = Instant::now();
                            data.error =
                                fill(&file, &projections[layer], id, packed, &mut data.bytes)
                                    .err()
                                    .map(|e| e.to_string());
                            data.elapsed = start.elapsed();
                            data.ready = true;
                            slot.ready.notify_all();
                            drop(data);
                            queue.done(demand);
                        }
                    })?,
            );
        }
        let ghost_step = planes.iter().map(|p| vec![0u64; p[0].planes()]).collect();
        let ghost_hits = planes.iter().map(|p| vec![0u16; p[0].planes()]).collect();
        let experts = planes.iter().map(|p| p[0].planes()).max().unwrap_or(0);
        let pairs = layers.saturating_sub(1);
        Ok(Self {
            experts,
            cooc: vec![0; pairs * experts * experts],
            cooc_updates: vec![0; pairs],
            pending: vec![Vec::new(); layers],
            queue: Some(queue),
            workers,
            capacity,
            ceiling: capacity,
            stride,
            entries: (0..layers).map(|_| HashMap::new()).collect(),
            resident: 0,
            minima: vec![None; layers],
            lookahead: vec![Lookahead::default(); layers],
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
    pub fn max_capacity(&self) -> usize {
        self.ceiling
    }
    pub fn resident(&self) -> usize {
        self.resident
    }
    /// Change the working set within the original allocation budget. Slots
    /// borrowed by a worker or active projection stay alive until released.
    pub fn resize(&mut self, slots: usize) {
        let desired = slots.clamp(1, self.ceiling);
        if desired != self.capacity {
            self.capacity = desired;
            // Both quota and frequency bonus depend on the current budget.
            self.minima.fill(None);
        }
        self.trim();
    }
    fn trim(&mut self) {
        while self.resident > self.capacity {
            let Some(key) = self.pick_victim(0) else {
                break;
            };
            self.remove(key);
        }
    }
    pub fn bytes_per_slot(&self) -> usize {
        self.stride
    }
    pub fn is_packed(&self) -> bool {
        self.packed
    }
    /// Advance a layer's step counter and refresh its 64-step active working-set
    /// estimate so eviction adapts smoothly between compact decode and agent phase shifts.
    /// Returns the number of predictions issued for this visit.
    pub fn begin_layer(&mut self, layer: usize) -> usize {
        if layer >= self.layer_steps.len() {
            return 0;
        }
        // A prior pressure notification may have found pinned I/O slots.
        self.trim();
        self.lookahead[layer].advance();
        self.minima[layer] = None;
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
        self.lookahead[layer].active.len()
    }
    pub fn request(&mut self, key: Key) -> Result<Lease> {
        self.schedule(key, false)?
            .context("all expert slots are pinned")
    }
    /// Reserve already-resident members before any miss can recycle one.
    /// Keep the caller's router order even when misses are interleaved.
    pub fn request_batch(
        &mut self,
        layer: usize,
        ids: impl IntoIterator<Item = usize>,
    ) -> Result<Vec<Lease>> {
        ensure!(layer < self.entries.len(), "invalid layer");
        let ids = ids.into_iter();
        let mut pending = Vec::with_capacity(ids.size_hint().0);
        for id in ids {
            let pinned = self.entries[layer]
                .contains_key(&id)
                .then(|| self.request(Key(layer, id)))
                .transpose()?;
            pending.push((id, pinned));
        }
        pending
            .into_iter()
            .map(|(id, lease)| lease.map_or_else(|| self.request(Key(layer, id)), Ok))
            .collect()
    }

    pub fn prefetch(&mut self, key: Key) -> Result<bool> {
        if self
            .entries
            .get(key.0)
            .context("invalid layer")?
            .contains_key(&key.1)
        {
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
    /// Record the experts actually selected at `layer` for one token.
    /// Only single-token selections (<= 8 experts) train the prerouter:
    /// batch unique sets mix several tokens and would teach noise.
    /// Observing layer 0 starts a new token and drops stale pending state.
    pub fn observe_experts(&mut self, layer: usize, ids: &[usize]) {
        if layer >= self.pending.len() || ids.iter().any(|&id| id >= self.experts) {
            return;
        }
        if ids.len() > 8 {
            // Batch visit: do not train, and do not let a stale single-token
            // pending set steer this batch's prefetch ranking.
            if layer == 0 {
                for p in &mut self.pending {
                    p.clear();
                }
            } else {
                self.pending[layer - 1].clear();
                self.pending[layer].clear();
            }
            return;
        }
        if layer == 0 {
            for p in &mut self.pending {
                p.clear();
            }
        } else if !self.pending[layer - 1].is_empty() {
            let pair = layer - 1;
            let e = self.experts;
            let base = pair * e * e;
            let mut prev = std::mem::take(&mut self.pending[pair]);
            for &cur in &prev {
                for &next in ids {
                    let cell = &mut self.cooc[base + cur * e + next];
                    *cell = cell.saturating_add(1);
                }
            }
            self.cooc_updates[pair] += 1;
            if self.cooc_updates[pair] >= 1024 {
                self.cooc_updates[pair] = 0;
                for cell in &mut self.cooc[base..base + e * e] {
                    *cell >>= 1;
                }
            }
            // Keep the allocation: this runs once per layer per token,
            // between two GPU commands.
            prev.clear();
            self.pending[pair] = prev;
        }
        self.pending[layer].clear();
        self.pending[layer].extend_from_slice(ids);
    }
    /// Rank next-layer prefetch candidates. Score combines the aggregated
    /// router probability across the batch (frequency and confidence, not
    /// first-token order) with the learned co-occurrence bonus from the
    /// current layer's selected experts. Candidates outside the router
    /// top set can surface via co-occurrence alone. Issuance order matters:
    /// the adaptive lookahead limit truncates from the tail.
    pub fn rank_prefetch(&self, layer: usize, logits: &[Vec<f32>], limit: usize) -> Vec<usize> {
        if layer == 0 || layer >= self.pending.len() || limit == 0 || self.experts == 0 {
            return Vec::new();
        }
        let mut scores = vec![0f32; self.experts];
        // One exp per logit: ranking runs on the CPU between the router
        // readback and the MoE dispatch, while the GPU is idle.
        let mut exps = vec![0f32; self.experts];
        for row in logits {
            let peak = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            if !peak.is_finite() {
                continue;
            }
            let mut sum = 0f64;
            for (exp, &v) in exps.iter_mut().zip(row) {
                *exp = (v - peak).exp();
                sum += *exp as f64;
            }
            if sum <= 0.0 {
                continue;
            }
            for (score, exp) in scores.iter_mut().zip(&exps[..row.len().min(self.experts)]) {
                *score += (*exp as f64 / sum) as f32;
            }
        }
        // Normalise by batch size so the co-occurrence weight is comparable
        // for single-token decode and verify batches.
        if !logits.is_empty() {
            for score in &mut scores {
                *score /= logits.len() as f32;
            }
        }
        let prev = &self.pending[layer - 1];
        if !prev.is_empty() && prev.len() <= 8 {
            let e = self.experts;
            let base = (layer - 1) * e * e;
            // Bonus saturates with evidence: count/(count+8) averaged over
            // the current experts, weighted above a typical top router
            // probability only when the pattern is well established.
            const BETA: f32 = 0.35;
            // Current-expert outer: each co-occurrence row is read
            // sequentially instead of striding by the expert count. The
            // per-candidate addition order is unchanged.
            let mut bonus = vec![0f32; e];
            for &cur in prev {
                for (acc, &count) in bonus
                    .iter_mut()
                    .zip(&self.cooc[base + cur * e..base + (cur + 1) * e])
                {
                    let count = count as f32;
                    *acc += count / (count + 8.0);
                }
            }
            for (score, acc) in scores.iter_mut().zip(bonus) {
                *score += BETA * acc / prev.len() as f32;
            }
        }
        // Only the issued prefix matters. The comparator is a total order,
        // so partitioning then sorting the prefix matches a full sort.
        let mut ranked: Vec<usize> = (0..self.experts).collect();
        let by_score = |&a: &usize, &b: &usize| scores[b].total_cmp(&scores[a]).then(a.cmp(&b));
        if limit < self.experts {
            ranked.select_nth_unstable_by(limit, by_score);
            ranked.truncate(limit);
        }
        ranked.sort_unstable_by(by_score);
        ranked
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
        let freq = self.ghost_hits[key.0][key.1]
            .max(e.uses.min(16) as u16)
            .min(16) as u64;
        // Scale bonus above one full token sweep (~layers * 8 ticks) so hot experts
        // survive loop wrap-around even when capacity < layers * 8.
        let sweep = (self.capacity.max(self.entries.len() * 8)) as u64;
        let bonus = (sweep * freq * freq_scale) / (4 * 16);
        e.referenced.saturating_add(bonus)
    }
    fn candidate(&mut self, layer: usize, quota: usize) -> Option<(u64, usize, usize)> {
        let entries = &self.entries[layer];
        if let Some((score, id)) = self.minima[layer]
            && Arc::strong_count(&entries[&id].slot) == 1
        {
            return Some((score, layer, id));
        }
        let mut minimum = None;
        let mut available = None;
        for (&id, e) in entries {
            let score = self.eviction_score(Key(layer, id), e, quota);
            if minimum.is_none_or(|m| (score, id) < m) {
                minimum = Some((score, id));
            }
            if available.is_none_or(|a| (score, layer, id) < a) && Arc::strong_count(&e.slot) == 1 {
                available = Some((score, layer, id));
            }
        }
        self.minima[layer] = minimum;
        available
    }

    fn pick_victim(&mut self, target: usize) -> Option<Key> {
        let layers = self.entries.len();
        let quota = (self.capacity / layers).max(1);
        // First search only layers above quota. Typically the next best
        // choice is in the requesting layer. Visit all others only if pinned.
        let mut best = None;
        for layer in 0..layers {
            if self.entries[layer].len() > quota
                && let Some(c) = self.candidate(layer, quota)
                && best.is_none_or(|b| c < b)
            {
                best = Some(c);
            }
        }
        let (_, layer, id) = best
            .or_else(|| self.candidate(target, quota))
            .or_else(|| (0..layers).filter_map(|l| self.candidate(l, quota)).min())?;
        Some(Key(layer, id))
    }
    fn remove(&mut self, key: Key) -> Entry {
        self.minima[key.0] = None;
        self.resident -= 1;
        self.entries[key.0].remove(&key.1).unwrap()
    }
    fn insert(&mut self, key: Key, entry: Entry) {
        self.minima[key.0] = None;
        self.resident += 1;
        let previous = self.entries[key.0].insert(key.1, entry);
        debug_assert!(previous.is_none());
    }
    fn schedule(&mut self, key: Key, predict: bool) -> Result<Option<Lease>> {
        let p = self.planes.get(key.0).context("invalid layer")?;
        ensure!(key.1 < p[0].planes(), "invalid expert");
        self.tick += 1;
        if !predict {
            let step = self.layer_steps[key.0].max(1);
            self.ghost_step[key.0][key.1] = step;
            let h = &mut self.ghost_hits[key.0][key.1];
            *h = h.saturating_add(1).min(32);
        }
        self.minima[key.0] = None;
        if let Some(e) = self.entries[key.0].get_mut(&key.1) {
            // Only count a timely prediction if the slot survived until use.
            // A stale prediction still counts as an ordinary resident hit.
            let predicted = e.predicted && self.lookahead[key.0].demand(key.1);
            let promote = e.predicted;
            e.referenced = self.tick;
            e.predicted = false;
            e.uses = e.uses.saturating_add(1);
            let lease = Lease {
                slot: e.slot.clone(),
                hit: true,
                predicted,
            };
            if promote && let Some(queue) = &self.queue {
                queue.promote(key);
            }
            return Ok(Some(lease));
        }
        let size = p.iter().map(Tensor::plane_size).sum();
        let slot = if self.resident >= self.capacity {
            let Some(victim) = self.pick_victim(key.0) else {
                return Ok(None);
            };
            // An unpinned victim has neither an I/O worker nor an active
            // consumer. Reuse its allocation, mutex and condition variable.
            let mut slot = self.remove(victim).slot;
            let data = Arc::get_mut(&mut slot).unwrap().content.get_mut().unwrap();
            data.bytes.resize(size);
            data.error = None;
            data.ready = false;
            data.elapsed = Duration::ZERO;
            slot
        } else {
            let mut bytes = pmoe_metal::Buffer::new(self.stride)?;
            bytes.resize(size);
            Arc::new(Slot {
                content: Mutex::new(Content {
                    bytes,
                    ready: false,
                    error: None,
                    elapsed: Duration::ZERO,
                }),
                ready: Condvar::new(),
            })
        };
        self.queue
            .as_ref()
            .context("expert worker stopped")?
            .submit((key, slot.clone()), !predict)?;
        self.insert(
            key,
            Entry {
                slot: slot.clone(),
                referenced: self.tick,
                predicted: predict,
                uses: if predict { 0 } else { 1 },
            },
        );
        Ok(Some(Lease {
            slot,
            hit: false,
            predicted: false,
        }))
    }
}
impl Drop for Ring {
    fn drop(&mut self) {
        if let Some(queue) = self.queue.take() {
            queue.close();
        }
        for t in self.workers.drain(..) {
            let _ = t.join();
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn demand_reads_overtake_queued_prefetch() {
        let queue = WorkQueue::default();
        let slot = make_slot();
        for id in 0..6 {
            queue.submit((Key(0, id), slot.clone()), false).unwrap();
        }
        queue.submit((Key(1, 3), slot.clone()), true).unwrap();
        queue.submit((Key(1, 4), slot.clone()), true).unwrap();
        let mut order = Vec::new();
        for _ in 0..8 {
            order.push(queue.next().unwrap().0);
        }
        assert_eq!(
            order,
            [
                Key(1, 3),
                Key(1, 4),
                Key(0, 0),
                Key(0, 1),
                Key(0, 2),
                Key(0, 3),
                Key(0, 4),
                Key(0, 5),
            ]
        );
        queue.close();
        assert!(queue.next().is_none());
        assert!(queue.submit((Key(2, 0), slot), true).is_err());
    }
    #[test]
    fn demanded_prefetch_is_promoted_ahead_of_queued_lookahead() {
        let queue = WorkQueue::default();
        let slot = make_slot();
        for id in 0..6 {
            queue.submit((Key(1, id), slot.clone()), false).unwrap();
        }
        // Expert 4 was prefetched for this layer but its read has not
        // started; demanding it must not wait behind experts 0..4.
        assert!(queue.promote(Key(1, 4)));
        assert!(!queue.promote(Key(1, 4)));
        assert!(!queue.promote(Key(2, 0)));
        let first = queue.next().unwrap();
        assert_eq!(first.0, Key(1, 4));
        assert!(first.2, "promoted job counts as demand, not lookahead");
        let rest: Vec<_> = (0..5).map(|_| queue.next().unwrap().0).collect();
        assert_eq!(
            rest,
            [Key(1, 0), Key(1, 1), Key(1, 2), Key(1, 3), Key(1, 5)]
        );
    }
    #[test]
    fn lookahead_leaves_a_worker_for_demand() {
        let slot = make_slot();
        let queue = WorkQueue::new(4);
        for id in 0..6 {
            queue.submit((Key(1, id), slot.clone()), false).unwrap();
        }
        // Three workers may run lookahead; the fourth stays available.
        for id in 0..3 {
            assert_eq!(queue.try_next().unwrap().0, Key(1, id));
        }
        assert!(queue.try_next().is_none());
        queue.submit((Key(2, 0), slot.clone()), true).unwrap();
        assert_eq!(queue.try_next().unwrap().0, Key(2, 0));
        assert!(queue.try_next().is_none());
        queue.done(false);
        assert_eq!(queue.try_next().unwrap().0, Key(1, 3));
        // A single worker still makes lookahead progress when idle.
        let queue = WorkQueue::new(1);
        queue.submit((Key(1, 0), slot.clone()), false).unwrap();
        queue.submit((Key(1, 1), slot), false).unwrap();
        assert_eq!(queue.try_next().unwrap().0, Key(1, 0));
        assert!(queue.try_next().is_none());
        queue.done(false);
        assert_eq!(queue.try_next().unwrap().0, Key(1, 1));
    }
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
        assert!(!state.demand(1));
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
    fn prerouter_cold_start_matches_router_and_learns_cooccurrence() {
        let mut ring = sample_ring(64, 4);
        // Router strongly prefers experts 10..18 at layer 1; expert 200 is
        // ranked far below the prefetch width.
        let mut logits = vec![0f32; 256];
        for (i, v) in logits.iter_mut().enumerate().take(18).skip(10) {
            *v = 4.0 - (i - 10) as f32 * 0.1;
        }
        let cold = ring.rank_prefetch(1, std::slice::from_ref(&logits), 8);
        assert_eq!(cold, (10..18).collect::<Vec<_>>());
        // Teach: layer 0 experts {1,2} are always followed by layer 1
        // expert 200 (the transform between layers hides this from the
        // next router applied to the current hidden state).
        for _ in 0..40 {
            ring.observe_experts(0, &[1, 2]);
            ring.observe_experts(1, &[200, 11, 12]);
        }
        ring.observe_experts(0, &[1, 2]);
        let ranked = ring.rank_prefetch(1, std::slice::from_ref(&logits), 8);
        // 11/12 are both learned and router-preferred, so they lead; 200
        // surfaces from below the router width into the issued set.
        assert!(
            ranked
                .iter()
                .position(|&id| id == 200)
                .is_some_and(|p| p < 3),
            "learned expert must surface: {ranked:?}"
        );
        assert!(ranked.contains(&10) && !ranked.contains(&17));
        // A different current set gets no bonus for 200.
        ring.observe_experts(0, &[50, 51]);
        let other = ring.rank_prefetch(1, std::slice::from_ref(&logits), 8);
        assert!(!other.contains(&200));
    }
    #[test]
    fn prerouter_batch_aggregation_beats_first_token_order() {
        let ring = sample_ring(64, 4);
        // Token A prefers 10, tokens B/C/D prefer 20. First-token order
        // would issue 10 first; aggregated probability must rank 20 first.
        let row = |hot: usize| {
            let mut v = vec![0f32; 256];
            v[hot] = 3.0;
            v
        };
        let ranked = ring.rank_prefetch(1, &[row(10), row(20), row(20), row(20)], 4);
        assert_eq!(ranked[0], 20);
    }
    #[test]
    fn prerouter_usefulness_simulation() {
        // Synthetic decode: next-layer truth is a fixed function of the
        // current experts plus router-visible experts. Measure how many of
        // the 8 issued prefetches are actually demanded, router-only vs
        // learned, after warmup.
        let mut ring = sample_ring(64, 4);
        let truth = |cur: &[usize]| -> Vec<usize> {
            let mut t: Vec<usize> = cur.iter().map(|&c| (c * 37 + 11) % 256).collect();
            t.extend([10, 11, 12, 13]);
            t.truncate(8);
            t
        };
        let mut logits = vec![0f32; 256];
        for (i, v) in logits.iter_mut().enumerate().take(18).skip(10) {
            *v = 4.0 - (i - 10) as f32 * 0.1;
        }
        let (mut cold_useful, mut learned_useful, mut issued) = (0usize, 0usize, 0usize);
        for step in 0..200usize {
            let cur: Vec<usize> = (0..4).map(|k| (step * 13 + k * 29) % 64).collect();
            let want = truth(&cur);
            if step < 100 {
                ring.observe_experts(0, &cur);
                ring.observe_experts(1, &want);
            } else {
                let cold: Vec<usize> = (10..18).collect();
                ring.observe_experts(0, &cur);
                let ranked = ring.rank_prefetch(1, std::slice::from_ref(&logits), 8);
                cold_useful += cold.iter().filter(|id| want.contains(id)).count();
                learned_useful += ranked.iter().filter(|id| want.contains(id)).count();
                issued += 8;
                ring.observe_experts(1, &want);
            }
        }
        assert!(
            learned_useful > cold_useful,
            "learned {learned_useful} vs router-only {cold_useful} of {issued}"
        );
    }
    fn sample_ring(capacity: usize, layers: usize) -> Ring {
        Ring {
            queue: None,
            workers: vec![],
            capacity,
            ceiling: capacity,
            stride: 64,
            entries: (0..layers).map(|_| HashMap::new()).collect(),
            resident: 0,
            minima: vec![None; layers],
            lookahead: vec![Lookahead::default(); layers],
            layer_steps: vec![0; layers],
            ghost_step: vec![vec![0; 256]; layers],
            ghost_hits: vec![vec![0; 256]; layers],
            layer_recent: vec![0; layers],
            tick: 0,
            planes: Arc::new(vec![]),
            packed: false,
            experts: 256,
            cooc: vec![0; layers.saturating_sub(1) * 256 * 256],
            cooc_updates: vec![0; layers.saturating_sub(1)],
            pending: vec![Vec::new(); layers],
        }
    }
    fn make_slot() -> Arc<Slot> {
        Arc::new(Slot {
            content: Mutex::new(Content {
                bytes: pmoe_metal::Buffer::new(64).unwrap(),
                ready: true,
                error: None,
                elapsed: Duration::ZERO,
            }),
            ready: Condvar::new(),
        })
    }

    fn scan(ring: &Ring, target: usize) -> Option<Key> {
        let quota = (ring.capacity / ring.entries.len()).max(1);
        let mut best = None;
        for (layer, entries) in ring.entries.iter().enumerate() {
            let rank = if entries.len() > quota {
                0
            } else if layer == target {
                1
            } else {
                2
            };
            for (&id, entry) in entries {
                if Arc::strong_count(&entry.slot) == 1 {
                    let item = (
                        rank,
                        ring.eviction_score(Key(layer, id), entry, quota),
                        layer,
                        id,
                    );
                    if best.is_none_or(|b| item < b) {
                        best = Some(item);
                    }
                }
            }
        }
        best.map(|(_, _, layer, id)| Key(layer, id))
    }

    fn fill_test_cache(capacity: usize, layers: usize) -> Ring {
        let mut ring = sample_ring(capacity, layers);
        for i in 0..capacity {
            ring.insert(
                Key(i % layers, i / layers),
                Entry {
                    slot: make_slot(),
                    referenced: i as u64 + 1,
                    predicted: i % 7 == 0,
                    uses: (i % 23) as u32,
                },
            );
        }
        ring
    }

    #[test]
    fn resize_keeps_live_pins_and_rebuilds_eviction_scores() {
        let mut ring = fill_test_cache(161, 7);
        for layer in 0..7 {
            assert_eq!(ring.pick_victim(layer), scan(&ring, layer));
        }
        let pins: Vec<_> = ring.entries.iter().map(|e| e[&0].slot.clone()).collect();
        ring.resize(83);
        assert_eq!(ring.resident(), 83);
        for layer in 0..7 {
            assert_eq!(ring.pick_victim(layer), scan(&ring, layer));
        }
        ring.resize(2);
        assert_eq!(ring.capacity(), 2);
        assert_eq!(ring.resident(), 7);
        assert!(ring.pick_victim(0).is_none());
        for (i, pin) in pins.iter().enumerate() {
            assert!(Arc::ptr_eq(pin, &ring.entries[i][&0].slot));
        }
        drop(pins);
        ring.begin_layer(0);
        assert_eq!(ring.resident(), 2);
        ring.resize(usize::MAX);
        assert_eq!(ring.capacity(), 161);
        assert_eq!(ring.resident(), 2);
        assert_eq!(ring.pick_victim(1), scan(&ring, 1));
    }

    #[test]
    fn victim_matches_full_scan_across_pins_and_score_changes() {
        let mut ring = fill_test_cache(83, 7);
        let mut pins = Vec::new();
        for step in 0..512 {
            let target = step % 7;
            ring.begin_layer(target);
            assert_eq!(ring.pick_victim(target), scan(&ring, target));
            let key = ring.pick_victim(target).unwrap();
            pins.push(ring.entries[key.0][&key.1].slot.clone());
            assert_eq!(ring.pick_victim(target), scan(&ring, target));
            if step % 8 == 7 {
                pins.clear();
                assert_eq!(ring.pick_victim(target), scan(&ring, target));
            }
            let other = ring.pick_victim(target).unwrap();
            let mut e = ring.remove(other);
            e.referenced = step as u64 + 91;
            e.predicted = false;
            ring.insert(other, e);
        }
    }

    #[test]
    #[ignore = "cache selection timing, excludes I/O"]
    fn eviction_timing() {
        let mut expected = None;
        for full in [true, false] {
            let mut ring = fill_test_cache(3251, 40);
            let start = Instant::now();
            let mut sum = 0usize;
            for step in 0..4096 {
                let target = (step / 4) % 40;
                ring.minima[target] = None;
                let k = if full {
                    scan(&ring, target)
                } else {
                    ring.pick_victim(target)
                }
                .unwrap();
                sum += std::hint::black_box(k.1 * 40 + k.0);
                let mut e = ring.remove(k);
                e.referenced = 5000 + step as u64;
                e.predicted = false;
                e.uses = 1;
                ring.insert(k, e);
            }
            assert_eq!(*expected.get_or_insert(sum), sum);
            eprintln!(
                "cache full_scan={full} ns_per_pick={} sum={sum}",
                start.elapsed().as_nanos() / 4096
            );
        }
    }
    #[test]
    fn per_layer_eviction_prevents_loop_thrashing() {
        // Simulate 4 layers x 8 experts/step = 32 requests/step with capacity = 24
        // (6 slots/layer). Flat LRU would achieve 0% hits on repeated hot experts;
        // per-layer residency retains each layer's 4 hot experts across tokens.
        let capacity = 24usize;
        let layers = 4usize;
        let mut ring = sample_ring(capacity, layers);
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
                    ring.minima[layer] = None;
                    if let Some(e) = ring.entries[layer].get_mut(&eid) {
                        e.referenced = ring.tick;
                        e.uses += 1;
                        if step >= 2 {
                            hits += 1;
                        }
                        pinned.push(e.slot.clone());
                    } else {
                        if ring.resident == ring.capacity {
                            let victim = ring.pick_victim(layer).expect("unpinned victim");
                            ring.remove(victim);
                        }
                        let slot = make_slot();
                        pinned.push(slot.clone());
                        ring.insert(
                            key,
                            Entry {
                                slot,
                                referenced: ring.tick,
                                predicted: false,
                                uses: 1,
                            },
                        );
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
        // Miss first, oldest resident second. The latter must not be evicted.
        let mut tiny = Ring::new(&packed, 1, 2 * a.bytes_per_slot(), 1)?;
        let cap = tiny.capacity();
        for id in 0..cap {
            tiny.request(Key(0, id))?.read(|_| ())?;
        }
        let batch = tiny.request_batch(0, [cap, 0])?;
        assert!(!batch[0].hit && batch[1].hit);
        assert!(batch[0].read(|r| r[..128].to_vec())?.0 != batch[1].read(|r| r[..128].to_vec())?.0);
        let mut b = Ring::new(&packed, 40, 4 << 20, 3)?;
        let mut pinned = Vec::new();
        for n in 0..a.capacity() {
            let key = Key(n, 255 - n);
            assert!(b.prefetch(key)?);
            assert_eq!(b.begin_layer(key.0), 1);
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
