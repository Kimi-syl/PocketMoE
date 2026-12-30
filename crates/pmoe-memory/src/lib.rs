//! Qwen4 sequence memory. The attention and index rows are allocated together
//! in 64-token pages. DeltaNet and the convolution histories stay in FP32.
use anyhow::{Result, ensure};
use pmoe_quant::{Kind, encode_q4};
use std::sync::Arc;
mod checkpoint;
pub use checkpoint::{Checkpoint, SaveStats};
pub const MAX_CTX: usize = 98_304;
pub const PAGE_TOKENS: usize = 64;
const HEAD: usize = 256 * 18 / 32;
const INDEX: usize = 128 * 18 / 32;
const ROW: usize = HEAD * 4 + INDEX * 2;
const PAGE: usize = PAGE_TOKENS * 10 * ROW;
const DELTA: usize = 32 * 128 * 128;
const CONV: usize = 8192 * 3;
const PLE: usize = 8192 * 9;
pub const STATE: usize = (DELTA + CONV) * 30 + PLE;
#[derive(Clone)]
pub struct Sequence {
    capacity: usize,
    tokens: Vec<u32>,
    pages: Vec<Arc<Vec<u8>>>,
    // Pool keys are 2,880 bytes apart in the checkpoint-compatible pages.
    // Materialize a dense prefix lazily for the sparse index scan. At most
    // 16.875 MiB at 98,304 tokens across ten layers, never serialized.
    pools: [Vec<[u8; INDEX]>; 10],
    dirty: Vec<bool>,
    // Thirty live Delta states, then PLE. Checkpoints always use this order.
    state: Vec<pmoe_metal::FloatBuffer>,
    // One spare is reused by every layer. It is never included in a checkpoint.
    spare: Option<pmoe_metal::FloatBuffer>,
    hashes: Vec<[u8; 32]>,
    pub next_greedy: Option<u32>,
}
/// Rollback storage for a single speculative pass. Each Delta layer is
/// visited once. A successful GPU command leaves the old allocation in the
/// spare, so retaining it costs a swap. CPU fallback updates in place and
/// saves just that layer. Keeping this separate from Sequence avoids writing
/// scratch storage to checkpoints and cloning it with agent prefixes.
#[derive(Default)]
pub struct RecurrentSnapshot {
    state: Vec<pmoe_metal::FloatBuffer>,
    saved: u32,
}
impl RecurrentSnapshot {
    pub fn begin(&mut self, seq: &Sequence) -> Result<()> {
        if self.state.is_empty() {
            self.state = seq
                .state
                .iter()
                .map(|s| pmoe_metal::FloatBuffer::zeros(s.len()))
                .collect::<Result<_>>()?;
        }
        self.saved = 0;
        self.state[30].copy_from_slice(&seq.state[30]);
        Ok(())
    }
    pub fn before_cpu(&mut self, seq: &Sequence, slot: usize) {
        assert!(slot < 30 && self.saved & (1 << slot) == 0);
        self.state[slot].copy_from_slice(&seq.state[slot]);
        self.saved |= 1 << slot;
    }
    /// Must immediately follow a committed update, before reusing the spare.
    pub fn after_gpu(&mut self, seq: &mut Sequence, slot: usize) {
        assert!(slot < 30 && self.saved & (1 << slot) == 0);
        let old = seq
            .spare
            .as_mut()
            .expect("committed GPU state needs a spare");
        std::mem::swap(&mut self.state[slot], old);
        self.saved |= 1 << slot;
    }
    pub fn complete(&self) -> bool {
        self.saved == (1 << 30) - 1
    }
    /// Restores only touched layers, also safe on a partial pass (e.g. I/O failure).
    pub fn restore(&mut self, seq: &mut Sequence) {
        for i in 0..=30 {
            if i == 30 || self.saved & (1 << i) != 0 {
                std::mem::swap(&mut self.state[i], &mut seq.state[i]);
            }
        }
        self.saved = 0;
    }
}

impl Sequence {
    pub fn new(capacity: usize) -> Result<Self> {
        ensure!(
            (1..=MAX_CTX).contains(&capacity),
            "context must be 1..={MAX_CTX}"
        );
        Ok(Self {
            capacity,
            tokens: vec![],
            pages: vec![],
            pools: std::array::from_fn(|_| Vec::new()),
            dirty: vec![],
            state: (0..30)
                .map(|_| pmoe_metal::FloatBuffer::zeros(DELTA + CONV))
                .chain(std::iter::once_with(|| pmoe_metal::FloatBuffer::zeros(PLE)))
                .collect::<Result<_>>()?,
            spare: pmoe_metal::active()
                .then(|| pmoe_metal::FloatBuffer::zeros(DELTA + CONV))
                .transpose()?,
            hashes: vec![],
            next_greedy: None,
        })
    }
    pub fn capacity(&self) -> usize {
        self.capacity
    }
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }
    pub fn pos(&self) -> usize {
        self.tokens.len()
    }
    pub fn lcp(&self, incoming: &[u32]) -> usize {
        self.tokens
            .iter()
            .zip(incoming)
            .take_while(|(x, y)| x == y)
            .count()
    }
    pub fn append_suffix<'a>(&self, incoming: &'a [u32]) -> Option<&'a [u32]> {
        incoming.strip_prefix(self.tokens.as_slice())
    }
    pub fn reset(&mut self) {
        self.pages.clear();
        self.release_pool_cache();
        self.dirty.clear();
        self.hashes.clear();
        self.next_greedy = None;
        self.tokens.clear();
        for state in &mut self.state {
            state.fill(0.);
        }
    }
    pub fn allocated(&self) -> usize {
        (STATE + self.spare.as_ref().map_or(0, |s| s.len())) * 4
            + self.pages.len() * PAGE
            + self
                .pools
                .iter()
                .map(|v| v.capacity() * INDEX)
                .sum::<usize>()
    }
    pub fn commit_token(&mut self, id: u32) -> Result<()> {
        ensure!(
            self.pos() < self.capacity && self.pos() / PAGE_TOKENS < self.pages.len(),
            "missing current page"
        );
        self.tokens.push(id);
        self.next_greedy = None;
        Ok(())
    }
    pub fn commit_tokens(&mut self, ids: &[u32]) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        let end = self.pos() + ids.len();
        ensure!(
            end <= self.capacity && (end - 1) / PAGE_TOKENS < self.pages.len(),
            "missing current page"
        );
        self.tokens.extend_from_slice(ids);
        self.next_greedy = None;
        Ok(())
    }
    pub fn snapshot_state(&self, dst: &mut Vec<f32>) {
        dst.clear();
        dst.reserve(STATE);
        for state in &self.state {
            dst.extend_from_slice(state);
        }
    }
    pub fn restore_state(&mut self, src: &[f32]) {
        assert_eq!(src.len(), STATE);
        for (state, block) in self.state.iter_mut().zip(src.chunks(DELTA + CONV)) {
            state.copy_from_slice(block);
        }
    }
    /// Roll back KV/indexer pages and token history from `written_end` to `new_pos`.
    /// Callers must separately restore recurrent state to `new_pos`.
    pub fn rollback(&mut self, new_pos: usize, written_end: usize) {
        assert!(new_pos <= self.tokens.len() && new_pos <= written_end);
        self.tokens.truncate(new_pos);
        self.next_greedy = None;
        let keep_pages = new_pos.div_ceil(PAGE_TOKENS);
        self.pages.truncate(keep_pages);
        for rows in &mut self.pools {
            rows.truncate(new_pos / 4);
        }
        self.dirty.truncate(keep_pages);
        self.hashes.truncate(keep_pages);
        if keep_pages > 0 {
            let clear_end = written_end.min(keep_pages * PAGE_TOKENS);
            if new_pos < clear_end {
                let page_idx = keep_pages - 1;
                let page = Arc::make_mut(&mut self.pages[page_idx]);
                for layer in 0..10 {
                    for t in new_pos..clear_end {
                        let o = Self::offset(layer, t);
                        page[o..o + ROW].fill(0);
                    }
                }
                self.dirty[page_idx] = true;
            }
        }
    }
    pub fn delta(&mut self, i: usize) -> (&mut [f32], &mut [f32]) {
        assert!(i < 30);
        self.state[i].split_at_mut(DELTA)
    }
    /// Disjoint heads and histories for parallel speculative state repair.
    pub fn deltas_mut(&mut self) -> impl Iterator<Item = (&mut [f32], &mut [f32])> {
        self.state[..30].iter_mut().map(|s| s.split_at_mut(DELTA))
    }
    pub fn delta_update(&mut self, i: usize) -> Option<pmoe_metal::DeltaUpdate<'_>> {
        assert!(i < 30);
        let staged = self.spare.as_mut()?;
        Some(pmoe_metal::DeltaUpdate::new(&mut self.state[i], staged))
    }
    pub fn ple(&mut self) -> &mut [f32] {
        &mut self.state[30]
    }
    fn offset(layer: usize, t: usize) -> usize {
        assert!(layer < 10);
        (layer * PAGE_TOKENS + t % PAGE_TOKENS) * ROW
    }
    pub fn store(&mut self, layer: usize, k: &[f32], v: &[f32], raw: &[f32]) -> Result<()> {
        self.store_at(layer, self.pos(), k, v, raw)
    }
    pub fn store_at(
        &mut self,
        layer: usize,
        pos: usize,
        k: &[f32],
        v: &[f32],
        raw: &[f32],
    ) -> Result<()> {
        ensure!(pos < self.capacity, "context full");
        let page = pos / PAGE_TOKENS;
        while page >= self.pages.len() {
            self.pages.push(Arc::new(vec![0; PAGE]));
            self.dirty.push(true);
            self.hashes.push([0; 32]);
        }
        let o = Self::offset(layer, pos);
        let row = &mut Arc::make_mut(&mut self.pages[page])[o..o + ROW];
        encode_q4(k, &mut row[..2 * HEAD])?;
        encode_q4(v, &mut row[2 * HEAD..4 * HEAD])?;
        encode_q4(raw, &mut row[4 * HEAD..4 * HEAD + INDEX])?;
        self.dirty[page] = true;
        Ok(())
    }
    pub fn store_pool(&mut self, layer: usize, x: &[f32]) -> Result<()> {
        self.store_pool_at(layer, self.pos(), x)
    }
    pub fn store_pool_at(&mut self, layer: usize, pos: usize, x: &[f32]) -> Result<()> {
        ensure!(pos % 4 == 3, "incomplete pool");
        let page = pos / PAGE_TOKENS;
        let o = Self::offset(layer, pos) + 4 * HEAD + INDEX;
        ensure!(page < self.pages.len(), "no raw keys");
        self.dirty[page] = true;
        let dst = &mut Arc::make_mut(&mut self.pages[page])[o..o + INDEX];
        encode_q4(x, dst)?;
        if let Some(existing) = self.pools[layer].get_mut(pos / 4) {
            existing.copy_from_slice(dst);
        }
        Ok(())
    }
    pub fn release_pool_cache(&mut self) {
        self.pools = std::array::from_fn(|_| Vec::new());
    }
    /// Only complete pools are eligible. Call after storing all new rows for
    /// this layer. The caller supplies its causal prefix for each query.
    pub fn packed_pools(&mut self, layer: usize, count: usize) -> Result<&[[u8; INDEX]]> {
        ensure!(
            layer < 10
                && count <= self.capacity / 4
                && count <= self.pages.len() * (PAGE_TOKENS / 4),
            "invalid pooled key prefix"
        );
        let rows = &mut self.pools[layer];
        if rows.len() < count {
            // Avoid overallocating a full power of two on the last growth.
            let size = (rows.len() * 2).max(count).min(self.capacity / 4);
            if rows.capacity() < count {
                rows.reserve_exact(size - rows.len());
            }
            for i in rows.len()..count {
                let t = i * 4 + 3;
                let o = Self::offset(layer, t) + 4 * HEAD + INDEX;
                rows.push(
                    self.pages[t / PAGE_TOKENS][o..o + INDEX]
                        .try_into()
                        .unwrap(),
                );
            }
        }
        Ok(&rows[..count])
    }
    fn row(&self, layer: usize, t: usize) -> &[u8] {
        assert!(t / PAGE_TOKENS < self.pages.len());
        let o = Self::offset(layer, t);
        &self.pages[t / PAGE_TOKENS][o..o + ROW]
    }
    pub fn index(&self, layer: usize, t: usize, pooled: bool) -> [f32; 128] {
        let start = 4 * HEAD + usize::from(pooled) * INDEX;
        let mut x = [0.; 128];
        Kind::Q4_0
            .decode(&self.row(layer, t)[start..start + INDEX], &mut x)
            .unwrap();
        x
    }
    pub fn kv_row(&self, layer: usize, t: usize) -> &[u8] {
        &self.row(layer, t)[..4 * HEAD]
    }
    pub fn kv(&self, layer: usize, t: usize, head: usize, value: bool) -> &[u8] {
        assert!(head < 2);
        let start = HEAD * (head + 2 * usize::from(value));
        &self.row(layer, t)[start..start + HEAD]
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mixed_verification_restores_by_swap_and_reuses_buffers() -> Result<()> {
        let mut seq = Sequence::new(1)?;
        seq.spare = Some(pmoe_metal::FloatBuffer::zeros(DELTA + CONV)?);
        let mut snap = RecurrentSnapshot::default();
        for i in 0..=30 {
            seq.state[i].fill(i as f32 + 0.25);
        }
        for end in [0, 17, 30, 30] {
            snap.begin(&seq)?;
            seq.ple().fill(-1.);
            for slot in 0..end {
                if slot % 2 == 0 {
                    let before = seq.state[slot].as_ptr();
                    let staged = seq.spare.as_mut().unwrap();
                    staged.fill(-2.);
                    std::mem::swap(staged, &mut seq.state[slot]);
                    snap.after_gpu(&mut seq, slot);
                    assert_eq!(before, snap.state[slot].as_ptr());
                } else {
                    // A failed GPU command may have left a dirty spare.
                    seq.spare.as_mut().unwrap().fill(f32::NAN);
                    snap.before_cpu(&seq, slot);
                    seq.state[slot].fill(-3.);
                }
            }
            assert_eq!(snap.complete(), end == 30);
            snap.restore(&mut seq);
            for (i, block) in seq.state.iter().enumerate() {
                assert!(block.iter().all(|&v| v == i as f32 + 0.25));
            }
        }
        Ok(())
    }
    #[test]
    fn pages_and_prefix() -> Result<()> {
        let mut seq = Sequence::new(MAX_CTX)?;
        for id in 0..65 {
            seq.store(0, &[-1.; 512], &[2.; 512], &[id as f32; 128])?;
            seq.commit_token(id)?;
        }
        assert_eq!(seq.index(0, 64, false)[0], 64.);
        assert_eq!(seq.index(0, 63, false)[0], 63.);
        assert_eq!(seq.allocated(), STATE * 4 + 2 * PAGE);
        assert_eq!(seq.lcp(&[0, 1, 2, 8]), 3);
        assert_eq!(seq.append_suffix(&[0, 1, 2, 8]), None);
        assert_eq!(MAX_CTX / PAGE_TOKENS * PAGE, 675 << 20);
        Ok(())
    }
    #[test]
    fn packed_pool_prefix_tracks_rewrites_and_rewind() -> Result<()> {
        let mut seq = Sequence::new(128)?;
        let row = |v: f32| [v; 128];
        for t in 0..72 {
            seq.store_at(2, t, &[0.; 512], &[0.; 512], &row(0.))?;
            if t % 4 == 3 {
                seq.store_pool_at(2, t, &row(t as f32))?;
            }
            seq.commit_token(7)?;
        }
        let before = seq.allocated();
        let original = seq.packed_pools(2, 18)?.to_vec();
        assert!(seq.allocated() > before);
        seq.store_pool_at(2, 67, &row(-3.))?;
        let expected = seq.index(2, 67, true);
        let mut decoded = [0.; 128];
        Kind::Q4_0.decode(&seq.packed_pools(2, 18)?[16], &mut decoded)?;
        assert_eq!(decoded, expected);
        assert_ne!(seq.packed_pools(2, 18)?[16], original[16]);
        seq.rollback(66, 72);
        assert_eq!(seq.packed_pools(2, 16)?, &original[..16]);
        assert_eq!(seq.pools[2].len(), 16);
        seq.store_pool_at(2, 67, &row(67.))?;
        assert_eq!(seq.packed_pools(2, 17)?, &original[..17]);
        seq.release_pool_cache();
        assert_eq!(seq.allocated(), before);
        assert_eq!(seq.packed_pools(2, 17)?, &original[..17]);
        assert!(seq.packed_pools(2, 33).is_err());
        seq.reset();
        assert!(seq.packed_pools(2, 1).is_err());
        Ok(())
    }
    #[test]
    fn rollback_restores_exact_pages() -> Result<()> {
        let mut a = Sequence::new(512)?;
        let mut b = Sequence::new(512)?;
        for id in 0..66 {
            a.store(0, &[1.; 512], &[2.; 512], &[id as f32; 128])?;
            a.commit_token(id)?;
            b.store_at(0, id as usize, &[1.; 512], &[2.; 512], &[id as f32; 128])?;
            b.commit_token(id)?;
        }
        let mut snap = Vec::new();
        b.snapshot_state(&mut snap);
        // Simulate 4 speculative tokens where only 1 is accepted.
        for offset in 0..4usize {
            let pos = 66 + offset;
            b.store_at(0, pos, &[3.; 512], &[4.; 512], &[pos as f32; 128])?;
        }
        b.commit_tokens(&[100, 101, 102, 103])?;
        b.rollback(67, 70);
        b.restore_state(&snap);
        a.store(0, &[3.; 512], &[4.; 512], &[66.; 128])?;
        a.commit_token(100)?;
        assert_eq!(a.tokens(), b.tokens());
        assert_eq!(a.pages.len(), b.pages.len());
        for (pa, pb) in a.pages.iter().zip(&b.pages) {
            assert_eq!(pa.as_slice(), pb.as_slice());
        }
        Ok(())
    }
}
