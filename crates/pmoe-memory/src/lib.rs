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
    dirty: Vec<bool>,
    state: Vec<f32>,
    hashes: Vec<[u8; 32]>,
    pub next_greedy: Option<u32>,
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
            dirty: vec![],
            state: vec![0.; STATE],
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
        self.dirty.clear();
        self.hashes.clear();
        self.next_greedy = None;
        self.tokens.clear();
        self.state.fill(0.);
    }
    pub fn allocated(&self) -> usize {
        self.state.len() * 4 + self.pages.len() * PAGE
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
    pub fn delta(&mut self, i: usize) -> (&mut [f32], &mut [f32]) {
        assert!(i < 30);
        let at = i * (DELTA + CONV);
        self.state[at..at + DELTA + CONV].split_at_mut(DELTA)
    }
    pub fn ple(&mut self) -> &mut [f32] {
        &mut self.state[STATE - PLE..]
    }
    fn offset(layer: usize, t: usize) -> usize {
        assert!(layer < 10);
        (layer * PAGE_TOKENS + t % PAGE_TOKENS) * ROW
    }
    pub fn store(&mut self, layer: usize, k: &[f32], v: &[f32], raw: &[f32]) -> Result<()> {
        let pos = self.pos();
        ensure!(pos < self.capacity, "context full");
        let page = pos / PAGE_TOKENS;
        if page == self.pages.len() {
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
        let pos = self.pos();
        ensure!(pos % 4 == 3, "incomplete pool");
        let page = pos / PAGE_TOKENS;
        let o = Self::offset(layer, pos) + 4 * HEAD + INDEX;
        ensure!(page < self.pages.len(), "no raw keys");
        self.dirty[page] = true;
        encode_q4(x, &mut Arc::make_mut(&mut self.pages[page])[o..o + INDEX])
    }
    fn row(&self, layer: usize, t: usize) -> &[u8] {
        assert!(t <= self.pos());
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
}
