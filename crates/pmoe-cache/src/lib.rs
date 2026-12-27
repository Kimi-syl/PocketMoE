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
pub struct Ring {
    sender: Option<mpsc::SyncSender<Job>>,
    workers: Vec<thread::JoinHandle<()>>,
    capacity: usize,
    stride: usize,
    entries: HashMap<Key, Entry>,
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
        Ok(Self {
            sender: Some(sender),
            workers,
            capacity,
            stride,
            entries: HashMap::new(),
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
    pub fn request(&mut self, key: Key) -> Result<Lease> {
        self.schedule(key, false)?
            .context("all expert slots are pinned")
    }
    pub fn prefetch(&mut self, key: Key) -> Result<bool> {
        if self.entries.contains_key(&key) {
            return Ok(false);
        }
        Ok(self.schedule(key, true)?.is_some())
    }
    fn schedule(&mut self, key: Key, predict: bool) -> Result<Option<Lease>> {
        let p = self.planes.get(key.0).context("invalid layer")?;
        ensure!(key.1 < p[0].planes(), "invalid expert");
        self.tick += 1;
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
            // Penalize speculative entries and give frequently used experts a
            // bounded retention bonus. Only the ring owns an evictable slot.
            let victim = self
                .entries
                .iter()
                .filter(|(_, e)| Arc::strong_count(&e.slot) == 1)
                .min_by_key(|(_, e)| {
                    e.referenced.saturating_add(if e.predicted {
                        0
                    } else {
                        self.capacity as u64 * (1 + e.uses.min(4) as u64) / 4
                    })
                })
                .map(|(k, _)| *k);
            let Some(victim) = victim else {
                return Ok(None);
            };
            let old = self.entries.remove(&victim).unwrap();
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
