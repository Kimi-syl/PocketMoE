//! One writer per session directory. Publish immutable pages first, then
//! atomically replace the manifest containing the recurrent state. A crash
//! before the rename leaves the previous epoch fully readable.
use super::*;
use anyhow::Context;
use std::{
    collections::HashSet,
    fs::{self, File},
    io::{Read, Write},
    path::{Path, PathBuf},
};
use tempfile::NamedTempFile;

const MAGIC: &[u8; 8] = b"PMOEST02";
const HEADER: usize = 8 + 32 + 8 + 4 + 4 + 4;
pub struct Checkpoint {
    dir: PathBuf,
    model: [u8; 32],
}
#[derive(Debug)]
pub struct SaveStats {
    pub pages_written: usize,
    pub bytes_written: usize,
    pub pruned: usize,
}
fn page_name(hash: &[u8; 32]) -> String {
    format!("page-{}.q4", blake3::Hash::from_bytes(*hash).to_hex())
}
fn flush_directory(dir: &Path) -> Result<()> {
    #[cfg(unix)]
    File::open(dir)?.sync_all()?;
    #[cfg(not(unix))]
    let _ = dir;
    Ok(())
}
impl Checkpoint {
    pub fn new(path: impl AsRef<Path>, model: [u8; 32]) -> Self {
        Self {
            dir: path.as_ref().join("pmoe-state-v1"),
            model,
        }
    }
    pub fn save(&self, seq: &mut Sequence, epoch: u64) -> Result<SaveStats> {
        ensure!(
            seq.pages.len() == seq.pos().div_ceil(PAGE_TOKENS),
            "uncommitted attention state"
        );
        fs::create_dir_all(&self.dir)?;
        let mut stats = SaveStats {
            pages_written: 0,
            bytes_written: 0,
            pruned: 0,
        };
        let mut active = HashSet::new();
        for (i, bytes) in seq.pages.iter().enumerate() {
            if seq.dirty[i] {
                seq.hashes[i] = *blake3::hash(bytes).as_bytes();
            }
            let name = page_name(&seq.hashes[i]);
            let dest = self.dir.join(&name);
            active.insert(name);
            if !dest.try_exists()? {
                let mut file = NamedTempFile::new_in(&self.dir)?;
                file.write_all(bytes)?;
                file.as_file().sync_all()?;
                file.persist_noclobber(&dest)?;
                stats.pages_written += 1;
                stats.bytes_written += PAGE;
            } else {
                ensure!(dest.metadata()?.len() == PAGE as u64, "damaged page");
            }
        }
        flush_directory(&self.dir)?;
        let mut file = NamedTempFile::new_in(&self.dir)?;
        let mut hasher = blake3::Hasher::new();
        let mut write = |data: &[u8]| -> Result<()> {
            hasher.update(data);
            file.write_all(data)?;
            Ok(())
        };
        write(MAGIC)?;
        write(&self.model)?;
        write(&epoch.to_le_bytes())?;
        write(&(seq.capacity as u32).to_le_bytes())?;
        write(&(seq.pos() as u32).to_le_bytes())?;
        write(&seq.next_greedy.unwrap_or(u32::MAX).to_le_bytes())?;
        for key in &seq.hashes {
            write(key)?;
        }
        let mut buf = Vec::with_capacity(1 << 20);
        for id in &seq.tokens {
            buf.extend(id.to_le_bytes());
        }
        write(&buf)?;
        for block in seq.state.iter().flat_map(|s| s.chunks(1 << 18)) {
            buf.clear();
            for val in block {
                buf.extend(val.to_le_bytes());
            }
            write(&buf)?;
        }
        file.write_all(hasher.finalize().as_bytes())?;
        file.as_file().sync_all()?;
        stats.bytes_written += file.as_file().metadata()?.len() as usize;
        file.persist(self.dir.join("current.pstate"))?;
        flush_directory(&self.dir)?;
        seq.dirty.fill(false);
        // Only unlink stale pages belonging to this dedicated session directory.
        for entry in fs::read_dir(&self.dir)? {
            let entry = entry?;
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if active.contains(name.as_ref()) {
                continue;
            }
            if let Some(hex) = name
                .strip_prefix("page-")
                .and_then(|n| n.strip_suffix(".q4"))
                && hex.len() == 64
                && hex.bytes().all(|b| b.is_ascii_hexdigit())
                && entry.file_type()?.is_file()
                && fs::remove_file(entry.path()).is_ok()
            {
                stats.pruned += 1;
            }
        }
        Ok(stats)
    }
    pub fn restore(&self) -> Result<(Sequence, u64)> {
        self.load(None, None)?.context("checkpoint not available")
    }
    /// Capacity is a limit, not part of a token's recurrent or KV state.
    /// Validate a new limit against the saved depth before allocating pages.
    pub fn restore_with_capacity(&self, capacity: usize) -> Result<(Sequence, u64)> {
        self.load(Some(capacity), None)?
            .context("checkpoint exceeds requested capacity")
    }
    /// Prefix comparison precedes the large matrix and page reads. Successful
    /// candidates still pass the complete manifest and page integrity checks.
    pub fn restore_prefix(
        &self,
        capacity: usize,
        prompt: &[u32],
    ) -> Result<Option<(Sequence, u64)>> {
        self.load(Some(capacity), Some(prompt))
    }
    pub fn exists(&self) -> bool {
        self.dir.join("current.pstate").is_file()
    }
    fn load(
        &self,
        requested: Option<usize>,
        prompt: Option<&[u32]>,
    ) -> Result<Option<(Sequence, u64)>> {
        let mut f = File::open(self.dir.join("current.pstate"))?;
        let mut header = [0; HEADER];
        f.read_exact(&mut header)?;
        ensure!(
            &header[..8] == MAGIC && header[8..40] == self.model,
            "wrong checkpoint or model"
        );
        let epoch = u64::from_le_bytes(header[40..48].try_into()?);
        let capacity = u32::from_le_bytes(header[48..52].try_into()?) as usize;
        let count = u32::from_le_bytes(header[52..56].try_into()?) as usize;
        ensure!(
            count <= capacity && (1..=MAX_CTX).contains(&capacity),
            "invalid checkpoint depth"
        );
        let n = count.div_ceil(PAGE_TOKENS);
        let len = HEADER + n * 32 + count * 4 + STATE * 4 + 32;
        ensure!(f.metadata()?.len() == len as u64, "checkpoint truncated");
        let mut h = blake3::Hasher::new();
        h.update(&header);
        let new_capacity = requested.unwrap_or(capacity);
        ensure!(
            (1..=MAX_CTX).contains(&new_capacity),
            "invalid context capacity"
        );
        if count > new_capacity || prompt.is_some_and(|ids| count > ids.len()) {
            return Ok(None);
        }
        let next = u32::from_le_bytes(header[56..60].try_into()?);
        ensure!(next == u32::MAX || next < 248320, "invalid next token");
        if prompt.is_some_and(|ids| count == ids.len() && next == u32::MAX) {
            return Ok(None);
        }
        let mut hashes = vec![[0u8; 32]; n];
        f.read_exact(hashes.as_flattened_mut())?;
        h.update(hashes.as_flattened());
        let mut buf = vec![0; 1 << 20];
        let data = &mut buf[..count * 4];
        f.read_exact(data)?;
        h.update(data);
        let mut tokens = Vec::with_capacity(count);
        for (index, word) in data.chunks_exact(4).enumerate() {
            let id = u32::from_le_bytes(word.try_into()?);
            ensure!(id < 248320, "token outside Qwen4 vocabulary");
            if prompt.is_some_and(|ids| ids[index] != id) {
                return Ok(None);
            }
            tokens.push(id);
        }
        let mut seq = Sequence::new(new_capacity)?;
        seq.tokens = tokens;
        seq.hashes = hashes;
        seq.next_greedy = (next != u32::MAX).then_some(next);
        for block in seq.state.iter_mut().flat_map(|s| s.chunks_mut(1 << 18)) {
            let data = &mut buf[..block.len() * 4];
            f.read_exact(data)?;
            h.update(data);
            for (val, word) in block.iter_mut().zip(data.chunks_exact(4)) {
                *val = f32::from_le_bytes(word.try_into()?);
            }
        }
        let mut digest = [0; 32];
        f.read_exact(&mut digest)?;
        ensure!(
            h.finalize().as_bytes() == &digest,
            "checkpoint checksum mismatch"
        );
        for key in &seq.hashes {
            let path = self.dir.join(page_name(key));
            let mut page =
                File::open(&path).with_context(|| format!("opening {}", path.display()))?;
            ensure!(page.metadata()?.len() == PAGE as u64, "truncated page");
            let mut data = vec![0; PAGE];
            page.read_exact(&mut data)?;
            ensure!(blake3::hash(&data).as_bytes() == key, "invalid page hash");
            seq.pages.push(Arc::new(data));
            seq.dirty.push(false);
        }
        Ok(Some((seq, epoch)))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn recover_and_compact() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let cp = Checkpoint::new(dir.path(), [9; 32]);
        let mut seq = Sequence::new(512)?;
        for id in 0..65 {
            seq.store(0, &[1.; 512], &[2.; 512], &[id as f32; 128])?;
            seq.commit_token(id)?;
        }
        seq.ple()[4] = 0.25;
        seq.delta(29).0[927] = 123.5;
        assert_eq!(cp.save(&mut seq, 6)?.pages_written, 2);
        // A partially written future generation must never supersede 'current'.
        fs::write(cp.dir.join("manifest.partial"), b"bad")?;
        let mut longer = seq.tokens().to_vec();
        longer.push(76);
        assert!(cp.restore_prefix(64, &longer)?.is_none());
        assert!(cp.restore_with_capacity(64).is_err());
        assert!(cp.restore_prefix(128, seq.tokens())?.is_none()); // missing next token
        let (mut grown, _) = cp.restore_prefix(4096, &longer)?.unwrap();
        assert_eq!(grown.capacity(), 4096);
        assert_eq!(grown.tokens(), seq.tokens());
        assert_eq!(grown.delta(29).0[927], 123.5);
        drop(grown);
        let (smaller, _) = cp.restore_with_capacity(65)?;
        assert_eq!(smaller.capacity(), 65);
        assert_eq!(smaller.tokens(), seq.tokens());
        drop(smaller);
        let (mut recovered, epoch) = cp.restore()?;
        assert_eq!(epoch, 6);
        assert_eq!(seq.tokens(), recovered.tokens());
        assert_eq!(recovered.delta(29).0[927], 123.5);
        assert_eq!(recovered.ple()[4], 0.25);
        assert_eq!(recovered.index(0, 64, false)[0], 64.);
        assert!(Checkpoint::new(dir.path(), [8; 32]).restore().is_err());
        recovered.store(0, &[0.; 512], &[0.; 512], &[9.; 128])?;
        recovered.commit_token(0)?;
        let stats = cp.save(&mut recovered, 6)?;
        assert_eq!((stats.pages_written, stats.pruned), (1, 1));
        recovered.reset();
        assert_eq!(cp.save(&mut recovered, 7)?.pruned, 2);
        assert_eq!(cp.restore()?.1, 7);
        let f = fs::OpenOptions::new()
            .write(true)
            .open(cp.dir.join("current.pstate"))?;
        f.set_len(1024)?;
        assert!(cp.restore().is_err());
        Ok(())
    }
}
