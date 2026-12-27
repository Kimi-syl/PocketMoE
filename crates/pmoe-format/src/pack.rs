use super::*;
use std::io::Write;
use tempfile::NamedTempFile;

fn expert_layer(name: &str) -> Option<usize> {
    let mut s = name.split('.');
    if s.next()? != "blk" {
        return None;
    }
    let layer = s.next()?.parse().ok()?;
    match (s.next()?, s.next()?, s.next()) {
        ("ffn_gate_exps" | "ffn_up_exps" | "ffn_down_exps", "weight", None) => Some(layer),
        _ => None,
    }
}
impl Archive {
    // The original GGUF header is retained verbatim. The physical layout is
    // deterministic from the names and dimensions, so no second index is trusted.
    pub(super) fn layout(&self) -> Result<(BTreeMap<String, Tensor>, u64)> {
        let mut layers = std::collections::BTreeSet::new();
        let mut result = self.tensors.clone();
        let mut pos = ALIGN + self.header_len;
        for (name, t) in &mut result {
            if let Some(i) = expert_layer(name) {
                layers.insert(i);
                continue;
            }
            pos = align(pos, ALIGN)?;
            t.offset = pos;
            pos = pos.checked_add(t.bytes as u64).context("dense overflow")?;
        }
        ensure!(
            !layers.is_empty(),
            "expected routed expert tensors on shard one"
        );
        for i in layers {
            let p = self.expert(i)?;
            let size = p
                .iter()
                .try_fold(0u64, |n, t| n.checked_add(t.plane_size() as u64))
                .context("expert overflow")?;
            let stride = align(size, ALIGN)?;
            let start = align(pos, ALIGN)?;
            pos = start;
            for k in ["gate", "up", "down"] {
                let name = format!("blk.{i}.ffn_{k}_exps.weight");
                let t = result.get_mut(&name).context("missing projection")?;
                t.offset = pos;
                t.stride = stride;
                pos = pos
                    .checked_add(t.plane_size() as u64)
                    .context("projection overflow")?;
            }
            pos = start
                .checked_add(
                    stride
                        .checked_mul(p[0].planes() as u64)
                        .context("stride overflow")?,
                )
                .context("archive overflow")?;
        }
        Ok((result, pos))
    }
}
fn stream_hash(file: &File, end: u64) -> Result<blake3::Hash> {
    let mut buf = vec![0; 4 << 20];
    let mut h = blake3::Hasher::new();
    let mut offset = ALIGN;
    while offset < end {
        let len = buf.len().min((end - offset) as usize);
        read_at(file, offset, &mut buf[..len])?;
        h.update(&buf[..len]);
        offset += len as u64;
    }
    Ok(h.finalize())
}
pub fn verify(path: impl AsRef<Path>) -> Result<Archive> {
    let archive = Archive::open(path)?;
    ensure!(archive.packed, "expected packed archive");
    let mut hash = [0; 32];
    read_at(&archive.file, 8, &mut hash)?;
    ensure!(
        *stream_hash(&archive.file, archive.data_end)?.as_bytes() == hash,
        "packed payload checksum mismatch"
    );
    Ok(archive)
}
/// Compare the complete original header and every logical plane. In
/// particular, a self-consistent checksum is insufficient to retire a source.
pub fn compare(source: impl AsRef<Path>, dest: impl AsRef<Path>) -> Result<u64> {
    let src = Archive::open(source)?;
    let dst = verify(dest)?;
    ensure!(
        !src.packed && src.int("split.no")? == 0 && src.text("general.architecture")? == "qwen4exp",
        "expected Qwen4 shard one"
    );
    ensure!(
        src.header_len == dst.header_len && src.tensors.len() == dst.tensors.len(),
        "header mismatch"
    );
    let mut a = vec![0; 4 << 20];
    let mut b = a.clone();
    let mut count = 0;
    let mut check = |mut x: u64, mut y: u64, mut len: usize| -> Result<()> {
        while len > 0 {
            let n = len.min(a.len());
            read_at(&src.file, x, &mut a[..n])?;
            read_at(&dst.file, y, &mut b[..n])?;
            ensure!(a[..n] == b[..n], "byte mismatch at source offset {x}");
            len -= n;
            x += n as u64;
            y += n as u64;
            count += n as u64;
        }
        Ok(())
    };
    check(0, ALIGN, src.header_len as usize)?;
    for (name, t) in &src.tensors {
        let converted = dst.tensor(name)?;
        ensure!(
            converted.kind == t.kind && converted.dims == t.dims,
            "tensor mismatch {name}"
        );
        for plane in 0..t.planes() {
            check(t.plane(plane)?, converted.plane(plane)?, t.plane_size())?;
        }
    }
    Ok(count)
}

pub fn pack(source: impl AsRef<Path>, dest: impl AsRef<Path>) -> Result<u64> {
    let src = Archive::open(source)?;
    ensure!(
        !src.packed && src.text("general.architecture")? == "qwen4exp" && src.int("split.no")? == 0,
        "expected Qwen4 shard one"
    );
    let dest = dest.as_ref();
    ensure!(!dest.try_exists()?, "output exists");
    let (layout, len) = src.layout()?;
    let mut jobs = vec![(ALIGN, 0, src.header_len as usize)];
    for (name, t) in &layout {
        let original = &src.tensors[name];
        ensure!(t.planes() <= 4096, "too many planes");
        for i in 0..t.planes() {
            jobs.push((t.plane(i)?, original.plane(i)?, t.plane_size()));
        }
    }
    jobs.sort_unstable();
    let mut out = NamedTempFile::new_in(
        dest.parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new(".")),
    )?;
    out.write_all(&[0; ALIGN as usize])?;
    let mut hash = blake3::Hasher::new();
    let mut cursor = ALIGN;
    let mut buf = vec![0; 4 << 20];
    jobs.push((len, 0, 0));
    for (target, mut offset, mut remaining) in jobs {
        ensure!(
            target >= cursor && target - cursor < ALIGN,
            "layout gap or overlap"
        );
        let pad = &[0u8; ALIGN as usize][..(target - cursor) as usize];
        hash.update(pad);
        out.write_all(pad)?;
        cursor = target;
        while remaining > 0 {
            let count = remaining.min(buf.len());
            let chunk = &mut buf[..count];
            read_at(&src.file, offset, chunk)?;
            hash.update(chunk);
            out.write_all(chunk)?;
            offset += count as u64;
            cursor += count as u64;
            remaining -= count;
        }
    }
    out.rewind()?;
    out.write_all(MAGIC)?;
    out.write_all(hash.finalize().as_bytes())?;
    out.as_file().sync_all()?;
    drop(verify(out.path())?);
    out.persist_noclobber(dest)?;
    Ok(len)
}
