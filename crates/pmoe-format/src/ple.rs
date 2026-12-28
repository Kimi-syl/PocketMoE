//! Optional, lossy Qwen4 PLE sidecar. Normal GGUF loading remains unchanged.
use super::*;
use std::io::Write;
use tempfile::NamedTempFile;

const MAGIC: &[u8; 8] = b"PMOPLE01";
const NAME: &str = "per_layer_token_embd.weight";
const HEADER: usize = 64;
const ROWS: usize = 160003584;
const LEVELS2: [i8; 4] = [-90, -28, 19, 73];
const LEVELS3: [i8; 8] = [-118, -72, -42, -16, 7, 31, 60, 98];

pub enum Table {
    Original(Archive),
    Compact { file: File, header: [u8; HEADER] },
}
fn width(bits: u8) -> Result<usize> {
    ensure!(matches!(bits, 2 | 3), "expected 2 or 3 bits");
    Ok(8 + 16 * bits as usize)
}
impl Table {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let file = File::open(&path)?;
        let mut header = [0; HEADER];
        read_at(&file, 0, &mut header)?;
        if &header[..8] != MAGIC {
            let a = Archive::open(path)?;
            let t = a.tensor(NAME)?;
            ensure!(
                t.dims[0] == 128 && t.planes() == 1 && a.int("split.no")? == 1,
                "expected PLE continuation shard"
            );
            return Ok(Self::Original(a));
        }
        let size = width(header[8])?;
        ensure!(
            header[9..32] == [0; 23] && file.metadata()?.len() == (HEADER + size * ROWS) as u64,
            "invalid compact PLE length or header"
        );
        Ok(Self::Compact { file, header })
    }
    pub fn rows(&self) -> usize {
        match self {
            Self::Original(a) => a.tensors[NAME].rows(),
            Self::Compact { .. } => ROWS,
        }
    }
    pub fn identity(&self, model: &Archive) -> Result<[u8; 32]> {
        match self {
            Self::Original(a) => model.session_identity(a),
            Self::Compact { header, .. } => model.identity(&[model], header),
        }
    }
    pub fn decode(&self, row: usize, dst: &mut [f32]) -> Result<()> {
        ensure!(row < self.rows() && dst.len() == 128, "invalid PLE row");
        match self {
            Self::Original(a) => a.tensor(NAME)?.kind.decode(&a.row(NAME, row)?, dst),
            Self::Compact { file, header } => {
                let bits = header[8];
                let n = width(bits)?;
                let mut buf = [0; 56];
                read_at(file, (HEADER + row * n) as u64, &mut buf[..n])?;
                unpack(&buf[..n], bits, dst)
            }
        }
    }
}

// Each IQ4_NL block has one signed half scale and 16 pairs of nibbles.
// Group adjacent codes and keep all four block scales and all row addresses.
fn encode(src: &[u8], bits: u8, dst: &mut [u8]) {
    for (block, out) in src
        .chunks_exact(18)
        .zip(dst.chunks_exact_mut(2 + 4 * bits as usize))
    {
        out[..2].copy_from_slice(&block[..2]);
        let mut word = 0u128;
        for (i, &b) in block[2..].iter().enumerate() {
            let lo = (b & 15) >> (4 - bits);
            let hi = b >> (8 - bits);
            word |= ((lo | (hi << bits)) as u128) << (i * 2 * bits as usize);
        }
        out[2..].copy_from_slice(&word.to_le_bytes()[..4 * bits as usize]);
    }
}
fn unpack(src: &[u8], bits: u8, dst: &mut [f32]) -> Result<()> {
    let levels: &[i8] = if bits == 2 { &LEVELS2 } else { &LEVELS3 };
    for (block, out) in src
        .chunks_exact(2 + 4 * bits as usize)
        .zip(dst.chunks_exact_mut(32))
    {
        let mut d = [0.];
        Kind::F16.decode(&block[..2], &mut d)?;
        let mut bytes = [0; 16];
        bytes[..block.len() - 2].copy_from_slice(&block[2..]);
        let mut word = u128::from_le_bytes(bytes);
        for i in 0..16 {
            for idx in [i, i + 16] {
                out[idx] = d[0] * levels[word as usize & (levels.len() - 1)] as f32;
                word >>= bits;
            }
        }
    }
    Ok(())
}
pub fn verify(path: impl AsRef<Path>) -> Result<()> {
    let Table::Compact { file, header } = Table::open(path)? else {
        bail!("expected compact PLE")
    };
    let mut hash = blake3::Hasher::new();
    hash.update(&header[..32]);
    let mut reader = BufReader::with_capacity(4 << 20, file);
    reader.seek(SeekFrom::Start(HEADER as u64))?;
    std::io::copy(&mut reader, &mut hash)?;
    ensure!(
        hash.finalize().as_bytes() == &header[32..],
        "compact PLE checksum failed"
    );
    Ok(())
}
pub fn convert(source: impl AsRef<Path>, dest: impl AsRef<Path>, bits: u8) -> Result<u64> {
    let size = width(bits)?;
    let a = Archive::open(source)?;
    let t = a.tensor(NAME)?;
    ensure!(
        a.int("split.no")? == 1
            && t.kind == Kind::IQ4NL
            && t.dims == [128, ROWS]
            && a.tensors.len() == 1,
        "expected Qwen4 IQ4_NL PLE shard"
    );
    let dest = dest.as_ref();
    ensure!(!dest.try_exists()?, "destination already exists");
    let mut out = NamedTempFile::new_in(dest.parent().unwrap_or(Path::new(".")))?;
    let mut header = [0; HEADER];
    header[..8].copy_from_slice(MAGIC);
    header[8] = bits;
    out.write_all(&header)?;
    let mut hash = blake3::Hasher::new();
    hash.update(&header[..32]);
    const CHUNK: usize = 65536;
    let mut src = vec![0; 72 * CHUNK];
    let mut dst = vec![0; size * CHUNK];
    for base in (0..ROWS).step_by(CHUNK) {
        let n = (ROWS - base).min(CHUNK);
        read_at(&a.file, t.offset + (base * 72) as u64, &mut src[..72 * n])?;
        encode(&src[..72 * n], bits, &mut dst[..size * n]);
        hash.update(&dst[..size * n]);
        out.write_all(&dst[..size * n])?;
    }
    header[32..].copy_from_slice(hash.finalize().as_bytes());
    out.seek(SeekFrom::Start(0))?;
    out.write_all(&header)?;
    out.as_file().sync_all()?;
    verify(out.path())?;
    out.persist_noclobber(dest)?;
    Ok((HEADER + size * ROWS) as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn code_order_and_scale() -> Result<()> {
        for bits in [2, 3] {
            let mut src = [0; 72];
            for (j, b) in src.chunks_exact_mut(18).enumerate() {
                b[..2].copy_from_slice(if j % 2 == 0 { &[0, 60] } else { &[0, 188] });
                for i in 0..16 {
                    b[i + 2] = (i | ((15 - i) << 4)) as u8;
                }
            }
            let mut dst = vec![0; width(bits)?];
            encode(&src, bits, &mut dst);
            let mut values = [0.; 128];
            unpack(&dst, bits, &mut values)?;
            for (i, &v) in values.iter().enumerate() {
                let code = if i % 32 < 16 { i % 16 } else { 15 - i % 16 };
                let level = if bits == 2 {
                    LEVELS2[code >> 2]
                } else {
                    LEVELS3[code >> 1]
                };
                assert_eq!(v, level as f32 * if i / 32 % 2 == 0 { 1. } else { -1. });
            }
        }
        Ok(())
    }
    #[test]
    fn rejects_truncated_and_unknown_formats() -> Result<()> {
        let mut f = NamedTempFile::new()?;
        f.write_all(MAGIC)?;
        f.write_all(&[2; HEADER - 8])?;
        assert!(Table::open(f.path()).is_err());
        assert!(width(1).is_err());
        assert!(width(4).is_err());
        Ok(())
    }
}
