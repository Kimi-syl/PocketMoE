use anyhow::{Context, Result, bail, ensure};
pub use pmoe_quant::Kind;
use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufReader, Read, Seek, SeekFrom},
    path::Path,
};
mod pack;
pub mod ple;
pub use pack::{compare, pack, verify};

pub const ALIGN: u64 = 4096;
const MAGIC: &[u8; 8] = b"PMOE0001";
const MAX_HEADER: u64 = 128 << 20;
fn align(n: u64, a: u64) -> Result<u64> {
    Ok(n.checked_add(a - 1).context("alignment overflow")? & !(a - 1))
}
pub fn read_at(file: &File, mut offset: u64, mut dst: &mut [u8]) -> std::io::Result<()> {
    while !dst.is_empty() {
        #[cfg(windows)]
        let r = std::os::windows::fs::FileExt::seek_read(file, dst, offset);
        #[cfg(unix)]
        let r = std::os::unix::fs::FileExt::read_at(file, dst, offset);
        let n = match r {
            Ok(0) => return Err(std::io::ErrorKind::UnexpectedEof.into()),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            r => r?,
        };
        offset += n as u64;
        dst = &mut dst[n..];
    }
    Ok(())
}
#[derive(Debug)]
pub enum Value {
    Int(i64),
    Float(f64),
    Text(String),
    Ints(Vec<i64>),
    Strings(Vec<String>),
    Floats(Vec<f64>),
}
#[derive(Debug, Clone)]
pub struct Tensor {
    pub dims: Vec<usize>,
    pub kind: Kind,
    pub offset: u64,
    pub bytes: usize,
    /// Byte distance between adjacent planes. May include other projections.
    pub stride: u64,
}
impl Tensor {
    pub fn rows(&self) -> usize {
        self.dims.get(1).copied().unwrap_or(1)
    }
    pub fn planes(&self) -> usize {
        self.dims.get(2).copied().unwrap_or(1)
    }
    pub fn row_size(&self) -> usize {
        self.bytes / self.planes() / self.rows()
    }
    pub fn plane_size(&self) -> usize {
        self.bytes / self.planes()
    }
    pub fn plane(&self, i: usize) -> Result<u64> {
        ensure!(i < self.planes(), "plane {i} out of range");
        Ok(self.offset + self.stride * i as u64)
    }
}
struct Reader<'a> {
    r: std::io::Take<BufReader<&'a File>>,
}
impl Reader<'_> {
    fn raw<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut b = [0; N];
        self.r.read_exact(&mut b)?;
        Ok(b)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.raw()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.raw()?))
    }
    fn string(&mut self) -> Result<String> {
        let n = self.u64()?;
        ensure!(n <= 16 << 20 && n <= self.r.limit(), "oversized string");
        let mut b = vec![0; n as usize];
        self.r.read_exact(&mut b)?;
        Ok(String::from_utf8(b)?)
    }
    fn int(&mut self, t: u32) -> Result<i64> {
        Ok(match t {
            0 | 7 => self.raw::<1>()?[0] as i64,
            1 => i8::from_le_bytes(self.raw()?) as i64,
            2 => u16::from_le_bytes(self.raw()?) as i64,
            3 => i16::from_le_bytes(self.raw()?) as i64,
            4 => self.u32()? as i64,
            5 => i32::from_le_bytes(self.raw()?) as i64,
            10 | 11 => self.u64()? as i64,
            _ => bail!("unknown or nested metadata type {t}"),
        })
    }
    fn float(&mut self, t: u32) -> Result<f64> {
        Ok(if t == 6 {
            f32::from_le_bytes(self.raw()?) as f64
        } else {
            f64::from_le_bytes(self.raw()?)
        })
    }
    fn value(&mut self) -> Result<Value> {
        let t = self.u32()?;
        Ok(match t {
            6 | 12 => Value::Float(self.float(t)?),
            8 => Value::Text(self.string()?),
            9 => {
                let elem = self.u32()?;
                let n = self.u64()?;
                ensure!(
                    n <= 1_048_576 && n <= self.r.limit() && elem != 9 && elem <= 12,
                    "invalid array"
                );
                match elem {
                    8 => Value::Strings((0..n).map(|_| self.string()).collect::<Result<_>>()?),
                    6 | 12 => {
                        Value::Floats((0..n).map(|_| self.float(elem)).collect::<Result<_>>()?)
                    }
                    _ => Value::Ints((0..n).map(|_| self.int(elem)).collect::<Result<_>>()?),
                }
            }
            _ => Value::Int(self.int(t)?),
        })
    }
}
pub struct Archive {
    pub file: File,
    pub meta: BTreeMap<String, Value>,
    pub tensors: BTreeMap<String, Tensor>,
    pub packed: bool,
    header_len: u64,
    pub data_end: u64,
}
impl Archive {
    /// Cheap session identity using metadata and sample spans, identical for
    /// packed and original weights. Full-file integrity is checked by verify().
    pub fn session_identity(&self, ple: &Archive) -> Result<[u8; 32]> {
        self.identity(&[self, ple], &[])
    }
    fn identity(&self, archives: &[&Archive], suffix: &[u8]) -> Result<[u8; 32]> {
        let mut hash = blake3::Hasher::new();
        for a in archives {
            let mut buf = vec![0; 1 << 20];
            let mut remaining = a.header_len;
            let mut at = if a.packed { ALIGN } else { 0 };
            while remaining > 0 {
                let n = remaining.min(buf.len() as u64) as usize;
                read_at(&a.file, at, &mut buf[..n])?;
                hash.update(&buf[..n]);
                at += n as u64;
                remaining -= n as u64;
            }
            for t in a.tensors.values() {
                let n = t.plane_size().min(256);
                for off in [
                    t.offset,
                    t.plane(t.planes() - 1)? + (t.plane_size() - n) as u64,
                ] {
                    read_at(&a.file, off, &mut buf[..n])?;
                    hash.update(&buf[..n]);
                }
            }
        }
        hash.update(suffix);
        Ok(*hash.finalize().as_bytes())
    }
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::parse(File::open(path.as_ref())?)
            .with_context(|| format!("reading {}", path.as_ref().display()))
    }
    fn parse(mut file: File) -> Result<Self> {
        let len = file.metadata()?.len();
        let mut prefix = [0; 8];
        file.read_exact(&mut prefix)?;
        let packed = &prefix == MAGIC;
        let start = if packed { ALIGN } else { 0 };
        file.seek(SeekFrom::Start(start))?;
        let mut rd = Reader {
            r: BufReader::new(&file).take(MAX_HEADER),
        };
        ensure!(
            rd.raw::<4>()? == *b"GGUF" && rd.u32()? == 3,
            "expected GGUF v3 or PMOE0001"
        );
        let nt = rd.u64()?;
        let nk = rd.u64()?;
        ensure!(
            nt > 0 && nt <= 100_000 && nk <= 16384,
            "invalid GGUF counts"
        );
        let mut meta = BTreeMap::new();
        for _ in 0..nk {
            let key = rd.string()?;
            let value = rd.value()?;
            ensure!(meta.insert(key, value).is_none(), "duplicate metadata key");
        }
        let a = match meta.get("general.alignment") {
            None => 32,
            Some(Value::Int(n)) => *n as u64,
            _ => bail!("bad alignment"),
        };
        ensure!(a.is_power_of_two() && a <= 65536, "invalid alignment");
        let mut tensors = BTreeMap::new();
        for _ in 0..nt {
            let name = rd.string()?;
            let rank = rd.u32()?;
            ensure!((1..=4).contains(&rank), "invalid rank {name}");
            let dims = (0..rank)
                .map(|_| Ok(usize::try_from(rd.u64()?)?))
                .collect::<Result<Vec<_>>>()?;
            ensure!(
                !dims.contains(&0) && dims.get(3).is_none_or(|d| *d == 1),
                "unsupported dimensions in {name}"
            );
            let kind = Kind::parse(rd.u32()?)?;
            let offset = rd.u64()?;
            ensure!(offset % a == 0, "unaligned tensor {name}");
            let bytes = dims[1..]
                .iter()
                .try_fold(kind.bytes(dims[0])?, |size, &d| size.checked_mul(d))
                .context("tensor size overflow")?;
            let stride = (bytes / dims.get(2).copied().unwrap_or(1)) as u64;
            let t = Tensor {
                dims,
                kind,
                offset,
                bytes,
                stride,
            };
            ensure!(tensors.insert(name, t).is_none(), "duplicate tensor");
        }
        let header_len = align(MAX_HEADER - rd.r.limit(), a)?;
        let mut spans = Vec::new();
        for t in tensors.values_mut() {
            t.offset = t
                .offset
                .checked_add(header_len)
                .context("invalid tensor offset")?;
            let end = t.offset.checked_add(t.bytes as u64).context("overflow")?;
            ensure!(end <= len, "truncated tensor");
            spans.push((t.offset, end));
        }
        spans.sort_unstable();
        ensure!(
            spans.windows(2).all(|w| w[0].1 <= w[1].0),
            "overlapping tensors"
        );
        let mut archive = Self {
            file,
            meta,
            tensors,
            packed,
            header_len,
            data_end: spans.last().unwrap().1,
        };
        if packed {
            let (layout, end) = archive.layout()?;
            ensure!(end == len, "packed length mismatch");
            archive.tensors = layout;
            archive.data_end = end;
        }
        Ok(archive)
    }
    pub fn text(&self, k: &str) -> Result<&str> {
        match self.meta.get(k) {
            Some(Value::Text(v)) => Ok(v),
            _ => bail!("missing string {k}"),
        }
    }
    pub fn int(&self, k: &str) -> Result<i64> {
        match self.meta.get(k) {
            Some(Value::Int(v)) => Ok(*v),
            _ => bail!("missing integer {k}"),
        }
    }
    pub fn ints(&self, k: &str) -> Result<&[i64]> {
        match self.meta.get(k) {
            Some(Value::Ints(v)) => Ok(v),
            _ => bail!("missing array {k}"),
        }
    }
    pub fn tensor(&self, name: &str) -> Result<&Tensor> {
        self.tensors
            .get(name)
            .with_context(|| format!("missing tensor {name}"))
    }
    pub fn row(&self, name: &str, i: usize) -> Result<Vec<u8>> {
        let t = self.tensor(name)?;
        ensure!(i < t.rows() && t.planes() == 1, "row outside {name}");
        let mut result = vec![0; t.row_size()];
        read_at(
            &self.file,
            t.offset + (i * t.row_size()) as u64,
            &mut result,
        )?;
        Ok(result)
    }
    pub fn load(&self, name: &str) -> Result<Vec<u8>> {
        let t = self.tensor(name)?;
        ensure!(
            t.bytes <= 1 << 30 && t.stride == t.plane_size() as u64,
            "use bounded reads for {name}"
        );
        let mut bytes = vec![0; t.bytes];
        read_at(&self.file, t.offset, &mut bytes)?;
        Ok(bytes)
    }
    pub fn expert(&self, layer: usize) -> Result<[Tensor; 3]> {
        let proj = |part: &str| {
            self.tensor(&format!("blk.{layer}.ffn_{part}_exps.weight"))
                .cloned()
        };
        let p = [proj("gate")?, proj("up")?, proj("down")?];
        ensure!(
            p[0].dims.len() == 3
                && p[0].dims == p[1].dims
                && p[2].dims == [p[0].rows(), p[0].dims[0], p[0].planes()],
            "inconsistent expert dimensions"
        );
        Ok(p)
    }
}
