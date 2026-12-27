use anyhow::Result;
use pmoe_format::*;
use std::{
    fs,
    io::{Seek, SeekFrom, Write},
};
fn string(v: &mut Vec<u8>, s: &str) {
    v.extend((s.len() as u64).to_le_bytes());
    v.extend(s.as_bytes());
}
fn fixture() -> Vec<u8> {
    let mut v = b"GGUF\x03\0\0\0".to_vec();
    v.extend(4u64.to_le_bytes());
    v.extend(2u64.to_le_bytes());
    string(&mut v, "general.architecture");
    v.extend(8u32.to_le_bytes());
    string(&mut v, "qwen4exp");
    string(&mut v, "split.no");
    v.extend(4u32.to_le_bytes());
    v.extend(0u32.to_le_bytes());
    for (i, key) in ["gate", "up", "down", "dense"].iter().enumerate() {
        let dims: &[u64] = match i {
            2 => &[2, 4, 3],
            3 => &[8],
            _ => &[4, 2, 3],
        };
        string(&mut v, &format!("blk.0.ffn_{key}_exps.weight"));
        v.extend((dims.len() as u32).to_le_bytes());
        for d in dims {
            v.extend(d.to_le_bytes());
        }
        v.extend(0u32.to_le_bytes());
        v.extend((96 * i as u64).to_le_bytes());
    }
    v.resize(v.len().next_multiple_of(32), 0);
    v.extend((0..320).map(|x| x as u8));
    v
}
#[test]
fn interleaving_and_corruption() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let src = dir.path().join("a.gguf");
    let dst = dir.path().join("a.pmoe");
    fs::write(&src, fixture())?;
    pack(&src, &dst)?;
    assert!(pack(&src, &dst).is_err());
    assert_eq!(compare(&src, &dst)?, fixture().len() as u64);
    let archive = verify(&dst)?;
    let p = archive.expert(0)?;
    for i in 0..3 {
        let start = p[0].plane(i)?;
        assert_eq!(start % ALIGN, 0);
        assert_eq!(p[1].plane(i)?, start + 32);
        assert_eq!(p[2].plane(i)?, start + 64);
    }
    let mut file = fs::OpenOptions::new().write(true).open(&dst)?;
    file.seek(SeekFrom::Start(p[0].plane(1)?))?;
    file.write_all(&[0xff])?;
    drop(file);
    assert!(verify(&dst).is_err());
    assert!(compare(&src, &dst).is_err());
    assert_eq!(fs::read(&src)?, fixture());
    Ok(())
}
#[test]
fn truncation() -> Result<()> {
    let tmp = tempfile::NamedTempFile::new()?;
    let bytes = fixture();
    for n in [0, 7, 12, 64, bytes.len() - 1] {
        fs::write(tmp.path(), &bytes[..n])?;
        assert!(Archive::open(tmp.path()).is_err());
    }
    Ok(())
}
