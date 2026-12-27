use anyhow::{Result, ensure};
use pmoe_runtime::*;
use std::{fs, path::Path, time::Instant};
fn read(p: &Path) -> Result<Vec<f32>> {
    let bytes = fs::read(p)?;
    ensure!(bytes.len() % 4 == 0, "bad vector");
    Ok(bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect())
}
fn main() -> Result<()> {
    let d = std::env::var("PMOE_REFERENCE")?;
    let dir = Path::new(&d).join("probe");
    let start = Instant::now();
    let mut m = Model::open(
        std::env::var("PMOE_PACKED")?,
        std::env::var("PMOE_PLE")?,
        256 << 20,
        4,
    )?;
    eprintln!("load {:.3}s", start.elapsed().as_secs_f32());
    let mut seq = Sequence::new(MAX_CTX)?;
    let text = fs::read_to_string(dir.join("tokens.txt"))?;
    let tokens: Vec<u32> = text
        .lines()
        .next()
        .unwrap()
        .split_ascii_whitespace()
        .map(|x| x.parse().unwrap())
        .collect();
    let mut logits = vec![];
    for (t, &id) in tokens.iter().enumerate() {
        let now = Instant::now();
        logits = m.trace_step(&mut seq, id, t + 1 == tokens.len(), |i, h| {
            let path = dir.join(format!("l_last-{i}.f32"));
            if let Ok(v) = read(&path) {
                let s = if v.len() == 8192 {
                    if t + 1 != tokens.len() {
                        return;
                    }
                    0
                } else {
                    8192 * t
                };
                let r = &v[s..s + 8192];
                let max = h
                    .iter()
                    .zip(r)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0., f32::max);
                let n = h.iter().zip(r).filter(|(x, y)| x != y).count();
                println!(
                    "{t} layer {i:2} cos={:.10} max={max:.4e} diff={n}",
                    cosine(h, r).unwrap_or_default()
                );
            }
        })?;
        eprintln!("step {t} {:.3}s", now.elapsed().as_secs_f32());
    }
    let r = read(&dir.join("logits-0-0.f32"))?;
    println!(
        "logits {:.10} greedy {} vs {}",
        cosine(&logits, &r)?,
        greedy(&logits)?,
        greedy(&r)?
    );
    Ok(())
}
