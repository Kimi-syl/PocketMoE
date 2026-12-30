//! Create a deterministic retrieval fixture using the GGUF tokenizer. The
//! length is the prefill depth, excluding any reserved generated tokens.
use anyhow::{Context, Result, ensure};
use pmoe_format::Archive;
use pmoe_tokenizer::Tokenizer;
use std::{fmt::Write, fs::OpenOptions, io::Write as _};

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(a.len() == 4, "depth_prompt FIRST DEPTH PROMPT.txt");
    let depth: usize = a[2].parse()?;
    ensure!((2048..=98303).contains(&depth), "invalid prompt depth");
    let model = Archive::open(&a[1])?;
    let tok = Tokenizer::load(&model)?;
    let mut prompt = String::from(
        "<|im_start|>system\nRead the build log. Answer the final request in one line, using only values found in the log.<|im_end|>\n<|im_start|>user\nBuild records\n",
    );
    let tail = "\nEnd of records.\nReturn the tag for project Cedar, build 174, as JSON with the single key \"tag\".<|im_end|>\n<|im_start|>assistant\n<think></think>\n";
    let names = [
        "Maple", "Juniper", "Elm", "Spruce", "Willow", "Fir", "Alder", "Ash",
    ];
    let statuses = ["ready", "passed", "staged", "cached"];
    let mut current = tok.encode(&prompt, true)?.len() + tok.encode(tail, true)?.len();
    let mut seed = 58213u32;
    let mut count = 0;
    loop {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let name = names[seed as usize % names.len()];
        let state = statuses[((seed >> 12) as usize) % statuses.len()];
        // One early unique target, with many plausible distractors.
        let line = if count == 23 {
            "project Cedar | build 174 | tag jade-834 | passed\n".to_string()
        } else {
            format!(
                "project {name} | build {} | tag {}-{:03} | {state}\n",
                100 + count % 800,
                names[(seed >> 24) as usize % names.len()].to_lowercase(),
                (seed >> 4) % 1000
            )
        };
        let len = tok.encode(&line, true)?.len();
        if current + len + 12 >= depth {
            break;
        }
        prompt.push_str(&line);
        current += len;
        count += 1;
    }
    ensure!(count > 23, "no target");
    write!(prompt, "Log footer")?;
    let measured = tok.encode(&(prompt.clone() + tail), true)?.len();
    let pad = depth.checked_sub(measured).context("log exceeds depth")?;
    ensure!(pad < 128, "unexpected tokenizer boundary");
    prompt.push_str(&" end".repeat(pad));
    prompt.push_str(tail);
    let n = tok.encode(&prompt, true)?.len();
    ensure!(n == depth, "expected {depth}, built {n}");
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&a[3])?;
    file.write_all(prompt.as_bytes())?;
    println!(
        "depth={n} records={count} prefix_bytes={} target=jade-834",
        prompt.len()
    );
    Ok(())
}
