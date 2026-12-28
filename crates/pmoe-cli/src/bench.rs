use anyhow::{Context, Result, ensure};
use pmoe_runtime::{MAX_CTX, Model, Sequence, cosine, greedy};
use pmoe_tokenizer::Tokenizer;
use serde_json::json;
use std::{fs, path::Path, time::Instant};

fn read_logits(p: &Path) -> Result<Vec<f32>> {
    let bytes = fs::read(p).with_context(|| p.display().to_string())?;
    ensure!(bytes.len() == 248320 * 4, "wrong size for {}", p.display());
    Ok(bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect())
}
pub fn run(args: &[String], check: bool) -> Result<()> {
    ensure!(
        args.len() == 5 || args.len() == 6,
        "validate MODEL PLE REFERENCES STEPS [CASE] or bench MODEL PLE PROMPT.txt STEPS [CAPACITY]"
    );
    let steps: usize = args[4].parse()?;
    ensure!((1..=2048).contains(&steps), "steps must be 1..=2048");
    let ctx = if !check && args.len() == 6 {
        args[5].parse()?
    } else {
        MAX_CTX
    };
    let begin = Instant::now();
    if std::env::var_os("PMOE_METAL").is_some() {
        pmoe_runtime::enable_metal()?;
    }
    let mut m = Model::open(&args[1], &args[2], 256 << 20, 4)?;
    m.prefetch = std::env::var_os("PMOE_PREFETCH").is_some();
    let tok = Tokenizer::load(m.archive())?;
    let load = begin.elapsed().as_secs_f64();
    let mut passed = true;
    let mode = args[0].as_str();
    let record = mode == "record";
    let forced = mode == "quality" || record;
    for name in if check && args.get(5).is_some_and(|s| s == "long") {
        vec!["long"]
    } else if check {
        vec!["code", "text", "agent"]
    } else {
        vec!["custom"]
    } {
        if check && args.get(5).is_some_and(|s| s != name) {
            continue;
        }
        let mut seq = Sequence::new(ctx)?;
        let dir = Path::new(&args[3]).join(format!("validation-{name}"));
        let dump = std::env::var_os("PMOE_LOGITS_DIR").map(std::path::PathBuf::from);
        ensure!(!record || dump.is_some(), "record requires PMOE_LOGITS_DIR");
        if let Some(out) = &dump {
            fs::create_dir_all(out)?;
        }
        let mut expected = vec![];
        if check {
            for line in fs::read_to_string(dir.join("tokens.txt"))?.lines() {
                expected.push(
                    line.split_whitespace()
                        .map(str::parse)
                        .collect::<Result<Vec<u32>, _>>()?,
                );
            }
        }
        let turns = if name == "agent" { 2 } else { 1 };
        ensure!(
            !check || expected.len() == turns * 2,
            "invalid oracle token count"
        );
        for turn in 0..turns {
            let prompt = match (name, turn) {
                ("long", _) => fs::read_to_string(dir.join("prompt.txt"))?,
                ("code", _) => include_str!("../../../validation/code.txt").to_string(),
                ("text", _) => include_str!("../../../validation/text.txt").to_string(),
                ("agent", 0) => include_str!("../../../validation/agent.txt").to_string(),
                ("agent", _) => include_str!("../../../validation/turn2.txt").to_string(),
                _ => fs::read_to_string(&args[3])?,
            };
            let input = tok.encode(&prompt, true)?;
            if check {
                ensure!(
                    input == expected[turn * 2],
                    "{name} turn {turn} tokenization mismatch"
                );
                ensure!(
                    expected[turn * 2 + 1].len() == steps,
                    "steps differ from reference"
                );
            }
            ensure!(
                !input.is_empty() && input.len() + seq.pos() + steps - 1 <= ctx,
                "invalid prompt depth"
            );
            let prefix = seq.pos();
            let start = Instant::now();
            let mut logits = vec![];
            for (idx, chunk) in input.chunks(8).enumerate() {
                let hs = m.trace_batch(&mut seq, chunk, None, |_, _| {})?;
                if (idx + 1) * 8 >= input.len() {
                    logits = m.logits_for(hs.last().unwrap())?;
                }
                if seq.pos().is_multiple_of(128) {
                    eprintln!("PocketMoE depth {}", seq.pos());
                }
            }
            let prefill = start.elapsed().as_secs_f64();
            let mut decoded = vec![];
            let mut scores = vec![];
            let mut elapsed = 0.;
            let mut hits = 0;
            let mut predicted = 0;
            let mut reads = 0;
            for i in 0..steps {
                let id = greedy(&logits)?;
                if let Some(out) = &dump {
                    let bytes: Vec<_> = logits.iter().flat_map(|x| x.to_le_bytes()).collect();
                    fs::write(out.join(format!("{name}-{turn}-{i}.f32")), bytes)?;
                }
                decoded.push(id);
                if check && !record {
                    let r = read_logits(&dir.join(format!("logits-{turn}-{i}.f32")))?;
                    let similarity = cosine(&logits, &r)?;
                    ensure!(
                        greedy(&r)? == expected[turn * 2 + 1][i],
                        "reference logits/token mismatch"
                    );
                    if !forced {
                        passed &= similarity > 0.9999 && id == expected[turn * 2 + 1][i];
                    }
                    scores.push(similarity);
                }
                // Compare both distributions on the identical history even
                // after a greedy disagreement. Never feed divergent suffixes.
                let id = if forced {
                    expected[turn * 2 + 1][i]
                } else {
                    id
                };
                if i + 1 < steps {
                    let timer = Instant::now();
                    logits = m.step(&mut seq, id, true)?;
                    elapsed += timer.elapsed().as_secs_f64();
                    for l in &m.metrics {
                        hits += l.cache_hits;
                        predicted += l.prefetch_hits;
                        reads += l.read_us;
                    }
                } else if turn + 1 < turns {
                    m.step(&mut seq, id, false)?;
                }
            }
            let tg = steps - 1;
            let mean = if check && !record {
                Some(scores.iter().sum::<f64>() / scores.len() as f64)
            } else {
                None
            };
            if forced && !record {
                passed &= mean.is_some_and(|m| m >= 0.99);
            }
            let token_bytes: Vec<u8> = decoded
                .iter()
                .flat_map(|&id| tok.piece(id).unwrap().iter().copied())
                .collect();
            println!(
                "{}",
                json!({
                    "mode":mode,"case":name,"turn":turn+1,"engine":if pmoe_runtime::using_metal(){"PocketMoE Metal"}else{"PocketMoE CPU"},"capacity":ctx,
                    "load_s":load,"prefix":prefix,"prompt_tokens":input.len(),"actual_depth":prefix+input.len(),
                    "prefill_s":prefill,"steps":steps,"timed_decode_tokens":tg,"decode_s":elapsed,
                    "decode_tps":if tg>0{Some(tg as f64/elapsed)}else{None},
                    "expert_requests":tg*320,"cache_hits":hits,"prefetch_hits":predicted,"read_us_sum":reads,
                    "greedy":decoded,"text":String::from_utf8_lossy(&token_bytes),"cosines":scores,
                    "mean_cosine":mean,"expected":expected.get(turn*2+1),"validation_pass":if forced{mean.map(|m|m>=0.99)}else if check{Some(decoded==expected[turn*2+1]&&scores.iter().all(|&c|c>0.9999))}else{None},
                })
            );
        }
    }
    if forced {
        ensure!(passed, "a turn fell below 0.99 mean cosine");
    }
    ensure!(passed, "logits or greedy parity failed");
    Ok(())
}
