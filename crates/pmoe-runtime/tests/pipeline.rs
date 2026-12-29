//! A/B on the same device, same packed weights and same prompt. Timed runs
//! use free generation. The second check compares logits on identical tokens.
use anyhow::{Result, ensure};
use pmoe_runtime::{Draft, GpuCounters, Model, Session, cosine, greedy};
use std::env;

#[test]
#[ignore = "requires packed Qwen4, PLE and DFlash2"]
fn compare_pipelines() -> Result<()> {
    let metal = env::var_os("PMOE_METAL").is_some();
    if metal {
        pmoe_runtime::enable_metal()?;
    }
    let budget: usize = env::var("PMOE_CACHE_MIB")
        .unwrap_or_else(|_| "1536".into())
        .parse()?;
    ensure!((64..=8192).contains(&budget));
    let mut model = Model::open(
        env::var("PMOE_PACKED")?,
        env::var("PMOE_PLE")?,
        budget << 20,
        4,
    )?;
    model.prefetch = true;
    let mut s = Session::new(model, 32768, None, None)?;
    let ids = s
        .tokenizer
        .encode(include_str!("../../../validation/agent.txt"), true)?;
    let mut timings = [vec![], vec![]];
    let mut commands = [0u64; 2];
    let mut reference = vec![];
    let mut compact_prompt = None;
    let start_gpu = GpuCounters::read();
    for (index, (chain, draft)) in [
        (false, false),
        (true, false),
        (true, false),
        (false, false),
        (true, true),
    ]
    .into_iter()
    .enumerate()
    {
        s.reset();
        s.model.chained = chain;
        if draft {
            s.draft = Some(Draft::open(env::var("PMOE_DRAFT")?)?);
        }
        let mut turn = s.prefill(&ids, 16)?;
        if index == 0 {
            compact_prompt = Some(s.sequence().clone());
        }
        s.model.totals = std::array::from_fn(|layer| pmoe_runtime::LayerMetrics {
            layer,
            ..Default::default()
        });
        let before = GpuCounters::read();
        s.generate(&mut turn, 16, |_, _| true)?;
        let gpu = GpuCounters::read().since(before);
        let n = turn.output.len();
        ensure!(n > 0);
        if index == 0 {
            reference = turn.output.clone();
        }
        let common = reference
            .iter()
            .zip(&turn.output)
            .take_while(|(a, b)| a == b)
            .count();
        let tps = n as f64 * 1e6 / turn.decode_us as f64;
        if !draft {
            timings[usize::from(chain)].push(tps);
            commands[usize::from(chain)] += gpu.commands;
        }
        let layers = &s.model.totals;
        let pieces: Vec<_> = turn
            .output
            .iter()
            .map(|&id| s.tokenizer.piece(id))
            .collect::<Result<_>>()?;
        println!(
            "pipeline index={index} chained={chain} draft={draft} depth={} n={n} tok/s={tps:.3} prefill_us={} decode_us={} accepted={}/{} commands={} gpu_us={} dispatch_us={} attn_us={} expert_us={} ready_us={} failures={} common={common} text={:?}",
            ids.len(),
            turn.prefill_us,
            turn.decode_us,
            turn.accepted,
            turn.proposed,
            gpu.commands,
            gpu.gpu_ns / 1000,
            gpu.wall_ns / 1000,
            layers.iter().map(|l| l.attention_us).sum::<u64>(),
            layers.iter().map(|l| l.expert_us).sum::<u64>(),
            layers.iter().map(|l| l.ready_us).sum::<u64>(),
            gpu.failures,
            String::from_utf8_lossy(&pieces.concat())
        );
    }
    let means = timings.map(|t| t.iter().sum::<f64>() / t.len() as f64);
    println!("pipeline direct mean_tok_s={means:?} commands={commands:?}");
    let mut split = compact_prompt.unwrap();
    let mut fused = split.clone();
    let mut minimum = 1f64;
    let mut same = 0;
    for &id in &reference {
        s.model.chained = false;
        let a = s.model.step(&mut split, id, true)?;
        s.model.chained = true;
        let b = s.model.step(&mut fused, id, true)?;
        minimum = minimum.min(cosine(&a, &b)?);
        same += usize::from(greedy(&a)? == greedy(&b)?);
    }
    println!(
        "pipeline fixed history cosine_min={minimum:.8} greedy={same}/{}",
        reference.len()
    );
    ensure!(minimum > 0.9999, "chained logits drift");
    if metal {
        ensure!(
            commands[1] > 0 && commands[1] < commands[0],
            "no command reduction"
        );
        ensure!(
            GpuCounters::read().since(start_gpu).failures == 0,
            "unexpected fallback: {}",
            pmoe_runtime::last_gpu_error()
        );
    }
    Ok(())
}
