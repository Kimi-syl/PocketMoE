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
    let mut chained_reference: Option<Vec<u32>> = None;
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
        if chain {
            if let Some(direct) = &chained_reference {
                let first_diff = turn.output.iter().zip(direct).position(|(a, b)| a != b);
                println!(
                    "pipeline chained direct reference draft={draft} exact={} first_diff={first_diff:?}",
                    direct == &turn.output
                );
                if !metal {
                    ensure!(direct == &turn.output, "CPU chained generation drift");
                }
            } else {
                chained_reference = Some(turn.output.clone());
            }
        }
        let layers = &s.model.totals;
        let req: u64 = layers.iter().map(|l| l.requests).sum();
        let hits: usize = layers.iter().map(|l| l.cache_hits).sum();
        let prefetched: usize = layers.iter().map(|l| l.prefetched).sum();
        let useful: usize = layers.iter().map(|l| l.prefetch_hits).sum();
        println!("pipeline cache index={index} hits={hits}/{req} on_time={useful}/{prefetched}");
        ensure!(
            useful <= prefetched && hits as u64 <= req,
            "invalid cache counters"
        );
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
    for (step_idx, &id) in reference.iter().enumerate() {
        let mut split_layers = Vec::with_capacity(40);
        s.model.chained = false;
        let a = s.model.trace_step(&mut split, id, true, |_, h| {
            split_layers.push(h.to_vec());
        })?;
        let mut fused_layers = Vec::with_capacity(40);
        s.model.chained = true;
        let b = s.model.trace_step(&mut fused, id, true, |_, h| {
            fused_layers.push(h.to_vec());
        })?;
        let c = cosine(&a, &b)?;
        if c < 0.9999 {
            let mut worst_layer = 0;
            let mut worst_cos = 1.0;
            for (li, (sl, fl)) in split_layers.iter().zip(&fused_layers).enumerate() {
                let lc = cosine(sl, fl)?;
                if lc < 0.9999 && worst_cos == 1.0 {
                    worst_layer = li;
                    worst_cos = lc;
                }
            }
            println!(
                "pipeline drift step={step_idx} logits_cos={c:.8} first_layer_below_0.9999={worst_layer} layer_cos={worst_cos:.8} greedy_a={} greedy_b={}",
                greedy(&a)?,
                greedy(&b)?
            );
        }
        minimum = minimum.min(c);
        same += usize::from(greedy(&a)? == greedy(&b)?);
    }
    println!(
        "pipeline fixed history cosine_min={minimum:.8} greedy={same}/{}",
        reference.len()
    );
    ensure!(
        minimum > 0.99 && same == reference.len(),
        "chained logits drift"
    );
    drop(split);
    drop(fused);
    repeated_json(&mut s, metal)?;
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

/// Ask for an exact copy and start timing partway into the response. This
/// exercises agent-shaped suffix lookup separately from the prose workload.
fn repeated_json(s: &mut Session, metal: bool) -> Result<()> {
    let object =
        r#"{"name":"weather","arguments":{"city":"Hong Kong","units":"celsius","days":3}}"#;
    let prompt = format!(
        "<|im_start|>user\nCopy this JSON exactly.\n{object}<|im_end|>\n<|im_start|>assistant\n<think></think>\n{object}"
    );
    let mut ids = s.tokenizer.encode(&prompt, true)?;
    ids.truncate(ids.len() - 12);
    let draft = s.draft.take().unwrap();
    let mut reference = Vec::new();
    let prior = (
        draft.policy.lookup_rounds,
        draft.policy.lookup_accepted,
        draft.policy.lookup_proposed,
    );
    for candidate in [None, Some(draft)] {
        s.draft = candidate;
        s.reset();
        s.model.chained = true;
        let mut turn = s.prefill(&ids, 12)?;
        let before = GpuCounters::read();
        s.generate(&mut turn, 12, |_, _| true)?;
        let n = turn.output.len();
        let gpu = GpuCounters::read().since(before);
        let pieces: Vec<_> = turn
            .output
            .iter()
            .map(|&t| s.tokenizer.piece(t))
            .collect::<Result<_>>()?;
        let text = String::from_utf8_lossy(&pieces.concat()).into_owned();
        if s.draft.is_none() {
            reference = turn.output.clone();
        }
        let counts = s.draft.as_ref().map(|d| {
            (
                d.policy.lookup_rounds - prior.0,
                d.policy.lookup_accepted - prior.1,
                d.policy.lookup_proposed - prior.2,
            )
        });
        println!(
            "pipeline copy adaptive={} n={n} tok/s={:.3} commands={} lookup_rounds_accepted_proposed={counts:?} exact={} text={text:?}",
            s.draft.is_some(),
            n as f64 * 1e6 / turn.decode_us as f64,
            gpu.commands,
            turn.output == reference
        );
        ensure!(n > 0, "empty copy output");
        if let Some((rounds, accepted, proposed)) = counts {
            ensure!(accepted <= proposed && proposed <= 12);
            if !metal {
                ensure!(
                    rounds > 0 && accepted > 0,
                    "history lookup was not exercised"
                );
            }
        }
        if !metal {
            ensure!(
                turn.output == reference,
                "prompt continuation disagrees with direct decoding"
            );
        }
    }
    Ok(())
}
