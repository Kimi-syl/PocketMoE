//! Run with PMOE_PACKED, PMOE_PLE and PMOE_DRAFT set to the model paths.
use anyhow::Result;
use pmoe_runtime::{Draft, MAX_CTX, Model, Session};
use std::env;

#[test]
#[ignore = "requires the two Qwen4 shards and DFlash2"]
fn agent_decode() -> Result<()> {
    let metal = env::var_os("PMOE_METAL").is_some();
    let compare_cpu = metal && env::var_os("PMOE_COMPARE_CPU").is_some();
    let mut oracle_ok = true;
    let mut backend_ok = true;
    let mut reference = None;
    let cache_mib = env::var("PMOE_CACHE_MIB")
        .unwrap_or_else(|_| "512".into())
        .parse::<usize>()?;
    anyhow::ensure!((64..=8192).contains(&cache_mib), "invalid expert cache");
    for (gpu, speculative) in [(false, false), (metal, false), (metal, true)]
        .into_iter()
        .skip(usize::from(!compare_cpu))
    {
        if gpu {
            pmoe_runtime::enable_metal()?;
        }
        let mut model = Model::open(
            env::var("PMOE_PACKED")?,
            env::var("PMOE_PLE")?,
            cache_mib << 20,
            4,
        )?;
        model.prefetch = true;
        let draft = if speculative {
            Some(Draft::open(env::var("PMOE_DRAFT")?)?)
        } else {
            None
        };
        let mut s = Session::new(model, MAX_CTX, draft, None)?;
        let ids = s
            .tokenizer
            .encode(include_str!("../../../validation/agent.txt"), true)?;
        let mut turn = s.prefill(&ids, 32)?;
        // Exclude prefill from layer counters. Metal timestamps cover target
        // layers only. Worker read durations may overlap one another.
        s.model.totals = std::array::from_fn(|layer| pmoe_runtime::LayerMetrics {
            layer,
            ..Default::default()
        });
        s.generate(&mut turn, 32, |_, _| true)?;
        assert!(!turn.output.is_empty());
        let layers = &s.model.totals;
        println!(
            "expert_mib={cache_mib} hits={} requests={} predicted_hits={} worker_us={} layer_us={} layer_metal_us={}",
            layers.iter().map(|l| l.cache_hits).sum::<usize>(),
            layers.iter().map(|l| l.requests).sum::<u64>(),
            layers.iter().map(|l| l.prefetch_hits).sum::<usize>(),
            layers.iter().map(|l| l.read_us).sum::<u64>(),
            layers.iter().map(|l| l.total_us).sum::<u64>(),
            layers.iter().map(|l| l.metal_us).sum::<u64>()
        );
        println!(
            "draft={speculative} prompt={} prefill_us={} generated={} decode_us={} tok/s={:.3} accepted={}/{}",
            ids.len(),
            turn.prefill_us,
            turn.output.len(),
            turn.decode_us,
            turn.output.len() as f64 * 1e6 / turn.decode_us as f64,
            turn.accepted,
            turn.proposed
        );
        println!("metal={gpu} draft={speculative} ids={:?}", turn.output);
        if let Some(expected) = reference.as_ref() {
            backend_ok &= expected == &turn.output;
        }
        if env::var_os("PMOE_CHECK_ORACLE").is_some() {
            // First 16 greedy IDs from the portable llama.cpp agent fixture.
            let expected = [
                248068, 760, 1156, 369, 9859, 883, 279, 8831, 303, 220, 18600, 17670, 13, 353,
                1459, 914,
            ];
            oracle_ok &= turn.output.starts_with(&expected);
        }
        reference = Some(turn.output);
    }
    println!("backend_parity={backend_ok} oracle_parity={oracle_ok}");
    assert!(backend_ok, "same-host greedy mismatch");
    assert!(oracle_ok, "portable oracle mismatch");
    Ok(())
}
