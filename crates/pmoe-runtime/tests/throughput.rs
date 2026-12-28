//! Run with PMOE_PACKED, PMOE_PLE and PMOE_DRAFT set to the model paths.
use anyhow::Result;
use pmoe_runtime::{Draft, MAX_CTX, Model, Session};
use std::env;

#[test]
#[ignore = "requires the two Qwen4 shards and DFlash2"]
fn agent_decode() -> Result<()> {
    if env::var_os("PMOE_METAL").is_some() {
        pmoe_runtime::enable_metal()?;
    }
    let mut reference = None;
    for speculative in [false, true] {
        let mut model = Model::open(
            env::var("PMOE_PACKED")?,
            env::var("PMOE_PLE")?,
            512 << 20,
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
        s.generate(&mut turn, 32, |_, _| true)?;
        assert!(!turn.output.is_empty());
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
        if let Some(expected) = reference.as_ref() {
            assert_eq!(expected, &turn.output);
        }
        reference = Some(turn.output);
    }
    Ok(())
}
