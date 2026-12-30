use anyhow::Result;
use pmoe_memory::Checkpoint;
use pmoe_runtime::{Draft, MAX_CTX, Model, Sequence, greedy};
use pmoe_tokenizer::Tokenizer;
use std::env;

#[test]
#[ignore = "requires target, PLE and DFlash2 GGUF"]
fn dflash_and_resume() -> Result<()> {
    let mut model = Model::open(
        env::var("PMOE_PACKED")?,
        env::var("PMOE_PLE")?,
        128 << 20,
        4,
    )?;
    let tok = Tokenizer::load(model.archive())?;
    let mut draft = Draft::open(env::var("PMOE_DRAFT")?)?;
    draft.policy.set_limit(Some(3))?;
    let ids = tok.encode("fn main() {\n", false)?;
    let mut seq = Sequence::new(MAX_CTX)?;
    let mut first = 0;
    for (i, &id) in ids.iter().enumerate() {
        let last = i == ids.len() - 1;
        let output = draft.target_step(&mut model, &mut seq, id, last)?;
        if last {
            first = greedy(&output)?;
        }
    }
    let temp = tempfile::tempdir()?;
    let ck = Checkpoint::new(temp.path(), [4; 32]);
    ck.save(&mut seq, 5)?;
    let (mut reference, epoch) = ck.restore()?;
    assert_eq!(epoch, 5);
    let mut current = first;
    let mut all_verified = Vec::new();
    model.prefetch = true;
    // A warning can arrive while a turn owns the session. Consume it at a
    // layer boundary and compare post-rollback state to the cold oracle.
    let before = model.cache_status();
    model
        .pressure_signal()
        .store(true, std::sync::atomic::Ordering::Release);
    // Run 3 consecutive batched verify rounds to exercise both acceptance and
    // rollback paths and verify bit-exact parity on subsequent tokens.
    let mut remaining = 10usize;
    for _ in 0..3 {
        if remaining == 0 {
            break;
        }
        let n = 3.min(remaining.saturating_sub(1));
        let guesses = if n > 0 {
            draft.propose(&model, current, n)?
        } else {
            vec![]
        };
        let (verified, next) = draft.verify(&mut model, &mut seq, current, remaining, tok.eos)?;
        println!("round anchor={current} guesses={guesses:?} confirmed={verified:?} next={next}");
        remaining -= verified.len();
        all_verified.extend_from_slice(&verified);
        current = next;
        if current == tok.eos {
            break;
        }
    }
    let after = model.cache_status();
    assert!(after.resident_bytes < before.resident_bytes && after.trims == 1);
    assert_eq!(after.max_bytes, before.max_bytes);
    println!(
        "pressure bytes {} -> {} trims={}",
        before.resident_bytes, after.resident_bytes, after.trims
    );
    model.prefetch = false;
    let mut expected_next = first;
    for &id in &all_verified {
        assert_eq!(
            expected_next, id,
            "batched DFlash2 diverged from sequential target"
        );
        expected_next = greedy(&model.step(&mut reference, id, true)?)?;
    }
    assert_eq!(current, expected_next, "post-rollback next token diverged");
    assert_eq!(seq.tokens(), reference.tokens());
    // Also verify post-rollback continuation (1 more token) matches bit-exactly!
    let a_logits = model.step(&mut seq, current, true)?;
    let b_logits = model.step(&mut reference, current, true)?;
    assert_eq!(a_logits, b_logits, "post-rollback logits are not bit-exact");
    println!(
        "batched DFlash2 passed: {} confirmed tokens, {} accepted/{} proposed, post-rollback logits bit-exact",
        all_verified.len(),
        draft.policy.accepted,
        draft.policy.proposed
    );
    Ok(())
}

#[test]
#[ignore = "requires Qwen4 and PLE, performs a real multi-turn prefill"]
fn edited_agent_reply_reuses_prompt() -> Result<()> {
    let mut model = Model::open(
        env::var("PMOE_PACKED")?,
        env::var("PMOE_PLE")?,
        1536 << 20,
        4,
    )?;
    model.prefetch = true;
    let dir = tempfile::tempdir()?;
    let mut session = pmoe_runtime::Session::new(model, 512, None, Some(dir.path()))?;
    let prefix = format!(
        "<|im_start|>user\n{}Copy the number 42.<|im_end|>\n<|im_start|>assistant\n",
        "data ".repeat(256)
    );
    let prompt = session.tokenize_prompt(&prefix, true, 12)?;
    assert!(prompt.len() >= 256);
    let mut turn = session.prefill(&prompt, 12)?;
    let mut raw = Vec::new();
    session.generate(&mut turn, 6, |_, bytes| {
        raw.extend_from_slice(bytes);
        true
    })?;
    assert!(!turn.output.is_empty());
    let original = session.sequence().tokens().to_vec();
    let start = std::time::Instant::now();
    let repeated = session.save()?;
    assert_eq!(repeated.bytes_written, 0);
    println!(
        "redundant checkpoint skipped in {} us",
        start.elapsed().as_micros()
    );
    let suffix = "<|im_end|>\n<|im_start|>user\nNext<|im_end|>\n<|im_start|>assistant\n";
    let next = format!("{prefix}{}{suffix}", String::from_utf8(raw)?);
    let ids = session.tokenize_prompt(&next, true, 12)?;
    assert!(ids.starts_with(&original));
    let append = session.prefill(&ids, 12)?;
    assert_eq!(append.prefix, original.len());
    println!(
        "follow-up reused {} evaluated {}",
        append.prefix, append.evaluated
    );
    // Restore the last durable turn and return to its exact continuation.
    session.restore()?;
    assert_eq!(session.sequence().tokens(), original);
    let mut resumed = session.prefill(&ids, 12)?;
    session.generate(&mut resumed, 4, |_, _| true)?;
    let edit = session.tokenize_prompt(&format!("{next}42{suffix}"), true, 12)?;
    let changed = session.prefill(&edit, 12)?;
    assert_eq!(changed.prefix, ids.len());
    assert_eq!(changed.evaluated, edit.len() - ids.len());
    println!(
        "edited continuation reused {} evaluated {}",
        changed.prefix, changed.evaluated
    );
    let predicted = session.sequence().next_greedy;
    let mut cold = session.sequence().clone();
    cold.reset();
    for chunk in edit.chunks(8) {
        let hs = session
            .model
            .trace_batch(&mut cold, chunk, None, |_, _| {})?;
        if cold.pos() == edit.len() {
            let logits = session.model.logits_for(hs.last().unwrap())?;
            assert_eq!(predicted, Some(greedy(&logits)?));
        }
    }
    let (mut a, mut b) = (vec![], vec![]);
    cold.snapshot_state(&mut a);
    session.sequence().snapshot_state(&mut b);
    assert!(a == b, "edited continuation differs from cold replay");
    let before = session.model.cache_status();
    session
        .model
        .pressure_signal()
        .store(true, std::sync::atomic::Ordering::Release);
    session.service_pressure();
    let after = session.model.cache_status();
    assert!(after.resident_bytes < before.resident_bytes && after.trims == 1);
    assert_eq!(session.sequence().tokens(), edit);
    session.sequence().snapshot_state(&mut b);
    assert!(a == b, "reclaiming idle slots changed active state");
    Ok(())
}
