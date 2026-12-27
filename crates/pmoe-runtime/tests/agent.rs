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
