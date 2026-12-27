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
    let guesses = draft.propose(&model, first, 3)?;
    model.prefetch = true;
    let (verified, next) = draft.verify(&mut model, &mut seq, first, 4, tok.eos)?;
    model.prefetch = false;
    let mut current = first;
    for &id in &verified {
        assert_eq!(current, id);
        current = greedy(&model.step(&mut reference, id, true)?)?;
    }
    assert_eq!(next, current);
    assert_eq!(seq.tokens(), reference.tokens());
    assert_eq!(draft.policy.accepted + 1, verified.len());
    println!("anchor {first} guesses {guesses:?} confirmed {verified:?} next {next}");
    Ok(())
}
