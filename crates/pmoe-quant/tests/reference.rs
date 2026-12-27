use pmoe_quant::Kind;
use std::{fs, path::PathBuf};
#[test]
#[ignore = "requires external GGUF reference rows"]
fn rows() {
    let dir = PathBuf::from(std::env::var_os("PMOE_ROWS").unwrap());
    for id in [0, 1, 8, 12, 13, 16, 17, 20, 22, 29, 30] {
        let kind = Kind::parse(id).unwrap();
        let data = fs::read(dir.join(format!("{id}.bin"))).unwrap();
        let reference = fs::read(dir.join(format!("{id}.f32"))).unwrap();
        let mut out = vec![0f32; reference.len() / 4];
        kind.decode(&data, &mut out).unwrap();
        for (i, (v, r)) in out.iter().zip(reference.chunks_exact(4)).enumerate() {
            assert_eq!(
                v.to_le_bytes(),
                r,
                "{kind:?} value {i}: {v} vs {}",
                f32::from_le_bytes(r.try_into().unwrap())
            );
        }
    }
}
