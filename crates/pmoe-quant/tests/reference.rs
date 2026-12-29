use pmoe_quant::Kind;
use std::{fs, path::PathBuf};
#[test]
#[ignore = "requires external GGUF reference rows"]
fn rows() {
    let dir = PathBuf::from(std::env::var_os("PMOE_ROWS").unwrap());
    // UD-IQ1_S uses type 19 in place of type 22 in the original fixture.
    let iq = if dir.join("19.bin").exists() { 19 } else { 22 };
    for id in [0, 1, 8, 12, 13, 16, 17, iq, 20, 29, 30] {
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

// The first two ordered grid vectors are [-1;8] and [1,-1,...,-1].
// Check multiplication and shift signs independently of SIMD.
#[test]
fn iq1s_packed_header() {
    let kind = Kind::parse(19).unwrap();
    assert_eq!(kind.bytes(256).unwrap(), 50);
    let mut block = [0u8; 50];
    block[0..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // fp16 1.0
    block[3] = 1;
    block[6] = 1;
    block[34..36].copy_from_slice(&0x2000u16.to_le_bytes()); // 5 * (+1/8)
    block[36..38].copy_from_slice(&0xf000u16.to_le_bytes()); // 15 * (-1/8)
    let mut row = [0.; 256];
    kind.decode(&block, &mut row).unwrap();
    assert_eq!(row[..8], [-4.375; 8]);
    assert_eq!(row[8], 5.625);
    assert_eq!(row[9..32], [-4.375; 23]);
    assert_eq!(row[32], 13.125);
    assert_eq!(row[33..64], [-16.875; 31]);
    assert_eq!(row[64..], [-0.875; 192]);
}
