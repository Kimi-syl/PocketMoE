use pmoe_quant::{Input, Kind};
#[test]
fn dot_preserves_scalar_rounding() {
    let mut seed = 12345u32;
    let mut random = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 24) as u8
    };
    for kind in [
        Kind::Q4K,
        Kind::Q4_0,
        Kind::Q5K,
        Kind::Q8_0,
        Kind::IQ1M,
        Kind::IQ1S,
        Kind::IQ2XXS,
        Kind::IQ2XS,
        Kind::IQ2S,
    ] {
        for size in [256, 512, 2048, 8192] {
            for _ in 0..20 {
                let x: Vec<_> = (0..size).map(|_| (random() as i8) as f32 / 81.).collect();
                let mut row: Vec<_> = (0..kind.bytes(size).unwrap()).map(|_| random()).collect();
                for b in row.chunks_exact_mut(kind.block().1) {
                    if kind == Kind::IQ1M {
                        for j in 0..4 {
                            b[49 + 2 * j] = (b[49 + 2 * j] & 15) | ([0, 0, 3, 2][j] << 4);
                        }
                        continue;
                    }
                    b[1] = 0x23;
                    if matches!(kind, Kind::Q4K | Kind::Q5K) {
                        b[3] = 0x21;
                    }
                }
                let a = Input::new(kind, &x);
                if kind == Kind::Q4_0 && size == 256 {
                    let other: Vec<_> = x.iter().rev().copied().collect();
                    let b = Input::new(kind, &other);
                    assert_eq!(
                        a.kv_scores(&b, &row).map(f32::to_bits),
                        [a.portable(&row), b.portable(&row)].map(f32::to_bits)
                    );
                }
                assert_eq!(
                    a.dot(&row).to_bits(),
                    a.portable(&row).to_bits(),
                    "{kind:?}/{size}"
                );
            }
        }
    }
}
