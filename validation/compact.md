# Compact storage for Qwen4 UD-IQ1_M

This opt-in format reduces the second shard by grouping adjacent IQ4_NL codes.
It preserves each half-precision scale and all 160,003,584 embedding rows.
It changes model values. It requires the PocketMoE backend and a compatible
PocketLLM build. Keep the original GGUF pair on a separate device for recovery.

| Second file | Shard 2 | Both shards | With Q8 DFlash2 |
| --- | ---: | ---: | ---: |
| Original GGUF | 11.52 GB | 22.35 GB | 22.78 GB |
| Experimental .ple3 | 8.96 GB | 19.79 GB | 20.22 GB |
| Experimental .ple | 6.40 GB | 17.23 GB | 17.66 GB |

These decimal sizes exclude app binaries, checkpoints and any additional models.
The separate expert packer creates a further copy of shard 1 and requires
roughly 11 GB of free space. Skip it on a nearly full device.

## Convert on a computer

Build the release CLI. Set SECOND to the original second GGUF file and OUT
to a new filename with the same stem and the extension .ple for 2 bits or
.ple3 for 3 bits. Run one conversion per output file.

    cargo build --locked --release -p pmoe-cli
    target/release/pmoe compact-ple "$SECOND" "$OUT" 2
    target/release/pmoe verify-ple "$OUT"

The converter writes a temporary file, syncs it, checks a BLAKE3 digest
and publishes without overwriting an existing path. The loader checks the
format and length on open. Use verify-ple to check the entire file after a
transfer. Each format has a distinct checkpoint identity.

Use the original shard 1 and a single matching continuation in the same
model folder. The app recognizes the following pair on the compact branch.

    Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf
    Qwen4-35B-A3B-UD-IQ1_M-00002-of-00002.ple

The original second GGUF takes priority if present. The compact loader is
text-only. A compact file cannot replace the second GGUF for llama.cpp.
Keep a verified backup before moving files off a device. A device with less
than 6.4 GB free cannot stage the smaller file alongside both originals.

## Validation

On the Windows CPU reference, the original matched all 64 greedy token
positions across code, text and two agent turns. The 2-bit variant matched
60 and the 3-bit variant matched 57. Both failed strict logits parity.
This small free-running sample measures divergence, not task accuracy.
The 2-bit table also passed a separate rollback and resume test against
its own sequential target. Direct and adaptive generation agreed for all
32 tokens of the short agent speed test with that table.
