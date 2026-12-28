# Milestone 2 performance checks

Target sustained decode is 30 tokens/s on iPad Air M2. Record the actual prompt
depth separately from the configured capacity. A short prompt with room for
98,304 tokens only measures short-context decoding.

## Reproduction

Set PMOE_PACKED to the packed first shard, PMOE_PLE to the original second
shard, and PMOE_DRAFT to the Q8 DFlash2 file. From the workspace root run

    cargo test --locked --release -p pmoe-runtime --test throughput -- --ignored --nocapture

On Apple hosts enable the metal feature and set PMOE_METAL=1. This test
compares two fresh sessions using the same agent prompt, 512 MiB expert cache,
four I/O workers, prefetch, and a 32-token output limit. It requires identical
greedy output. The direct session runs first, so repeat trials to assess
filesystem warming and timing noise. The adaptive policy samples direct
execution and occasionally pauses speculation when cost per emitted token
exceeds the direct estimate by over 10%. A fixed draft length bypasses timing.

## Early measurements

On Windows CPU, the 32-token agent prompt yielded 4.08 tokens/s direct and
2.59 with acceptance-based drafting. After adding timing feedback, another run
yielded 4.08 direct and 3.36 adaptive (9 accepted out of 14 proposals).

Hosted Metal run [52207457113](https://github.com/Kimi-syl/PocketMoE/actions/runs/52207457113)
measured four inputs to a synthetic 16,384 by 2,048 matrix. Median wall times
include input quantization, command submission and readback. The serial path
uses four calls to the same build. These measurements exclude routing,
storage, attention and other layers.

| Format | Serial (ms) | Grouped (ms) |
| --- | ---: | ---: |
| Q4_K | 14.132 | 5.904 |
| Q8_0 | 13.023 | 7.301 |
| IQ1_M | 16.507 | 5.254 |

## Device comparison

Use the same two shards, prompt, context depth, cache budget and output limit
for direct and adaptive runs. Log cold and warm trials separately. Record
decode_tok_s, accepted/proposed, cache hits, free memory and total layer time.
Summed asynchronous read times overlap and cannot be subtracted from elapsed
time. Compare packed and unpacked files separately. Repeat at actual 2K, 50K
and 96K depth before claiming long-context performance.

## CPU kernels and deep attention

After adding SIMD expert kernels and paired query heads, the same short
Windows test produced 5.19 tokens/s direct and 4.28 adaptive. The two paths
generated identical tokens. The original weights still matched all 64 saved
llama.cpp greedy decisions and all reported logit cosines were 1.0.

For a separate attention microbenchmark set PMOE_PACKED to shard one or
its packed equivalent and run

    cargo test --release -p pmoe-runtime --lib synthetic_deep_qsa -- --ignored --nocapture

The fixture uses real layer 3 weights and deterministic synthetic KV and
indexer data at depth 98,300. The Windows median fell from 4.158 ms to
3.527 ms for a single attention layer, with the same output fingerprint
1548543d3c3031d8. This excludes prefill, the main QKV and output projections,
and the other layers. Full-context device throughput remains unmeasured.
