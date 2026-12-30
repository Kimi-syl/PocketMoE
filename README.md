# PocketMoE

PocketMoE is an experimental local inference engine for the two-shard Qwen4-35B-A3B IQ1_M GGUF and its DFlash2 draft. The Rust workspace owns model loading, BPE, execution, sequence memory, checkpoints, and the C ABI. No engine target links llama.cpp or ggml. The optional comparison executable in `validation/` runs separately.

The target is text and agent inference on an iPad Air M2. This is a development build. The CPU reference produces greedy output. Device throughput, thermal stability and sustained 96k-depth operation are unverified. The 30 tokens/s target is a goal. See [Milestone 2 measurements](validation/milestone2.md) and [optional compact storage](validation/compact.md).

## Build and run

Use current stable Rust with the 2024 edition. Model files stay local. Shard two must contain `per_layer_token_embd.weight`.

```sh
cargo test --workspace --locked --release
cargo build --locked --release -p pmoe-cli -p pmoe-ffi
target/release/pmoe inspect "$FIRST"
target/release/pmoe pack "$FIRST" ./model.pmoe
target/release/pmoe compare "$FIRST" ./model.pmoe
target/release/pmoe bench ./model.pmoe "$PLE" validation/code.txt 16 98304
```

The first model argument to `bench` accepts the direct first GGUF shard or its packed file. Packing preserves the original quant blocks and lays out each expert's gate, up, and down projections together at a 4096-byte boundary. It creates a new file and verifies the result. It never packs shard two. The optional `retire-source` command requires an explicit deletion flag and a complete source comparison. Keep both originals until you have tested your deployment.

The CLI measures prefill separately using 8-token batched passes. The first output is available from the last prefill projection, so 16 generated tokens correspond to 15 timed decode calls. Set `PMOE_PREFETCH=1` to measure speculative next-layer router reads. DFlash2 is available through the session and C APIs with batched verification across anchor and draft tokens, deduplicated per-layer expert I/O, lazy LM-head scoring, and bit-exact recurrent/KV rollback on rejection.

## Architecture

- Each of 40 target layers maintains four residual streams. The CPU path implements PLE, 30 gated DeltaNet layers, 10 QSA layers with four-token index pools, top-eight routed experts and a shared expert.
- Positional reads feed a bounded expert ring with per-layer working-set-adaptive residency (ghost frequency + recency blending) so small budgets retain hot experts per layer without loop thrashing. Prefetch ranking combines aggregated next-router probability with an online-learned prerouter: per layer pair, co-occurrence counts from single-token decode (saturating u8, periodic halving, ~2.6 MiB) predict next-layer experts the router applied to the current hidden state cannot see, issued in ranked order under the adaptive lookahead limit with demand misses ahead of queued prefetch, a demanded prefetch promoted out of the lookahead queue, and one I/O worker reserved for demand reads. The GPU path uses shared Metal buffers. The first shard can be cached without mapping the full model. PLE embeddings stay on disk.
- KV and indexer pages are allocated in 64-token increments. At 98,304 tokens they occupy 675 MiB, plus about 63 MiB of recurrent state. The optional DFlash2 model, dense matrices, allocator overhead and expert slots require additional memory.
- Sessions reuse append-only prefixes. A changed prompt can reuse a compatible saved prefix. Other edits require replay because recurrent state cannot be truncated like KV. Chat compaction retains the system instructions and newest exchanges. Callers can disable compaction and handle overflow themselves.
- Saving writes newly dirty pages, then atomically publishes a manifest with the complete FP32 recurrent state. Restoring starts with a cold draft history. Checkpoints contain prompt tokens and model state in plaintext. Use one private app directory per session and one writer per directory.
- The Metal backend reuses weights across up to four tokens and groups up to 64 routed token/expert pairs in two command buffers. The CPU handles activation quantization, attention, recurrence and routing. When at least 16 experts are pinned and just one single-use expert is still loading, the CPU handles that expert concurrently with the Metal batch. The CPU IQ kernels use NEON or AVX2 when available.

## Apple integration

The public interface is in [pocketmoe.h](include/pocketmoe.h). [smoke.c](validation/smoke.c) exercises streaming, cancellation, status, checkpoint restoration, and layer metrics. The opt-in Metal backend needs an Apple SDK and the Metal toolchain.

```sh
rustup target add aarch64-apple-ios
cargo test --release -p pmoe-metal --features metal --test parity
IPHONEOS_DEPLOYMENT_TARGET=17.0 cargo build --locked --release -p pmoe-ffi --features metal --target aarch64-apple-ios
```

The build script embeds the metallib in the static library. A GPU parity test requires a Metal device. Successful compilation alone does not establish GPU parity.

## Validation

The [Windows runner](validation/windows.ps1) takes paths to a clean llama.cpp checkout at `9835ebd03ce75497e8c6ab04397d1ef4a5c47ebe`, original shard one, packed weights, shard two, and a scratch output directory. Use a Visual Studio developer shell with Ninja and MinGW g++ on PATH. Set `PMOE_DRAFT` to the DFlash2 GGUF before real-model tests.

```powershell
./validation/windows.ps1 -Llama $llama -First $first -Packed $packed -Ple $ple -Output $out -Steps 16
./validation/windows.ps1 -Llama $llama -First $first -Packed $packed -Ple $ple -Output $out -Steps 16 -Native -OracleOnly
```

[Measured Windows runs](validation/results/windows-comparison.jsonl) use 98,304 **capacity** at actual prompt depths of 31, 21, 32 and 72 tokens. All 64 greedy choices matched the portable pinned build with cosine above 0.9999. That build disables native SIMD and repacking to control reduction order. The optimized pinned build runs faster. It differs from the portable reference on the first agent turn at generated token 15, so the second agent turn no longer shares an identical input. The comparison script excludes logits after histories diverge. These short runs provide an initial diagnostic and do not measure an iPad.

Quantization codebook data in `crates/pmoe-quant/src/*.bin` comes from the ggml quantization tables under the [included MIT notice](crates/pmoe-quant/CODEBOOK-LICENSE). No weights or model-derived reference tensors are distributed.
