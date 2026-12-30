#!/usr/bin/env bash
# Manual CI only. Fetch the public model at the same revision as the CPU fixture.
set -euo pipefail
root="$(mktemp -d)"
df -h "$root"
sysctl -n machdep.cpu.brand_string
sysctl -n hw.memsize
base=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad
export PMOE_PACKED="$root/first.gguf" PMOE_PLE="$root/second.gguf" PMOE_DRAFT="$root/draft.gguf" PMOE_METAL=1
export PMOE_CACHE_MIB=1536 PMOE_CHECK_ORACLE=1 PMOE_COMPARE_CPU=1
fetch() {
    echo "Fetching $1"
    curl --fail --silent --show-error --location --retry 3 --connect-timeout 30 --speed-limit 100000 --speed-time 60 "${4:-$base}/$1" -o "$2"
    printf '%s  %s\n' "$3" "$2" | shasum -a 256 -c -
}
test "$(df -k "$root" | tail -1 | awk '{print $4}')" -gt 23000000
fetch MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf "$PMOE_DRAFT" 641fb7844ce537112ac48b6a73d24dc5069eddb206e8a4f9e2fe21511640546c
quant=IQ1_M
first_base=$base
digest=0853d8fb30bf39283ae641ace1a882db3525618c7a3e08c0dd56c9d4655810fe
if [[ "${PIPELINE:-false}" == true && "${QUALITY:-false}" != true ]]; then
    dynamic=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda
    case "${PIPELINE_MODEL:-original}" in
        original) ;;
        dynamic35-iq1m)
            first_base=$dynamic
            digest=f531de246bfa3f7d1a5b4a3c8e5782a6637ca29b50d2cdef93287eb86ca8e83e ;;
        dynamic35-iq1s)
            first_base=$dynamic
            quant=IQ1_S
            digest=defe6c22cfd4134054eb8fdd157834f01c69e6c8855b124a170f429f1496c053 ;;
        *) echo "Unknown pipeline_model" >&2; exit 1 ;;
    esac
fi
# All three first shards use the same SHA-256 checked PLE table.
fetch "UD-$quant/Qwen4-35B-A3B-UD-$quant-00001-of-00002.gguf" "$PMOE_PACKED" "$digest" "$first_base" &
first_pid=$!
fetch UD-IQ1_M/Qwen4-35B-A3B-UD-IQ1_M-00002-of-00002.gguf "$PMOE_PLE" 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4
wait "$first_pid"
if [[ "${QUALITY:-false}" == true ]]; then
    cargo build --locked --release -p pmoe-cli --features metal
    cli=target/release/pmoe
    export PMOE_PREFETCH=1
    PMOE_LOGITS_DIR=results/quality/original "$cli" record "$PMOE_PACKED" "$PMOE_PLE" validation/oracle 16
    "$cli" compact-ple "$PMOE_PLE" "$root/compact.ple3" 3
    PMOE_LOGITS_DIR=results/quality/compact "$cli" record "$PMOE_PACKED" "$root/compact.ple3" validation/oracle 16
    exit 0
fi
if [[ "${PIPELINE:-false}" == true ]]; then
    test "$(df -k "$root" | tail -1 | awk '{print $4}')" -gt 15000000
    cargo build --locked --release -p pmoe-cli --features metal
    target/release/pmoe pack "$PMOE_PACKED" "$root/first.pmoe"
    target/release/pmoe compact-ple "$PMOE_PLE" "$root/second.ple1" 1
    export PMOE_PACKED="$root/first.pmoe" PMOE_PLE="$root/second.ple1"
    unset PMOE_CHECK_ORACLE PMOE_COMPARE_CPU
    cargo test --locked --release -p pmoe-runtime --features metal --test pipeline -- --ignored --nocapture
    cargo test --locked --release -p pmoe-runtime --features metal --lib synthetic_deep_qsa -- --ignored --nocapture
    cargo test --locked --release -p pmoe-ffi --features metal isolated_probes_preserve_live_turn -- --ignored --nocapture
    exit 0
fi
cargo test --locked --release -p pmoe-runtime --features metal --test throughput -- --ignored --nocapture
