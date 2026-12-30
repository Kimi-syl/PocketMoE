#pragma once
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
#define PMOE_ABI 1u
#define PMOE_OK 0
#define PMOE_ERROR (-1)
#define PMOE_OVERFLOW 1
#define PMOE_METAL 1u
#define PMOE_PREFETCH 2u
#define PMOE_AUTO_CACHE 4u /* grow back within cache_mib after pressure */
#define PMOE_PROMPT_LOOKUP 8u /* verified copying when no draft is loaded */
#define PMOE_ALLOW_COMPACT 1u
#define PMOE_PARSE_CONTROL 2u
#define PMOE_RESUME 4u

typedef struct PmoeHandle PmoeHandle;
typedef struct {
    uint32_t abi, capacity, cache_mib, io_workers;
    uint32_t flags, draft_max; /* 0 for adaptive, 1..6 for fixed */
    const char *first, *ple, *draft, *checkpoint_dir;
} PmoeConfig;
typedef struct {
    uint64_t prompt, cached, compacted, generated, proposed, accepted, rounds;
    uint64_t prefill_us, decode_us, first_token_us, epoch;
    uint32_t stopped, metal;
} PmoeStats;
typedef struct {
    uint64_t total_us, read_us, metal_us, hits, prefetch_hits, prefetched, requests, free_bytes;
} PmoeLayer;
/* The callback borrows bytes for one token. Buffer incomplete UTF-8 sequences.
   Return zero to stop after the current verified block. Only pmoe_stop is
   reentrant. All pointers passed to the ABI must remain live for the call. */
typedef int32_t (*PmoeEmit)(void *user, uint32_t id, const uint8_t *bytes, size_t len);
const char *pmoe_error(void); /* borrowed until next call on this thread */
PmoeHandle *pmoe_open(const PmoeConfig *config);
void pmoe_close(PmoeHandle *handle); /* after all callers have returned */
void pmoe_stop(const PmoeHandle *handle); /* safe from a second thread */
/* Issue a pressure warning from a second thread. Live slots are never
   evicted. Trimming can run here when idle, or after the active layer. */
void pmoe_memory_pressure(const PmoeHandle *handle);
typedef struct {
    uint64_t resident_bytes, budget_bytes, max_bytes, trims;
} PmoeCache;
int32_t pmoe_cache_status(const PmoeHandle *handle, PmoeCache *out);
int32_t pmoe_run(const PmoeHandle *handle, const uint8_t *prompt, size_t len,
    uint32_t max_tokens, uint32_t flags, PmoeEmit emit, void *user, PmoeStats *out);
/* Last successful run. GPU counters are sampled on the shared device queue.
   Dispatch time includes GPU execution. Expert time includes ready waits. */
typedef struct {
    uint64_t prefill_commands, prefill_gpu_us, decode_commands, decode_gpu_us;
    uint64_t decode_dispatch_us, decode_attention_us, decode_expert_us, decode_ready_us;
    uint64_t failures;
} PmoeProfile;
int32_t pmoe_profile(const PmoeHandle *handle, PmoeProfile *out);
/* Isolated trial on the loaded weights. Never reads or replaces chat history.
   The caller can cancel through pmoe_stop. Discard interrupted samples. */
#define PMOE_PROBE_DIRECT 0u
#define PMOE_PROBE_ADAPTIVE 1u
#define PMOE_PROBE_HISTORY 2u
#define PMOE_PROBE_AGENT 0u
#define PMOE_PROBE_COPY 1u
typedef struct {
    PmoeProfile profile;
    uint64_t prompt_tokens, prefill_us, first_token_us, decode_us;
    uint64_t hits, requests, proposed, accepted, lookup_proposed, lookup_accepted;
    uint32_t generated, stopped, ids[16];
} PmoeProbe;
int32_t pmoe_probe(const PmoeHandle *handle, uint32_t mode, uint32_t task, PmoeProbe *out);
const char *pmoe_gpu_diagnostic(void); /* last device failure, borrowed like pmoe_error */
void pmoe_set_background(uint32_t background); /* process-wide, no session lock */
/* Layer counts cover decode only, reset after each prompt. */
int32_t pmoe_layer(const PmoeHandle *handle, uint32_t layer, PmoeLayer *out);
int32_t pmoe_checkpoint(const PmoeHandle *handle);
int32_t pmoe_restore(const PmoeHandle *handle);
int32_t pmoe_reset(const PmoeHandle *handle);
int32_t pmoe_pack(const char *first,const char *destination);
int32_t pmoe_compare(const char *first,const char *packed);
int32_t pmoe_compact_ple(const char *second,const char *destination,uint32_t bits);
#ifdef __cplusplus
}
#endif
