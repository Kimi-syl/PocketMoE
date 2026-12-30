#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstring>
#include <cstdio>
#include <mutex>
#include "shader_bytes.h"

namespace {
struct Job {
    void *handle;
    uint32_t offset, kind, rows, cols, stride;
    const int8_t *q;
    const float *d;
    float *result;
};
struct Projection {
    void *handle;
    uint32_t kind, rows, stride;
    float *result;
};
struct Blend {
    void *handle;
    uint32_t kind, stride;
    const float *inputs, *inject;
};
struct MixerSpec {
    void *gammaHandle;
    void *downHandle;
    uint32_t downKind, downRows, downStride;
    void *upHandle;
    uint32_t upKind, upStride;
};
struct DeltaSpec {
    MixerSpec attnMix;
    void *qkvzHandle;
    uint32_t qkvzKind, qkvzStride;
    void *baHandle;
    uint32_t baKind, baStride;
    void *paramsHandle;
    void *ssmOutHandle;
    uint32_t ssmOutKind, ssmOutStride;
    MixerSpec ffnMix;
};
struct DeltaStepParams {
    uint32_t tokens, replayCount;
};
struct ExpertRun { uint64_t weight; uint32_t first, count; };
static_assert(sizeof(ExpertRun) == 16 && 768 + 64 * sizeof(ExpertRun) <= 4096);
struct RoutedParams { uint32_t kind, rows, cols, stride, offset, upOffset, blockBytes, outStep; };
struct MoeTask {
    void *handle;
    uint32_t gateOffset, upOffset, downOffset;
    uint32_t gateKind, upKind, downKind;
    uint32_t gateStride, upStride, downStride;
    uint32_t token;
    float weight;
    uint32_t rank;
};
struct MoeShared {
    void *gateHandle, *upHandle, *downHandle;
    uint32_t gateOffset, upOffset, downOffset;
    uint32_t gateKind, upKind, downKind;
    uint32_t gateStride, upStride, downStride;
};
struct MoeTokenIn {
    const int8_t *routedQ;
    const float *routedD;
    uint32_t routedDBytes;
    const int8_t *sharedQ;
    const float *sharedD;
    uint32_t sharedDBytes;
    float sharedAlpha;
};
struct Params { uint32_t kind, rows, cols, stride, offset, tokens, qStep, dStep, oStep; };
struct SwiGluParams { uint32_t count, cols, gateStride, upStride, qStride, dStride, block32; };
struct ReduceParams { uint32_t tokens, rows, downStride, hasShared, sharedOffset, start[9]; };
struct MixerNormParams { uint32_t tokens, qStep, dStep; };
struct MixerSiluParams { uint32_t tokens, zStride, qStep, dStep, block32, hasInject; };
struct MixerCombineParams { uint32_t tokens, gateStride, need256, need32; };
struct DraftParams { uint32_t tokens, pos, ctx; };
struct DraftSpec {
    const float *gamma_attn, *gamma_ffn, *gamma_q, *gamma_k, *base_attn, *base_ffn;
    void *attn_proj, *q, *k, *v, *out, *ffn_proj, *gate, *up, *down;
};

id<MTLDevice> device;
id<MTLCommandQueue> queue;
id<MTLComputePipelineState> psoF32_1row, psoF32_1, psoF32_n;
id<MTLComputePipelineState> psoBF16_1row, psoBF16_1, psoBF16_n;
id<MTLComputePipelineState> psoQ8_1row, psoQ8_1, psoQ8_n;
id<MTLComputePipelineState> psoQ4K_1, psoQ4K_n;
id<MTLComputePipelineState> psoQ5K_1, psoQ5K_n;
id<MTLComputePipelineState> psoIQ1M_1, psoIQ1M_n;
id<MTLComputePipelineState> psoIQ1S_1, psoIQ1S_n;
id<MTLComputePipelineState> psoIQ2XXS_1, psoIQ2XXS_n;
id<MTLComputePipelineState> psoIQ2XS_1, psoIQ2XS_n;
id<MTLComputePipelineState> psoIQ2S_1, psoIQ2S_n;
id<MTLComputePipelineState> psoRouted;
id<MTLComputePipelineState> psoPools, psoSparseScores, psoSparseValues, psoSparseMerge;
id<MTLComputePipelineState> psoSwiGlu, psoReduce, psoQuant, psoResidual, psoResidualSave;
id<MTLComputePipelineState> psoMixNorm, psoMixSilu, psoMixCombine, psoMixCombineQuant;
id<MTLComputePipelineState> psoDeltaConv, psoDeltaRecur, psoDeltaGate;
id<MTLComputePipelineState> psoDraftNorm, psoDraftConvIn, psoDraftConvOut, psoDraftRope, psoDraftAttn, psoDraftSwiGlu;

id<MTLBuffer> grids, activation, scales, output;
id<MTLBuffer> moeGate, moeMidQ, moeMidD, moeDown;
id<MTLBuffer> mixIn, mixNorm, moeMeta;
id<MTLBuffer> ffnQ256, ffnD256, ffnQ32, ffnD32;
id<MTLBuffer> deltaQkvz, deltaBa, deltaConv, deltaFactors, deltaMid, deltaInject, dummyTape, moePostHs;
id<MTLBuffer> draftH, draftX, draftY, draftHidden, draftQ, draftK, draftV, draftCoeff;
id<MTLBuffer> draftGate, draftUp, draftQA, draftDA, draftCtx, draftGA, draftGF, draftGQ, draftGK, draftBA, draftBF;
// Activations left valid by the previous chained command. The residual stays
// in mixIn; the final MoE input stays quantized for both supported block sizes.
bool residualResident = false, ffnResident = false;
size_t residualTokens = 0, ffnTokens = 0;
std::mutex lock;
// Each synchronous call reports on the submitting thread, including Rayon workers.
thread_local char lastError[512] = {};
// Keep lifecycle notifications independent of the (much longer) encoding and
// readback lock. At most one command is in flight on the shared scratch arena.
std::mutex submission;
bool paused = false;
id<MTLCommandBuffer> pending;

bool finish(id<MTLCommandBuffer> command, const char *operation, uint64_t *ns) {
    {
        std::lock_guard<std::mutex> guard(submission);
        if (paused) {
            std::snprintf(lastError, sizeof(lastError), "%s paused before commit", operation);
            return false;
        }
        [command commit];
        pending = command;
    }
    [command waitUntilCompleted];
    {
        std::lock_guard<std::mutex> guard(submission);
        pending = nil;
    }
    if (command.status != MTLCommandBufferStatusCompleted) {
        NSError *error = command.error;
        std::snprintf(lastError, sizeof(lastError),
                      "%s status=%ld domain=%s code=%ld reason=%s", operation,
                      long(command.status), error.domain.UTF8String ?: "unknown",
                      long(error.code), error.localizedDescription.UTF8String ?: "unknown");
        NSLog(@"PocketMoE %s", lastError);
        return false;
    }
    *ns = command.GPUEndTime > command.GPUStartTime
        ? uint64_t((command.GPUEndTime - command.GPUStartTime) * 1.e9) : 0;
    return true;
}

constexpr size_t align256(size_t n) { return (n + 255) & ~size_t(255); }

id<MTLComputePipelineState> makePso(id<MTLLibrary> lib, NSString *name) {
    NSError *error = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) { NSLog(@"PocketMoE missing kernel %@: %@", name, error); return nil; }
    id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&error];
    if (!pso || pso.threadExecutionWidth != 32) {
        NSLog(@"PocketMoE PSO %@ failed (simd32 required): %@", name, error);
        return nil;
    }
    return pso;
}

void encodeProjection(
    id<MTLComputeCommandEncoder> encoder,
    id<MTLBuffer> weights,
    id<MTLBuffer> actBuf, size_t actOff,
    id<MTLBuffer> scaleBuf, size_t scaleOff,
    id<MTLBuffer> outBuf, size_t outOff,
    const Params &p)
{
    id<MTLComputePipelineState> pso = nil;
    size_t rowsPerSg = 1;
    bool needsGrid = false;
    const bool single = (p.tokens == 1);
    const bool smallRows = single && (p.rows <= 512);
    switch (p.kind) {
        case 0:
            pso = single ? (smallRows ? psoF32_1row : psoF32_1) : psoF32_n;
            rowsPerSg = (single && !smallRows) ? 4 : 1;
            break;
        case 30:
            pso = single ? (smallRows ? psoBF16_1row : psoBF16_1) : psoBF16_n;
            rowsPerSg = (single && !smallRows) ? 4 : 1;
            break;
        case 8:
            pso = single ? (smallRows ? psoQ8_1row : psoQ8_1) : psoQ8_n;
            rowsPerSg = single ? (smallRows ? 1 : 4) : 2;
            break;
        case 12:
            pso = (single && p.rows > 260) ? psoQ4K_1 : psoQ4K_n;
            rowsPerSg = (single && p.rows > 260) ? 4 : 2;
            break;
        case 13:
            pso = (single && p.rows > 260) ? psoQ5K_1 : psoQ5K_n;
            rowsPerSg = (single && p.rows > 260) ? 4 : 2;
            break;
        case 29: pso = single ? psoIQ1M_1   : psoIQ1M_n;   rowsPerSg = single ? 4 : 2; needsGrid = true; break;
        case 19: pso = single ? psoIQ1S_1   : psoIQ1S_n;   rowsPerSg = single ? 4 : 2; needsGrid = true; break;
        case 16: pso = single ? psoIQ2XXS_1 : psoIQ2XXS_n; rowsPerSg = single ? 4 : 2; needsGrid = true; break;
        case 17: pso = single ? psoIQ2XS_1  : psoIQ2XS_n;  rowsPerSg = single ? 4 : 2; needsGrid = true; break;
        default: pso = single ? psoIQ2S_1   : psoIQ2S_n;   rowsPerSg = single ? 4 : 2; needsGrid = true; break;
    }
    [encoder setComputePipelineState:pso];
    [encoder setBuffer:weights offset:0 atIndex:0];
    [encoder setBuffer:actBuf offset:actOff atIndex:1];
    [encoder setBuffer:scaleBuf offset:scaleOff atIndex:2];
    [encoder setBuffer:outBuf offset:outOff atIndex:3];
    if (needsGrid) [encoder setBuffer:grids offset:0 atIndex:4];
    [encoder setBytes:&p length:sizeof(p) atIndex:5];
    size_t groups = (size_t(p.rows) + rowsPerSg - 1) / rowsPerSg;
    size_t threads = groups * 32;
    size_t tg = std::min<size_t>(128, threads);
    [encoder dispatchThreads:MTLSizeMake(threads, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}
}

extern "C" void pm_gpu_background(bool background) {
    @autoreleasepool {
        id<MTLCommandBuffer> committed = nil;
        {
            std::lock_guard<std::mutex> guard(submission);
            paused = background;
            if (background) committed = pending;
        }
        if (committed && committed.status == MTLCommandBufferStatusCommitted) {
            [committed waitUntilScheduled];
        }
    }
}

extern "C" const char *pm_gpu_error() {
    return lastError[0] ? lastError : "Metal descriptor or encoder unavailable";
}

extern "C" bool pm_gpu_init(const int8_t *bytes, size_t size) {
    @autoreleasepool {
        device = MTLCreateSystemDefaultDevice();
        if (!device || size != (256 + 512 + 1024 + 2048) * 8) return false;
        NSError *error = nil;
        dispatch_data_t data = dispatch_data_create(libraryBytes, sizeof(libraryBytes),
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        id<MTLLibrary> lib = [device newLibraryWithData:data error:&error];
        if (!lib) { NSLog(@"PocketMoE metallib %@", error); return false; }
        psoF32_1row  = makePso(lib, @"pmoe_f32_1row");
        psoF32_1     = makePso(lib, @"pmoe_f32_1");
        psoF32_n     = makePso(lib, @"pmoe_f32_n");
        psoBF16_1row = makePso(lib, @"pmoe_bf16_1row");
        psoBF16_1    = makePso(lib, @"pmoe_bf16_1");
        psoBF16_n    = makePso(lib, @"pmoe_bf16_n");
        psoQ8_1row   = makePso(lib, @"pmoe_q8_0_1row");
        psoQ8_1      = makePso(lib, @"pmoe_q8_0_1");
        psoQ8_n      = makePso(lib, @"pmoe_q8_0_n");
        psoQ4K_1     = makePso(lib, @"pmoe_q4k_1");
        psoQ4K_n     = makePso(lib, @"pmoe_q4k_n");
        psoQ5K_1     = makePso(lib, @"pmoe_q5k_1");
        psoQ5K_n     = makePso(lib, @"pmoe_q5k_n");
        psoIQ1M_1    = makePso(lib, @"pmoe_iq1m_1");
        psoIQ1M_n    = makePso(lib, @"pmoe_iq1m_n");
        psoIQ1S_1    = makePso(lib, @"pmoe_iq1s_1");
        psoIQ1S_n    = makePso(lib, @"pmoe_iq1s_n");
        psoIQ2XXS_1  = makePso(lib, @"pmoe_iq2xxs_1");
        psoIQ2XXS_n  = makePso(lib, @"pmoe_iq2xxs_n");
        psoIQ2XS_1   = makePso(lib, @"pmoe_iq2xs_1");
        psoIQ2XS_n   = makePso(lib, @"pmoe_iq2xs_n");
        psoIQ2S_1    = makePso(lib, @"pmoe_iq2s_1");
        psoIQ2S_n    = makePso(lib, @"pmoe_iq2s_n");
        if (device.argumentBuffersSupport == MTLArgumentBuffersTier2) {
            psoRouted = makePso(lib, @"pmoe_routed");
        }
        psoQuant     = makePso(lib, @"pmoe_project_quant");
        psoResidual  = makePso(lib, @"pmoe_residual");
        psoSwiGlu    = makePso(lib, @"pmoe_swiglu_quant");
        psoResidualSave = makePso(lib, @"pmoe_residual_save");
        psoReduce    = makePso(lib, @"pmoe_weighted_reduce");
        psoMixNorm   = makePso(lib, @"pmoe_mixer_norm_q8");
        psoMixSilu   = makePso(lib, @"pmoe_mixer_silu_quant");
        psoMixCombine = makePso(lib, @"pmoe_mixer_combine");
        psoMixCombineQuant = makePso(lib, @"pmoe_mixer_combine_quant");
        psoDeltaConv = makePso(lib, @"pmoe_delta_conv_norm");
        psoDeltaRecur = makePso(lib, @"pmoe_delta_recur");
        psoDeltaGate = makePso(lib, @"pmoe_delta_norm_gate");
        psoPools = makePso(lib, @"pmoe_pool_scores");
        psoSparseScores = makePso(lib, @"pmoe_sparse_scores");
        psoSparseValues = makePso(lib, @"pmoe_sparse_values");
        psoSparseMerge = makePso(lib, @"pmoe_sparse_merge");
        psoDraftNorm = makePso(lib, @"draft_norm_quant");
        psoDraftConvIn = makePso(lib, @"draft_conv_input");
        psoDraftConvOut = makePso(lib, @"draft_conv_residual");
        psoDraftRope = makePso(lib, @"draft_norm_rope");
        psoDraftAttn = makePso(lib, @"draft_attention");
        psoDraftSwiGlu = makePso(lib, @"draft_swiglu_quant");
        if (!psoF32_1row || !psoF32_1 || !psoF32_n ||
            !psoBF16_1row || !psoBF16_1 || !psoBF16_n ||
            !psoQ8_1row || !psoQ8_1 || !psoQ8_n ||
            !psoQ4K_1 || !psoQ4K_n || !psoQ5K_1 || !psoQ5K_n ||
            !psoIQ1M_1 || !psoIQ1M_n || !psoIQ1S_1 || !psoIQ1S_n ||
            !psoIQ2XXS_1 || !psoIQ2XXS_n || !psoIQ2XS_1 || !psoIQ2XS_n || !psoIQ2S_1 || !psoIQ2S_n ||
            !psoQuant || !psoResidual || !psoResidualSave || !psoSwiGlu || !psoReduce ||
            !psoMixNorm || !psoMixSilu || !psoMixCombine || !psoMixCombineQuant ||
            !psoDeltaConv || !psoDeltaRecur || !psoDeltaGate ||
            !psoDraftNorm || !psoDraftConvIn || !psoDraftConvOut ||
            !psoDraftRope || !psoDraftAttn || !psoDraftSwiGlu) {
            return false;
        }
        queue = [device newCommandQueue];
        grids      = [device newBufferWithBytes:bytes length:size options:MTLResourceStorageModeShared];
        activation = [device newBufferWithLength:1024 * 1024 options:MTLResourceStorageModeShared];
        scales     = [device newBufferWithLength:32 * 1024 options:MTLResourceStorageModeShared];
        output     = [device newBufferWithLength:8 * 1024 * 1024 options:MTLResourceStorageModeShared];
        // Gate then up for each task. The same storage is reused after SwiGLU.
        moeGate    = [device newBufferWithLength:72 * 1024 * sizeof(float) options:MTLResourceStorageModePrivate];
        moeMidQ    = [device newBufferWithLength:72 * 512 options:MTLResourceStorageModePrivate];
        moeMidD    = [device newBufferWithLength:72 * 256 options:MTLResourceStorageModePrivate];
        moeDown    = [device newBufferWithLength:72 * 2048 * sizeof(float) options:MTLResourceStorageModePrivate];
        mixIn      = [device newBufferWithLength:8 * 8192 * sizeof(float) options:MTLResourceStorageModeShared];
        mixNorm    = [device newBufferWithLength:8 * 8192 * sizeof(float) options:MTLResourceStorageModePrivate];
        moeMeta    = [device newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        ffnQ256    = [device newBufferWithLength:8 * 2048 options:MTLResourceStorageModePrivate];
        ffnD256    = [device newBufferWithLength:8 * 8 * sizeof(float) options:MTLResourceStorageModePrivate];
        ffnQ32     = [device newBufferWithLength:8 * 2048 options:MTLResourceStorageModePrivate];
        ffnD32     = [device newBufferWithLength:8 * 64 * sizeof(float) options:MTLResourceStorageModePrivate];
        deltaQkvz  = [device newBufferWithLength:8 * 12288 * sizeof(float) options:MTLResourceStorageModePrivate];
        deltaBa    = [device newBufferWithLength:8 * 64 * sizeof(float) options:MTLResourceStorageModeShared];
        deltaConv = [device newBufferWithLength:8 * 8192 * sizeof(float) options:MTLResourceStorageModePrivate];
        deltaFactors = [device newBufferWithLength:8 * 64 * sizeof(float) options:MTLResourceStorageModePrivate];
        deltaMid   = [device newBufferWithLength:8 * 4096 * sizeof(float) options:MTLResourceStorageModePrivate];
        deltaInject = [device newBufferWithLength:8 * 4 * sizeof(float) options:MTLResourceStorageModePrivate];
        dummyTape = [device newBufferWithLength:256 options:MTLResourceStorageModePrivate];
        moePostHs  = [device newBufferWithLength:8 * 8192 * sizeof(float) options:MTLResourceStorageModeShared];
        auto draftBuf = [&](size_t bytes) {
            return [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        };
        draftH       = draftBuf(8 * 2048 * sizeof(float));
        draftX       = draftBuf(8 * 2048 * sizeof(float));
        draftY       = draftBuf(8 * 2048 * sizeof(float));
        draftHidden  = draftBuf(8 * 2048 * sizeof(float));
        draftQ       = draftBuf(8 * 2048 * sizeof(float));
        draftK       = draftBuf(8 * 256 * sizeof(float));
        draftV       = draftBuf(8 * 256 * sizeof(float));
        draftCoeff   = draftBuf(8 * 512 * sizeof(float));
        draftGate    = draftBuf(8 * 6144 * sizeof(float));
        draftUp      = draftBuf(8 * 6144 * sizeof(float));
        draftQA      = draftBuf(8 * 6144);
        draftDA      = draftBuf(8 * 192 * sizeof(float));
        draftCtx     = draftBuf(2048 * 512 * sizeof(float));
        draftGA      = draftBuf(2048 * sizeof(float));
        draftGF      = draftBuf(2048 * sizeof(float));
        draftGQ      = draftBuf(128 * sizeof(float));
        draftGK      = draftBuf(128 * sizeof(float));
        draftBA      = draftBuf(8192 * sizeof(float));
        draftBF      = draftBuf(8192 * sizeof(float));
        return queue && grids && activation && scales && output &&
               moeGate && moeMidQ && moeMidD && moeDown &&
               mixIn && mixNorm && moeMeta &&
               ffnQ256 && ffnD256 && ffnQ32 && ffnD32 &&
               deltaQkvz && deltaBa && deltaConv && deltaFactors && deltaMid && deltaInject && dummyTape && moePostHs &&
               draftH && draftX && draftY && draftHidden && draftQ && draftK && draftV && draftCoeff &&
               draftGate && draftUp && draftQA && draftDA && draftCtx && draftGA && draftGF &&
               draftGQ && draftGK && draftBA && draftBF;
    }
}

extern "C" void *pm_gpu_alloc(size_t n, uint8_t **mapping) {
    @autoreleasepool {
        id<MTLBuffer> buffer = [device newBufferWithLength:n options:MTLResourceStorageModeShared];
        *mapping = (uint8_t *)buffer.contents;
        if (!*mapping) return nullptr;
        return (__bridge_retained void *)buffer;
    }
}

extern "C" void pm_gpu_free(void *handle) {
    @autoreleasepool { id<MTLBuffer> release = (__bridge_transfer id<MTLBuffer>)handle; (void)release; }
}

extern "C" bool pm_gpu_batch(const Job *jobs, size_t count, uint64_t *ns) {
    @autoreleasepool {
        lastError[0] = 0;
        std::lock_guard<std::mutex> guard(lock);
        if (!count || count > 128) return false;
        size_t qCursor = 0, dCursor = 0, oCursor = 0, offsets[128] = {};
        id<MTLCommandBuffer> command = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder =
            [command computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!encoder) return false;
        size_t remaining = 0;
        for (size_t i = 0; i < count; ++i) {
            const Job &j = jobs[i];
            id<MTLBuffer> weights = (__bridge id<MTLBuffer>)j.handle;
            const bool isFloat = (j.kind == 0 || j.kind == 30);
            const size_t qBytes = isFloat ? size_t(j.cols) * sizeof(float) : size_t(j.cols);
            const size_t dBytes = isFloat ? 0 : (j.cols / (j.kind == 8 ? 32 : 256) * sizeof(float));
            const size_t oBytes = size_t(j.rows) * sizeof(float);
            if (qCursor + qBytes > activation.length || dCursor + dBytes > scales.length ||
                oCursor + oBytes > output.length || size_t(j.offset) + size_t(j.rows) * j.stride > weights.length) {
                [encoder endEncoding];
                return false;
            }
            std::memcpy((char *)activation.contents + qCursor, j.q, qBytes);
            if (dBytes) std::memcpy((char *)scales.contents + dCursor, j.d, dBytes);
            offsets[i] = oCursor;
            if (remaining) {
                --remaining;
                qCursor += align256(qBytes);
                dCursor += align256(dBytes);
                oCursor += align256(oBytes);
                continue;
            }
            while (remaining < 3 && i + remaining + 1 < count) {
                const Job &other = jobs[i + remaining + 1];
                if (other.handle != j.handle || other.offset != j.offset || other.kind != j.kind ||
                    other.cols != j.cols || other.rows != j.rows || other.stride != j.stride) break;
                ++remaining;
            }
            const uint32_t qStep = isFloat
                ? uint32_t(align256(qBytes) / sizeof(float))
                : uint32_t(align256(qBytes));
            Params p = {
                j.kind, j.rows, j.cols, j.stride, j.offset, uint32_t(remaining + 1),
                qStep, uint32_t(align256(dBytes) / 4), uint32_t(align256(oBytes) / 4)
            };
            encodeProjection(encoder, weights, activation, qCursor, scales, dCursor, output, oCursor, p);
            qCursor += align256(qBytes);
            dCursor += align256(dBytes);
            oCursor += align256(oBytes);
        }
        [encoder endEncoding];
        if (!finish(command, "projection", ns)) return false;
        for (size_t i = 0; i < count; ++i) {
            std::memcpy(jobs[i].result, (char *)output.contents + offsets[i], jobs[i].rows * sizeof(float));
        }
        return true;
    }
}

namespace {
// Encode full MoE (gate+up -> SwiGLU+quant -> down -> weighted reduction) into
// `reduceOut` on an existing concurrent encoder. Assumes `lock` is held.
bool encodeMoeStages(
    id<MTLComputeCommandEncoder> encoder,
    uint32_t inCols, uint32_t hiddenRows, uint32_t outRows,
    const MoeTokenIn *tokensIn, size_t tokenCount,
    const MoeTask *tasks, size_t taskCount,
    const MoeShared *shared, bool allowGrouped, bool cachedFfn,
    id<MTLBuffer> reduceOut)
{
    if (!tokenCount || tokenCount > 8 || !taskCount || taskCount > 64) return false;
    if (inCols != 2048 || hiddenRows != 512 || outRows != 2048) return false;
    const size_t totalVecs = taskCount + (shared ? tokenCount : 0);
    if (totalVecs > 72) return false;
    if (cachedFfn && (tokenCount != 1 || !ffnResident || ffnTokens != 1)) return false;
    const MoeTask &layout = tasks[0];
    if (cachedFfn) {
        if ((layout.gateKind == 8) != (layout.upKind == 8) ||
            (shared && (shared->gateKind == 8) != (shared->upKind == 8))) return false;
    }
    id<MTLBuffer> routedAct = (layout.gateKind == 8) ? ffnQ32 : ffnQ256;
    id<MTLBuffer> routedScale = (layout.gateKind == 8) ? ffnD32 : ffnD256;

    const size_t qStep = align256(inCols);
    const size_t dStepBytes = 256;
    if (totalVecs * qStep > activation.length || totalVecs * dStepBytes > scales.length) return false;
    char *actPtr = (char *)activation.contents;
    char *scPtr = (char *)scales.contents;

    uint32_t *metaIndices = (uint32_t *)((char *)moeMeta.contents + 0);
    float *metaWeights = (float *)((char *)moeMeta.contents + 256);
    float *metaAlphas = (float *)((char *)moeMeta.contents + 512);

    bool grouped = allowGrouped && !cachedFfn && psoRouted &&
        (layout.gateKind == 16 || layout.gateKind == 29) &&
        layout.gateKind == layout.upKind &&
        (layout.downKind == 16 || layout.downKind == 17 || layout.downKind == 22);
    auto *runs = reinterpret_cast<ExpertRun *>((char *)moeMeta.contents + 768);
    __unsafe_unretained id<MTLResource> resources[64];
    size_t runCount = 0, resourceCount = 0;
    for (size_t i = 0; grouped && i < taskCount; ++i) {
        const MoeTask &t = tasks[i];
        if (t.gateKind != layout.gateKind || t.upKind != layout.upKind ||
            t.downKind != layout.downKind || t.gateOffset != layout.gateOffset ||
            t.upOffset != layout.upOffset || t.downOffset != layout.downOffset) {
            grouped = false;
            break;
        }
        bool repeated = i && t.handle == tasks[i - 1].handle;
        if (repeated && runs[runCount - 1].count < 4) {
            ++runs[runCount - 1].count;
            continue;
        }
        id<MTLBuffer> w = (__bridge id<MTLBuffer>)t.handle;
        if (w.gpuAddress == 0) { grouped = false; break; }
        runs[runCount++] = {w.gpuAddress, uint32_t(i), 1};
        if (!repeated) resources[resourceCount++] = w;
    }

    // For 1-token direct decode (non-grouped), upload the single activation vector ONCE
    // so all 8 routed experts hit the same 2 KB L1 cache lines. A chained MoE
    // instead reuses the Q8_K/Q8_0 quantization already produced on GPU.
    const bool dedupSingle = (tokenCount == 1 && !grouped);
    if (cachedFfn) {
        for (size_t i = 0; i < taskCount; ++i) {
            if (tasks[i].token != 0) return false;
        }
        if (shared) metaAlphas[0] = tokensIn[0].sharedAlpha;
    } else if (dedupSingle) {
        const MoeTokenIn &tin = tokensIn[0];
        if (tin.routedDBytes > dStepBytes) return false;
        std::memcpy(actPtr, tin.routedQ, inCols);
        std::memcpy(scPtr, tin.routedD, tin.routedDBytes);
        for (size_t i = 0; i < taskCount; ++i) {
            if (tasks[i].token != 0) return false;
        }
        if (shared) {
            if (tin.sharedDBytes > dStepBytes) return false;
            std::memcpy(actPtr + qStep, tin.sharedQ, inCols);
            std::memcpy(scPtr + dStepBytes, tin.sharedD, tin.sharedDBytes);
            metaAlphas[0] = tin.sharedAlpha;
        }
    } else {
        for (size_t i = 0; i < taskCount; ++i) {
            const uint32_t t = tasks[i].token;
            if (t >= tokenCount) return false;
            const MoeTokenIn &tin = tokensIn[t];
            if (tin.routedDBytes > dStepBytes) return false;
            std::memcpy(actPtr + i * qStep, tin.routedQ, inCols);
            std::memcpy(scPtr + i * dStepBytes, tin.routedD, tin.routedDBytes);
        }
        if (shared) {
            for (size_t t = 0; t < tokenCount; ++t) {
                const MoeTokenIn &tin = tokensIn[t];
                if (tin.sharedDBytes > dStepBytes) return false;
                size_t slot = taskCount + t;
                std::memcpy(actPtr + slot * qStep, tin.sharedQ, inCols);
                std::memcpy(scPtr + slot * dStepBytes, tin.sharedD, tin.sharedDBytes);
                metaAlphas[t] = tin.sharedAlpha;
            }
        }
    }

    const size_t hiddenBytes = size_t(hiddenRows) * sizeof(float);
    const size_t pairBytes = 2 * hiddenBytes;
    const size_t downBytes = size_t(outRows) * sizeof(float);

    auto encodeRouted = [&](bool down) {
        uint32_t kind = down ? layout.downKind : layout.gateKind;
        uint32_t cols = down ? hiddenRows : inCols;
        uint32_t stride = down ? layout.downStride : layout.gateStride;
        RoutedParams params = {kind, down ? outRows : hiddenRows, cols, stride,
            down ? layout.downOffset : layout.gateOffset, layout.upOffset, stride / (cols / 256),
            down ? outRows : 2 * hiddenRows};
        [encoder setComputePipelineState:psoRouted];
        [encoder setBuffer:moeMeta offset:768 atIndex:0];
        [encoder setBuffer:(down ? moeMidQ : activation) offset:0 atIndex:1];
        [encoder setBuffer:(down ? moeMidD : scales) offset:0 atIndex:2];
        [encoder setBuffer:(down ? moeDown : moeGate) offset:0 atIndex:3];
        [encoder setBuffer:grids offset:0 atIndex:4];
        [encoder setBytes:&params length:sizeof(params) atIndex:5];
        size_t rows = down ? outRows : 2 * hiddenRows;
        [encoder dispatchThreads:MTLSizeMake(rows * 32, runCount, 1)
           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    };
    if (grouped) {
        [encoder useResources:resources count:resourceCount usage:MTLResourceUsageRead];
        encodeRouted(false);
    }
    for (size_t i = 0; !grouped && i < taskCount; ) {
        const MoeTask &first = tasks[i];
        size_t run = 1;
        while (!dedupSingle && run < 4 && i + run < taskCount) {
            const MoeTask &o = tasks[i + run];
            if (o.handle != first.handle || o.gateOffset != first.gateOffset ||
                o.upOffset != first.upOffset || o.gateKind != first.gateKind ||
                o.upKind != first.upKind) break;
            ++run;
        }
        id<MTLBuffer> w = (__bridge id<MTLBuffer>)first.handle;
        size_t aOff = cachedFfn ? 0 : (dedupSingle ? 0 : i * qStep);
        size_t sOff = cachedFfn ? 0 : (dedupSingle ? 0 : i * dStepBytes);
        id<MTLBuffer> aBuf = cachedFfn ? routedAct : activation;
        id<MTLBuffer> sBuf = cachedFfn ? routedScale : scales;
        // A packed expert has two consecutive matrices in the same format.
        // One projection covers both planes. Padded or mixed layouts retain
        // the two dispatches and write the very same interleaved slots.
        const bool paired = first.gateKind == first.upKind &&
            first.gateStride == first.upStride &&
            size_t(first.gateOffset) + size_t(first.gateStride) * hiddenRows == first.upOffset;
        Params pg = { first.gateKind, paired ? 2 * hiddenRows : hiddenRows, inCols,
                      first.gateStride, first.gateOffset, uint32_t(run),
                      uint32_t(qStep), uint32_t(dStepBytes / 4), 2 * hiddenRows };
        encodeProjection(encoder, w, aBuf, aOff, sBuf, sOff, moeGate, i * pairBytes, pg);
        if (!paired) {
            Params pu = { first.upKind, hiddenRows, inCols, first.upStride, first.upOffset,
                          uint32_t(run), uint32_t(qStep), uint32_t(dStepBytes / 4), 2 * hiddenRows };
            encodeProjection(encoder, w, aBuf, aOff, sBuf, sOff,
                             moeGate, i * pairBytes + hiddenBytes, pu);
        }
        i += run;
    }
    if (shared) {
        id<MTLBuffer> wg = (__bridge id<MTLBuffer>)shared->gateHandle;
        id<MTLBuffer> wu = (__bridge id<MTLBuffer>)shared->upHandle;
        id<MTLBuffer> aBuf = cachedFfn ? ((shared->gateKind == 8) ? ffnQ32 : ffnQ256) : activation;
        id<MTLBuffer> sBuf = cachedFfn ? ((shared->gateKind == 8) ? ffnD32 : ffnD256) : scales;
        for (size_t t = 0; t < tokenCount; ) {
            size_t run = std::min<size_t>(4, tokenCount - t);
            size_t slot = taskCount + t;
            size_t aOff = cachedFfn ? 0 : (dedupSingle ? qStep : slot * qStep);
            size_t sOff = cachedFfn ? 0 : (dedupSingle ? dStepBytes : slot * dStepBytes);
            Params pg = { shared->gateKind, hiddenRows, inCols, shared->gateStride, shared->gateOffset,
                          uint32_t(run), uint32_t(qStep), uint32_t(dStepBytes / 4), 2 * hiddenRows };
            encodeProjection(encoder, wg, aBuf, aOff, sBuf, sOff, moeGate, slot * pairBytes, pg);
            Params pu = { shared->upKind, hiddenRows, inCols, shared->upStride, shared->upOffset,
                          uint32_t(run), uint32_t(qStep), uint32_t(dStepBytes / 4), 2 * hiddenRows };
            encodeProjection(encoder, wu, aBuf, aOff, sBuf, sOff, moeGate, slot * pairBytes + hiddenBytes, pu);
            t += run;
        }
    }

    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];

    auto encodeSwiGlu = [&](size_t startSlot, size_t count, bool block32) {
        SwiGluParams sp = { uint32_t(count), hiddenRows, 2 * hiddenRows, 2 * hiddenRows,
                            hiddenRows, 64, block32 ? 1u : 0u };
        [encoder setComputePipelineState:psoSwiGlu];
        [encoder setBuffer:moeGate offset:startSlot * pairBytes atIndex:0];
        [encoder setBuffer:moeGate offset:startSlot * pairBytes + hiddenBytes atIndex:1];
        [encoder setBuffer:moeMidQ offset:startSlot * hiddenRows atIndex:2];
        [encoder setBuffer:moeMidD offset:startSlot * 256 atIndex:3];
        [encoder setBytes:&sp length:sizeof(sp) atIndex:4];
        size_t blocksPerVec = block32 ? (hiddenRows / 32) : (hiddenRows / 256);
        size_t threads = count * blocksPerVec * 32;
        [encoder dispatchThreads:MTLSizeMake(threads, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(std::min<size_t>(128, threads), 1, 1)];
    };
    bool routedBlock32 = (tasks[0].downKind == 8);
    bool sharedBlock32 = shared ? (shared->downKind == 8) : routedBlock32;
    if (!shared || routedBlock32 == sharedBlock32) {
        encodeSwiGlu(0, totalVecs, routedBlock32);
    } else {
        encodeSwiGlu(0, taskCount, routedBlock32);
        encodeSwiGlu(taskCount, tokenCount, sharedBlock32);
    }

    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];

    if (grouped) encodeRouted(true);
    for (size_t i = 0; !grouped && i < taskCount; ) {
        const MoeTask &first = tasks[i];
        size_t run = 1;
        while (!dedupSingle && run < 4 && i + run < taskCount) {
            const MoeTask &o = tasks[i + run];
            if (o.handle != first.handle || o.downOffset != first.downOffset ||
                o.downKind != first.downKind) break;
            ++run;
        }
        id<MTLBuffer> w = (__bridge id<MTLBuffer>)first.handle;
        Params pd = { first.downKind, outRows, hiddenRows, first.downStride, first.downOffset,
                      uint32_t(run), hiddenRows, 64, outRows };
        encodeProjection(encoder, w, moeMidQ, i * hiddenRows, moeMidD, i * 256, moeDown, i * downBytes, pd);
        i += run;
    }
    if (shared) {
        id<MTLBuffer> wd = (__bridge id<MTLBuffer>)shared->downHandle;
        for (size_t t = 0; t < tokenCount; ) {
            size_t run = std::min<size_t>(4, tokenCount - t);
            size_t slot = taskCount + t;
            Params pd = { shared->downKind, outRows, hiddenRows, shared->downStride, shared->downOffset,
                          uint32_t(run), hiddenRows, 64, outRows };
            encodeProjection(encoder, wd, moeMidQ, slot * hiddenRows, moeMidD, slot * 256, moeDown, slot * downBytes, pd);
            t += run;
        }
    }

    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // Keep expert runs contiguous for GEMV. Only reorder their output
    // indices, once per submission, so each row reads its own token's
    // contributions in router order. Tokens were bounds-checked above.
    ReduceParams rp = { uint32_t(tokenCount), outRows, outRows,
                        shared ? 1u : 0u, uint32_t(taskCount), {} };
    for (size_t i = 0; i < taskCount; ++i) ++rp.start[tasks[i].token + 1];
    for (size_t t = 0; t < tokenCount; ++t) rp.start[t + 1] += rp.start[t];
    uint32_t used[8] = {};
    for (uint32_t i = 0; i < taskCount; ++i) {
        const auto &task = tasks[i];
        const uint32_t base = rp.start[task.token];
        uint32_t pos = base + used[task.token]++;
        while (pos > base && tasks[metaIndices[pos - 1]].rank > task.rank) {
            metaIndices[pos] = metaIndices[pos - 1];
            metaWeights[pos] = metaWeights[pos - 1];
            --pos;
        }
        metaIndices[pos] = i;
        metaWeights[pos] = task.weight;
    }
    [encoder setComputePipelineState:psoReduce];
    [encoder setBuffer:moeDown offset:0 atIndex:0];
    [encoder setBuffer:moeMeta offset:0 atIndex:1];
    [encoder setBuffer:moeMeta offset:256 atIndex:2];
    [encoder setBuffer:moeMeta offset:512 atIndex:3];
    [encoder setBuffer:reduceOut offset:0 atIndex:4];
    [encoder setBytes:&rp length:sizeof(rp) atIndex:5];
    size_t redThreads = tokenCount * outRows;
    [encoder dispatchThreads:MTLSizeMake(redThreads, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return true;
}

void encodeMixerStages(
    id<MTLComputeCommandEncoder> encoder,
    const MixerSpec &m, id<MTLBuffer> injBuf, size_t injOff,
    bool need256, bool need32, size_t tokenCount, bool cacheFfn)
{
    constexpr size_t q32 = 8 * 2048, d32 = 8 * 8 * sizeof(float);
    const uint32_t qStep = 8192;
    const uint32_t dStepFloats = 256;
    const uint32_t zStride = uint32_t(align256(size_t(m.downRows) * sizeof(float)) / sizeof(float));
    id<MTLBuffer> gammaBuf = (__bridge id<MTLBuffer>)m.gammaHandle;
    id<MTLBuffer> downBuf = (__bridge id<MTLBuffer>)m.downHandle;
    id<MTLBuffer> upBuf = (__bridge id<MTLBuffer>)m.upHandle;
    MixerNormParams np = { uint32_t(tokenCount), qStep, dStepFloats };
    [encoder setComputePipelineState:psoMixNorm];
    [encoder setBuffer:mixIn offset:0 atIndex:0];
    [encoder setBuffer:gammaBuf offset:0 atIndex:1];
    [encoder setBuffer:mixNorm offset:0 atIndex:2];
    [encoder setBuffer:activation offset:0 atIndex:3];
    [encoder setBuffer:scales offset:0 atIndex:4];
    [encoder setBytes:&np length:sizeof(np) atIndex:5];
    [encoder dispatchThreads:MTLSizeMake(tokenCount * 4 * 32, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];

    for (size_t t = 0; t < tokenCount; t += 4) {
        Params pd = { m.downKind, m.downRows, 8192, m.downStride, 0,
                      uint32_t(std::min<size_t>(4, tokenCount - t)),
                      qStep, dStepFloats, zStride };
        encodeProjection(encoder, downBuf,
            activation, t * qStep,
            scales, t * dStepFloats * sizeof(float),
            moeGate, t * zStride * sizeof(float), pd);
    }
    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];

    MixerSiluParams sp = { uint32_t(tokenCount), zStride, 256, 64,
                           (m.upKind == 8) ? 1u : 0u, (m.downRows == 260) ? 1u : 0u };
    [encoder setComputePipelineState:psoMixSilu];
    [encoder setBuffer:moeGate offset:0 atIndex:0];
    [encoder setBuffer:moeMidQ offset:0 atIndex:1];
    [encoder setBuffer:moeMidD offset:0 atIndex:2];
    [encoder setBuffer:injBuf offset:injOff atIndex:3];
    [encoder setBytes:&sp length:sizeof(sp) atIndex:4];
    [encoder dispatchThreads:MTLSizeMake(tokenCount * 32, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];

    for (size_t t = 0; t < tokenCount; t += 4) {
        Params pu = { m.upKind, 8192, 256, m.upStride, 0,
                      uint32_t(std::min<size_t>(4, tokenCount - t)),
                      256, 64, 8192 };
        encodeProjection(encoder, upBuf,
            moeMidQ, t * 256,
            moeMidD, t * 256,
            moeDown, t * 8192 * sizeof(float), pu);
    }
    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];

    MixerCombineParams cp = { uint32_t(tokenCount), 8192,
                              (need256 || cacheFfn) ? 1u : 0u,
                              (need32 || cacheFfn) ? 1u : 0u };
    [encoder setComputePipelineState:psoMixCombineQuant];
    [encoder setBuffer:mixNorm offset:0 atIndex:0];
    [encoder setBuffer:moeDown offset:0 atIndex:1];
    [encoder setBuffer:output offset:0 atIndex:2];
    if (cacheFfn) {
        [encoder setBuffer:ffnQ256 offset:0 atIndex:3];
        [encoder setBuffer:ffnD256 offset:0 atIndex:4];
        [encoder setBuffer:ffnQ32 offset:0 atIndex:5];
        [encoder setBuffer:ffnD32 offset:0 atIndex:6];
    } else {
        [encoder setBuffer:activation offset:0 atIndex:3];
        [encoder setBuffer:scales offset:0 atIndex:4];
        [encoder setBuffer:activation offset:q32 atIndex:5];
        [encoder setBuffer:scales offset:d32 atIndex:6];
    }
    [encoder setBytes:&cp length:sizeof(cp) atIndex:7];
    [encoder dispatchThreads:MTLSizeMake(tokenCount * 8 * 32, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

void encodeMixedProjHelper(
    id<MTLComputeCommandEncoder> encoder,
    void *handle, uint32_t kind, uint32_t rows, uint32_t stride,
    id<MTLBuffer> dstBuf, size_t dstOff, size_t tokenCount)
{
    constexpr size_t q32 = 8 * 2048, d32 = 8 * 8 * sizeof(float);
    id<MTLBuffer> w = (__bridge id<MTLBuffer>)handle;
    const bool raw = (kind == 0 || kind == 30);
    const bool small = (kind == 8);
    const uint32_t dStep = raw ? 0 : (small ? 64 : 8);
    for (size_t t = 0; t < tokenCount; t += 4) {
        Params pp = { kind, rows, 2048, stride, 0,
                      uint32_t(std::min<size_t>(4, tokenCount - t)),
                      2048, dStep, rows };
        encodeProjection(encoder, w, raw ? output : activation,
            (small ? q32 : 0) + t * 2048 * (raw ? sizeof(float) : 1),
            scales, (small ? d32 : 0) + t * dStep * sizeof(float),
            dstBuf, dstOff + t * rows * sizeof(float), pp);
    }
}

void encodeDeltaLayerStages(
    id<MTLComputeCommandEncoder> encoder,
    const DeltaSpec *spec,
    id<MTLBuffer> stateBuf, id<MTLBuffer> stagedBuf,
    const Projection *projections, size_t count, const size_t *offsets,
    size_t tokenCount, size_t injectByteOffset,
    bool ffnNeed256, bool ffnNeed32, id<MTLBuffer> tape, uint32_t replayCount)
{
    // Stage A: attn_mix -> deltaInject + quantized mixed.
    bool attnNeed32 = (spec->qkvzKind == 8) || (spec->baKind == 8);
    bool attnNeed256 = (spec->qkvzKind == 12 || spec->qkvzKind == 13) ||
                       (spec->baKind == 12 || spec->baKind == 13);
    encodeMixerStages(encoder, spec->attnMix, deltaInject, 0, attnNeed256, attnNeed32, tokenCount, false);

    // Stage B: concurrent [qkvz (12288), ba (64)] projections.
    encodeMixedProjHelper(encoder, spec->qkvzHandle, spec->qkvzKind, 12288, spec->qkvzStride, deltaQkvz, 0, tokenCount);
    encodeMixedProjHelper(encoder, spec->baHandle, spec->baKind, 64, spec->baStride, deltaBa, 0, tokenCount);
    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // Stage C: three dispatches for the batch, independent of draft length.
    id<MTLBuffer> paramsBuf = (__bridge id<MTLBuffer>)spec->paramsHandle;
    DeltaStepParams dp = {uint32_t(tokenCount), replayCount};
    auto dispatch = [&](size_t threads) {
        [encoder dispatchThreads:MTLSizeMake(threads, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
    };

    [encoder setComputePipelineState:psoDeltaConv];
    [encoder setBuffer:deltaQkvz offset:0 atIndex:0];
    [encoder setBuffer:stateBuf offset:0 atIndex:1];
    [encoder setBuffer:paramsBuf offset:0 atIndex:2];
    [encoder setBuffer:(tape ?: dummyTape) offset:0 atIndex:3];
    [encoder setBytes:&dp length:sizeof(dp) atIndex:4];
    [encoder setBuffer:stagedBuf offset:0 atIndex:5];
    [encoder setBuffer:deltaConv offset:0 atIndex:6];
    [encoder setBuffer:deltaBa offset:0 atIndex:7];
    [encoder setBuffer:deltaFactors offset:0 atIndex:8];
    dispatch(tokenCount * 64 * 32);

    [encoder setComputePipelineState:psoDeltaRecur];
    [encoder setBuffer:deltaConv offset:0 atIndex:0];
    [encoder setBuffer:deltaFactors offset:0 atIndex:1];
    [encoder setBuffer:stateBuf offset:0 atIndex:2];
    [encoder setBuffer:stagedBuf offset:0 atIndex:3];
    [encoder setBuffer:deltaMid offset:0 atIndex:4];
    [encoder setBytes:&dp length:sizeof(dp) atIndex:5];
    [encoder setBuffer:(tape ?: dummyTape) offset:0 atIndex:6];
    dispatch(4096 * 32);

    [encoder setComputePipelineState:psoDeltaGate];
    [encoder setBuffer:deltaMid offset:0 atIndex:0];
    [encoder setBuffer:deltaQkvz offset:0 atIndex:1];
    [encoder setBuffer:paramsBuf offset:0 atIndex:2];
    [encoder setBuffer:output offset:0 atIndex:3];
    dispatch(tokenCount * 32 * 32);

    // Stage D: quantize y[4096] -> ssm_out (4096 -> 2048) -> residual inject into mixIn.
    uint32_t block256 = 256;
    [encoder setComputePipelineState:psoQuant];
    [encoder setBuffer:output offset:0 atIndex:0];
    [encoder setBuffer:activation offset:0 atIndex:1];
    [encoder setBuffer:scales offset:0 atIndex:2];
    [encoder setBytes:&block256 length:sizeof(block256) atIndex:3];
    [encoder dispatchThreads:MTLSizeMake(tokenCount * 16 * 32, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];

    id<MTLBuffer> ssmOutBuf = (__bridge id<MTLBuffer>)spec->ssmOutHandle;
    for (size_t t = 0; t < tokenCount; t += 4) {
        Params p = { spec->ssmOutKind, 2048, 4096, spec->ssmOutStride, 0,
                     uint32_t(std::min<size_t>(4, tokenCount - t)), 4096, 16, 2048 };
        encodeProjection(encoder, ssmOutBuf, activation, t * 4096,
                         scales, t * 16 * sizeof(float),
                         moeDown, t * 2048 * sizeof(float), p);
    }
    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [encoder setComputePipelineState:psoResidual];
    [encoder setBuffer:mixIn offset:0 atIndex:0];
    [encoder setBuffer:moeDown offset:0 atIndex:1];
    [encoder setBuffer:deltaInject offset:0 atIndex:2];
    [encoder dispatchThreads:MTLSizeMake(tokenCount * 8192, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // Stage E: ffn_mix -> concurrent routers.
    encodeMixerStages(encoder, spec->ffnMix, output, injectByteOffset, ffnNeed256, ffnNeed32, tokenCount,
                      !ffnNeed256 && !ffnNeed32);
    for (size_t i = 0; i < count; ++i) {
        const Projection &proj = projections[i];
        encodeMixedProjHelper(encoder, proj.handle, proj.kind, proj.rows, proj.stride, output, offsets[i], tokenCount);
    }
}
} // namespace

extern "C" bool pm_gpu_moe(
    uint32_t inCols, uint32_t hiddenRows, uint32_t outRows,
    const MoeTokenIn *tokensIn, size_t tokenCount,
    const MoeTask *tasks, size_t taskCount,
    const MoeShared *shared, bool allowGrouped,
    float *out, uint64_t *ns)
{
    @autoreleasepool {
        lastError[0] = 0;
        std::lock_guard<std::mutex> guard(lock);
        id<MTLCommandBuffer> command = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder =
            [command computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!encoder) return false;
        if (!encodeMoeStages(encoder, inCols, hiddenRows, outRows,
                             tokensIn, tokenCount, tasks, taskCount, shared, allowGrouped, false, output)) {
            [encoder endEncoding];
            return false;
        }
        [encoder endEncoding];
        if (!finish(command, "moe", ns)) return false;
        std::memcpy(out, output.contents, tokenCount * size_t(outRows) * sizeof(float));
        return true;
    }
}

extern "C" bool pm_gpu_mixer(
    void *gammaHandle,
    void *downHandle, uint32_t downKind, uint32_t downRows, uint32_t downStride,
    void *upHandle, uint32_t upKind, uint32_t upStride,
    const Blend *blend, const Projection *projections, size_t count,
    float *xIn, size_t tokenCount,
    float *mixedOut, float *injectOut,
    bool cacheFfn, uint32_t carry,
    uint64_t *ns)
{
    @autoreleasepool {
        lastError[0] = 0;
        std::lock_guard<std::mutex> guard(lock);
        if (!tokenCount || tokenCount > 8) return false;
        if (downKind != 8 || (downRows != 256 && downRows != 260)) return false;
        if (upKind != 8 && upKind != 12 && upKind != 13) return false;
        const bool hasInject = (downRows == 260);
        const uint32_t zStride = uint32_t(align256(size_t(downRows) * sizeof(float)) / sizeof(float)); // 256 or 320
        const uint32_t qStep = 8192;
        const uint32_t dStepFloats = 256; // 4 streams * 64 blocks = 256 floats = 1024 bytes

        if (count > 5) return false;
        const size_t injectByteOffset = tokenCount * 2048 * sizeof(float);
        size_t cursor = injectByteOffset + 256;
        size_t offsets[5] = {};
        bool need32 = false, need256 = false;
        for (size_t i = 0; i < count; ++i) {
            const Projection &p = projections[i];
            id<MTLBuffer> weight = (__bridge id<MTLBuffer>)p.handle;
            if (!p.rows || !p.result || size_t(p.rows) * p.stride > weight.length) return false;
            offsets[i] = cursor;
            cursor += align256(tokenCount * size_t(p.rows) * sizeof(float));
            if (cursor > output.length) return false;
            need32 |= p.kind == 8;
            need256 |= p.kind == 12 || p.kind == 13;
        }
        if (cacheFfn && (need32 || need256 || downRows != 260)) return false;
        if ((carry & 1u) != 0) {
            if (!residualResident || residualTokens != tokenCount) return false;
        } else {
            if (!xIn) return false;
            std::memcpy(mixIn.contents, xIn, tokenCount * 8192 * sizeof(float));
        }

        id<MTLCommandBuffer> command = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder =
            [command computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!encoder) return false;

        id<MTLBuffer> gammaBuf = (__bridge id<MTLBuffer>)gammaHandle;
        id<MTLBuffer> downBuf = (__bridge id<MTLBuffer>)downHandle;
        id<MTLBuffer> upBuf = (__bridge id<MTLBuffer>)upHandle;

        // Reuse output as a temporary input slab before stage 1. The two
        // activation formats after stage 5 use non-overlapping scratch ranges.
        auto quantize = [&](uint32_t cols, uint32_t block, size_t qOff, size_t dOff) {
            [encoder setComputePipelineState:psoQuant];
            [encoder setBuffer:output offset:0 atIndex:0];
            [encoder setBuffer:activation offset:qOff atIndex:1];
            [encoder setBuffer:scales offset:dOff atIndex:2];
            [encoder setBytes:&block length:sizeof(block) atIndex:3];
            size_t threads = tokenCount * (cols / block) * 32;
            [encoder dispatchThreads:MTLSizeMake(threads, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        };
        if (blend) {
            std::memcpy(output.contents, blend->inputs, tokenCount * 4096 * sizeof(float));
            quantize(4096, 256, 0, 0);
            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            id<MTLBuffer> w = (__bridge id<MTLBuffer>)blend->handle;
            for (size_t t = 0; t < tokenCount; t += 4) {
                Params p = {blend->kind, 2048, 4096, blend->stride, 0,
                            uint32_t(std::min<size_t>(4, tokenCount - t)), 4096, 16, 2048};
                encodeProjection(encoder, w, activation, t * 4096, scales, t * 16 * sizeof(float),
                                 moeDown, t * 2048 * sizeof(float), p);
            }
            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [encoder setComputePipelineState:psoResidual];
            [encoder setBuffer:mixIn offset:0 atIndex:0];
            [encoder setBuffer:moeDown offset:0 atIndex:1];
            [encoder setBytes:blend->inject length:tokenCount * 4 * sizeof(float) atIndex:2];
            [encoder dispatchThreads:MTLSizeMake(tokenCount * 8192, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        // Stage 1: 4x RMSNorm + Q8_0 quantization.
        MixerNormParams np = { uint32_t(tokenCount), qStep, dStepFloats };
        [encoder setComputePipelineState:psoMixNorm];
        [encoder setBuffer:mixIn offset:0 atIndex:0];
        [encoder setBuffer:gammaBuf offset:0 atIndex:1];
        [encoder setBuffer:mixNorm offset:0 atIndex:2];
        [encoder setBuffer:activation offset:0 atIndex:3];
        [encoder setBuffer:scales offset:0 atIndex:4];
        [encoder setBytes:&np length:sizeof(np) atIndex:5];
        [encoder dispatchThreads:MTLSizeMake(tokenCount * 4 * 32, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Stage 2: down projection (8192 -> 256 or 260, Q8_0).
        for (size_t t = 0; t < tokenCount; ) {
            size_t run = std::min<size_t>(4, tokenCount - t);
            Params pd = { downKind, downRows, 8192, downStride, 0, uint32_t(run),
                          qStep, dStepFloats, zStride };
            encodeProjection(encoder, downBuf,
                activation, t * qStep,
                scales, t * dStepFloats * sizeof(float),
                moeGate, t * zStride * sizeof(float), pd);
            t += run;
        }
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Stage 3: silu(z * 0.25) + quantize into moeMidQ/moeMidD (+ inject -> output tail).
        MixerSiluParams sp = { uint32_t(tokenCount), zStride, 256, 64,
                               (upKind == 8) ? 1u : 0u, hasInject ? 1u : 0u };
        [encoder setComputePipelineState:psoMixSilu];
        [encoder setBuffer:moeGate offset:0 atIndex:0];
        [encoder setBuffer:moeMidQ offset:0 atIndex:1];
        [encoder setBuffer:moeMidD offset:0 atIndex:2];
        [encoder setBuffer:output offset:injectByteOffset atIndex:3];
        [encoder setBytes:&sp length:sizeof(sp) atIndex:4];
        [encoder dispatchThreads:MTLSizeMake(tokenCount * 32, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Stage 4: up projection (256 -> 8192).
        for (size_t t = 0; t < tokenCount; ) {
            size_t run = std::min<size_t>(4, tokenCount - t);
            Params pu = { upKind, 8192, 256, upStride, 0, uint32_t(run),
                          256, 64, 8192 };
            encodeProjection(encoder, upBuf,
                moeMidQ, t * 256,
                moeMidD, t * 256,
                moeDown, t * 8192 * sizeof(float), pu);
            t += run;
        }
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Stage 5 (+ fused projection quantization): weighted sigmoid combine (8192 -> 2048)
        // and direct in-register Q8_K / Q8_0 quantization without an intermediate barrier.
        constexpr size_t q32 = 8 * 2048, d32 = 8 * 8 * sizeof(float);
        MixerCombineParams cp = { uint32_t(tokenCount), 8192,
                                  (need256 || cacheFfn) ? 1u : 0u,
                                  (need32 || cacheFfn) ? 1u : 0u };
        [encoder setComputePipelineState:psoMixCombineQuant];
        [encoder setBuffer:mixNorm offset:0 atIndex:0];
        [encoder setBuffer:moeDown offset:0 atIndex:1];
        [encoder setBuffer:output offset:0 atIndex:2];
        if (cacheFfn) {
            [encoder setBuffer:ffnQ256 offset:0 atIndex:3];
            [encoder setBuffer:ffnD256 offset:0 atIndex:4];
            [encoder setBuffer:ffnQ32 offset:0 atIndex:5];
            [encoder setBuffer:ffnD32 offset:0 atIndex:6];
        } else {
            [encoder setBuffer:activation offset:0 atIndex:3];
            [encoder setBuffer:scales offset:0 atIndex:4];
            [encoder setBuffer:activation offset:q32 atIndex:5];
            [encoder setBuffer:scales offset:d32 atIndex:6];
        }
        [encoder setBytes:&cp length:sizeof(cp) atIndex:7];
        [encoder dispatchThreads:MTLSizeMake(tokenCount * 8 * 32, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        // Feed the mixed representation directly to the attention matrices,
        // routers, or vocabulary head without a CPU readback and re-upload.
        if (count) [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        for (size_t i = 0; i < count; ++i) {
            const Projection &proj = projections[i];
            id<MTLBuffer> w = (__bridge id<MTLBuffer>)proj.handle;
            const bool raw = proj.kind == 0 || proj.kind == 30;
            const bool small = proj.kind == 8;
            const uint32_t dStep = raw ? 0 : (small ? 64 : 8);
            for (size_t t = 0; t < tokenCount; t += 4) {
                Params pp = {proj.kind, proj.rows, 2048, proj.stride, 0,
                             uint32_t(std::min<size_t>(4, tokenCount - t)), 2048, dStep, proj.rows};
                encodeProjection(encoder, w, raw ? output : activation,
                    (small ? q32 : 0) + t * 2048 * (raw ? sizeof(float) : 1),
                    scales, (small ? d32 : 0) + t * dStep * sizeof(float),
                    output, offsets[i] + t * proj.rows * sizeof(float), pp);
            }
        }

        [encoder endEncoding];
        if (!finish(command, "mixer", ns)) return false;
        residualResident = true;
        residualTokens = tokenCount;
        ffnResident = cacheFfn;
        ffnTokens = cacheFfn ? tokenCount : 0;
        if (blend) std::memcpy(xIn, mixIn.contents, tokenCount * 8192 * sizeof(float));
        std::memcpy(mixedOut, output.contents, injectByteOffset);
        if (hasInject && injectOut) {
            std::memcpy(injectOut, (char *)output.contents + injectByteOffset, tokenCount * 4 * sizeof(float));
        }
        for (size_t i = 0; i < count; ++i) {
            std::memcpy(projections[i].result, (char *)output.contents + offsets[i],
                        tokenCount * projections[i].rows * sizeof(float));
        }
        return true;
    }
}

extern "C" bool pm_gpu_delta_layer(
    const DeltaSpec *spec,
    void *stateHandle, void *stagedHandle,
    const Projection *projections, size_t count,
    float *xIn, size_t tokenCount,
    float *mixedOut, float *injectOut,
    void *tapeHandle, uint32_t replayCount, uint32_t carry,
    uint64_t *ns)
{
    @autoreleasepool {
        lastError[0] = 0;
        std::lock_guard<std::mutex> guard(lock);
        if (!spec || !tokenCount || tokenCount > 8 || count > 3) return false;
        const size_t injectByteOffset = tokenCount * 2048 * sizeof(float);
        size_t cursor = injectByteOffset + 256;
        size_t offsets[3] = {};
        bool ffnNeed32 = false, ffnNeed256 = false;
        for (size_t i = 0; i < count; ++i) {
            const Projection &p = projections[i];
            id<MTLBuffer> weight = (__bridge id<MTLBuffer>)p.handle;
            if (!p.rows || !p.result || size_t(p.rows) * p.stride > weight.length) return false;
            offsets[i] = cursor;
            cursor += align256(tokenCount * size_t(p.rows) * sizeof(float));
            if (cursor > output.length) return false;
            ffnNeed32 |= p.kind == 8;
            ffnNeed256 |= p.kind == 12 || p.kind == 13;
        }
        if ((carry & 1u) != 0) {
            if (!residualResident || residualTokens != tokenCount) return false;
        } else {
            if (!xIn) return false;
            std::memcpy(mixIn.contents, xIn, tokenCount * 8192 * sizeof(float));
        }

        id<MTLCommandBuffer> command = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder =
            [command computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!encoder) return false;

        id<MTLBuffer> stateBuf = (__bridge id<MTLBuffer>)stateHandle;
        id<MTLBuffer> stagedBuf = (__bridge id<MTLBuffer>)stagedHandle;
        id<MTLBuffer> tape = (__bridge id<MTLBuffer>)tapeHandle;
        if (replayCount > tokenCount || (replayCount && (!tape ||
            tape.length < size_t(replayCount) * 14368 * sizeof(float)))) return false;
        encodeDeltaLayerStages(encoder, spec, stateBuf, stagedBuf,
                               projections, count, offsets, tokenCount, injectByteOffset,
                               ffnNeed256, ffnNeed32, tape, replayCount);

        [encoder endEncoding];
        if (!finish(command, "delta_layer", ns)) return false;
        residualResident = true;
        residualTokens = tokenCount;
        ffnResident = !ffnNeed32 && !ffnNeed256;
        ffnTokens = ffnResident ? tokenCount : 0;
        std::memcpy(xIn, mixIn.contents, tokenCount * 8192 * sizeof(float));
        std::memcpy(mixedOut, output.contents, injectByteOffset);
        std::memcpy(injectOut, (char *)output.contents + injectByteOffset, tokenCount * 4 * sizeof(float));
        for (size_t i = 0; i < count; ++i) {
            std::memcpy(projections[i].result, (char *)output.contents + offsets[i],
                        tokenCount * projections[i].rows * sizeof(float));
        }
        return true;
    }
}

extern "C" bool pm_gpu_moe_delta(
    const MoeTokenIn *tokensIn, size_t tokenCount,
    const MoeTask *tasks, size_t taskCount,
    const MoeShared *shared,
    const float *ffnInject,
    const DeltaSpec *nextSpec,
    void *stateHandle, void *stagedHandle,
    const Projection *projections, size_t count,
    float *xIn, float *postHsOut,
    float *mixedOut, float *injectOut,
    void *tapeHandle, uint32_t replayCount, uint32_t carry,
    uint64_t *ns)
{
    @autoreleasepool {
        lastError[0] = 0;
        std::lock_guard<std::mutex> guard(lock);
        if (!nextSpec || !tokenCount || tokenCount > 8 || count > 3) return false;
        const size_t injectByteOffset = tokenCount * 2048 * sizeof(float);
        size_t cursor = injectByteOffset + 256;
        size_t offsets[3] = {};
        bool ffnNeed32 = false, ffnNeed256 = false;
        for (size_t i = 0; i < count; ++i) {
            const Projection &p = projections[i];
            id<MTLBuffer> weight = (__bridge id<MTLBuffer>)p.handle;
            if (!p.rows || !p.result || size_t(p.rows) * p.stride > weight.length) return false;
            offsets[i] = cursor;
            cursor += align256(tokenCount * size_t(p.rows) * sizeof(float));
            if (cursor > output.length) return false;
            ffnNeed32 |= p.kind == 8;
            ffnNeed256 |= p.kind == 12 || p.kind == 13;
        }
        const bool useFfn = (carry & 2u) != 0;
        if (useFfn && (tokenCount != 1 || !ffnResident || ffnTokens != 1)) return false;
        if ((carry & 1u) != 0) {
            if (!residualResident || residualTokens != tokenCount) return false;
        } else {
            if (!xIn) return false;
            std::memcpy(mixIn.contents, xIn, tokenCount * 8192 * sizeof(float));
        }

        id<MTLCommandBuffer> command = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder =
            [command computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!encoder) return false;

        // 1. Current layer MoE -> reduced output in moeGate (<= 64 KB <= 294 KB).
        if (!encodeMoeStages(encoder, 2048, 512, 2048,
                             tokensIn, tokenCount, tasks, taskCount, shared, false, useFfn, moeGate)) {
            [encoder endEncoding];
            return false;
        }
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // 2. Apply MoE residual into mixIn (and optionally save post-MoE hs for observers/taps).
        if (postHsOut) {
            [encoder setComputePipelineState:psoResidualSave];
            [encoder setBuffer:mixIn offset:0 atIndex:0];
            [encoder setBuffer:moeGate offset:0 atIndex:1];
            [encoder setBytes:ffnInject length:tokenCount * 4 * sizeof(float) atIndex:2];
            [encoder setBuffer:moePostHs offset:0 atIndex:3];
        } else {
            [encoder setComputePipelineState:psoResidual];
            [encoder setBuffer:mixIn offset:0 atIndex:0];
            [encoder setBuffer:moeGate offset:0 atIndex:1];
            [encoder setBytes:ffnInject length:tokenCount * 4 * sizeof(float) atIndex:2];
        }
        [encoder dispatchThreads:MTLSizeMake(tokenCount * 8192, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // 3. Next layer full DeltaNet attention + ffn_mix + routers in the SAME command buffer.
        id<MTLBuffer> stateBuf = (__bridge id<MTLBuffer>)stateHandle;
        id<MTLBuffer> stagedBuf = (__bridge id<MTLBuffer>)stagedHandle;
        id<MTLBuffer> tape = (__bridge id<MTLBuffer>)tapeHandle;
        if (replayCount > tokenCount || (replayCount && (!tape ||
            tape.length < size_t(replayCount) * 14368 * sizeof(float)))) return false;
        encodeDeltaLayerStages(encoder, nextSpec, stateBuf, stagedBuf,
                               projections, count, offsets, tokenCount, injectByteOffset,
                               ffnNeed256, ffnNeed32, tape, replayCount);

        [encoder endEncoding];
        if (!finish(command, "moe_delta", ns)) return false;
        residualResident = true;
        residualTokens = tokenCount;
        ffnResident = !ffnNeed32 && !ffnNeed256;
        ffnTokens = ffnResident ? tokenCount : 0;
        std::memcpy(xIn, mixIn.contents, tokenCount * 8192 * sizeof(float));
        if (postHsOut) {
            std::memcpy(postHsOut, moePostHs.contents, tokenCount * 8192 * sizeof(float));
        }
        std::memcpy(mixedOut, output.contents, injectByteOffset);
        std::memcpy(injectOut, (char *)output.contents + injectByteOffset, tokenCount * 4 * sizeof(float));
        for (size_t i = 0; i < count; ++i) {
            std::memcpy(projections[i].result, (char *)output.contents + offsets[i],
                        tokenCount * projections[i].rows * sizeof(float));
        }
        return true;
    }
}

extern "C" bool pm_gpu_moe_mixer(
    const MoeTokenIn *tokensIn, size_t tokenCount,
    const MoeTask *tasks, size_t taskCount,
    const MoeShared *shared,
    const float *ffnInject,
    const MixerSpec *nextMix,
    const Projection *projections, size_t count,
    float *xIn, float *postHsOut,
    float *mixedOut, float *injectOut,
    uint32_t carry,
    uint64_t *ns)
{
    @autoreleasepool {
        lastError[0] = 0;
        std::lock_guard<std::mutex> guard(lock);
        if (!nextMix || !tokenCount || tokenCount > 8 || count > 5) return false;
        const size_t injectByteOffset = tokenCount * 2048 * sizeof(float);
        size_t cursor = injectByteOffset + 256;
        size_t offsets[5] = {};
        bool need32 = false, need256 = false;
        for (size_t i = 0; i < count; ++i) {
            const Projection &p = projections[i];
            id<MTLBuffer> weight = (__bridge id<MTLBuffer>)p.handle;
            if (!p.rows || !p.result || size_t(p.rows) * p.stride > weight.length) return false;
            offsets[i] = cursor;
            cursor += align256(tokenCount * size_t(p.rows) * sizeof(float));
            if (cursor > output.length) return false;
            need32 |= p.kind == 8;
            need256 |= p.kind == 12 || p.kind == 13;
        }
        const bool useFfn = (carry & 2u) != 0;
        if (useFfn && (tokenCount != 1 || !ffnResident || ffnTokens != 1)) return false;
        if ((carry & 1u) != 0) {
            if (!residualResident || residualTokens != tokenCount) return false;
        } else {
            if (!xIn) return false;
            std::memcpy(mixIn.contents, xIn, tokenCount * 8192 * sizeof(float));
        }

        id<MTLCommandBuffer> command = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder =
            [command computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!encoder) return false;

        if (!encodeMoeStages(encoder, 2048, 512, 2048,
                             tokensIn, tokenCount, tasks, taskCount, shared, false, useFfn, moeGate)) {
            [encoder endEncoding];
            return false;
        }
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];

        if (postHsOut) {
            [encoder setComputePipelineState:psoResidualSave];
            [encoder setBuffer:mixIn offset:0 atIndex:0];
            [encoder setBuffer:moeGate offset:0 atIndex:1];
            [encoder setBytes:ffnInject length:tokenCount * 4 * sizeof(float) atIndex:2];
            [encoder setBuffer:moePostHs offset:0 atIndex:3];
        } else {
            [encoder setComputePipelineState:psoResidual];
            [encoder setBuffer:mixIn offset:0 atIndex:0];
            [encoder setBuffer:moeGate offset:0 atIndex:1];
            [encoder setBytes:ffnInject length:tokenCount * 4 * sizeof(float) atIndex:2];
        }
        [encoder dispatchThreads:MTLSizeMake(tokenCount * 8192, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];

        encodeMixerStages(encoder, *nextMix, output, injectByteOffset, need256, need32, tokenCount, false);
        for (size_t i = 0; i < count; ++i) {
            const Projection &proj = projections[i];
            encodeMixedProjHelper(encoder, proj.handle, proj.kind, proj.rows, proj.stride, output, offsets[i], tokenCount);
        }

        [encoder endEncoding];
        if (!finish(command, "moe_mixer", ns)) return false;
        residualResident = true;
        residualTokens = tokenCount;
        ffnResident = false;
        ffnTokens = 0;
        std::memcpy(xIn, mixIn.contents, tokenCount * 8192 * sizeof(float));
        if (postHsOut) {
            std::memcpy(postHsOut, moePostHs.contents, tokenCount * 8192 * sizeof(float));
        }
        std::memcpy(mixedOut, output.contents, injectByteOffset);
        if (nextMix->downRows == 260 && injectOut) {
            std::memcpy(injectOut, (char *)output.contents + injectByteOffset, tokenCount * 4 * sizeof(float));
        }
        for (size_t i = 0; i < count; ++i) {
            std::memcpy(projections[i].result, (char *)output.contents + offsets[i],
                        tokenCount * projections[i].rows * sizeof(float));
        }
        return true;
    }
}

// Reuse the synchronous projection arena. Even a four-token tail with 2051
// visible positions per token (33 partitions) fits in the existing 8 MiB.
extern "C" bool pm_gpu_sparse(const uint8_t *const *rows, const uint32_t *counts,
                              const int8_t *q, const float *d, size_t tokens,
                              float *result, uint64_t *ns) {
    @autoreleasepool {
        lastError[0] = 0;
        std::lock_guard<std::mutex> guard(lock);
        if (!psoSparseScores || !psoSparseValues || !psoSparseMerge ||
            !tokens || tokens > 4 || !rows || !counts || !q || !d || !result || !ns) return false;
        struct { uint32_t visible[4], span, parts; } p = {};
        for (size_t t = 0; t < tokens; ++t) {
            if (!counts[t] || counts[t] > 2051) return false;
            p.visible[t] = counts[t];
            p.parts = std::max(p.parts, (counts[t] + 63u) / 64u);
        }
        p.span = p.parts * 64;
        const size_t heads = tokens * 16;
        const size_t scoreOffset = align256(tokens * p.span * 576);
        const size_t partOffset = scoreOffset + align256(heads * p.span * sizeof(float));
        if (partOffset + heads * p.parts * 260 * sizeof(float) > output.length) return false;
        auto *dst = static_cast<uint8_t *>(output.contents);
        for (size_t t = 0; t < tokens; ++t) {
            for (uint32_t j = 0; j < counts[t]; ++j) {
                std::memcpy(dst + (t * p.span + j) * 576, *rows++, 576);
            }
        }
        std::memcpy(activation.contents, q, heads * 256);
        std::memcpy(scales.contents, d, heads * 8 * sizeof(float));
        id<MTLCommandBuffer> command = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e =
            [command computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!e) return false;
        auto launch = [&](size_t threads) {
            [e dispatchThreads:MTLSizeMake(threads, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        };
        [e setComputePipelineState:psoSparseScores];
        [e setBuffer:output offset:0 atIndex:0];
        [e setBuffer:activation offset:0 atIndex:1];
        [e setBuffer:scales offset:0 atIndex:2];
        [e setBuffer:output offset:scoreOffset atIndex:3];
        [e setBytes:&p length:sizeof(p) atIndex:4];
        launch(heads * p.span * 8);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [e setComputePipelineState:psoSparseValues];
        [e setBuffer:output offset:0 atIndex:0];
        [e setBuffer:output offset:scoreOffset atIndex:1];
        [e setBuffer:output offset:partOffset atIndex:2];
        [e setBytes:&p length:sizeof(p) atIndex:3];
        launch(heads * p.parts * 32);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [e setComputePipelineState:psoSparseMerge];
        [e setBuffer:output offset:partOffset atIndex:0];
        [e setBuffer:moePostHs offset:0 atIndex:1];
        [e setBytes:&p length:sizeof(p) atIndex:2];
        launch(heads * 32);
        [e endEncoding];
        if (!finish(command, "sparse Q4 attention", ns)) return false;
        std::memcpy(result, moePostHs.contents, heads * 256 * sizeof(float));
        return true;
    }
}

// A contiguous pool cache avoids walking 2,880-byte strides on every scan.
// Input keys and temporary score bounds share the 8 MiB projection arena.
extern "C" bool pm_gpu_pools(const uint8_t *keys, size_t span, const float *queries,
                            const uint32_t *counts, size_t tokens, float *result, uint64_t *ns) {
    @autoreleasepool {
        lastError[0] = 0;
        std::lock_guard<std::mutex> guard(lock);
        if (!psoPools || !keys || !queries || !counts || !result || !ns ||
            !tokens || tokens > 8 || !span || span > 24576) return false;
        struct { uint32_t count[8], span; } p = {};
        p.span = uint32_t(span);
        for (size_t t=0; t<tokens; ++t) {
            if (!counts[t] || counts[t] > span) return false;
            p.count[t] = counts[t];
        }
        const size_t offset = align256(span * 72);
        const size_t bytes = tokens * span * 2 * sizeof(float);
        if (offset + bytes > output.length || tokens * 2048 > activation.length) return false;
        std::memcpy(output.contents, keys, span * 72);
        std::memcpy(activation.contents, queries, tokens * 2048);
        id<MTLCommandBuffer> command = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [command computeCommandEncoder];
        if (!e) return false;
        [e setComputePipelineState:psoPools];
        [e setBuffer:output offset:0 atIndex:0];
        [e setBuffer:activation offset:0 atIndex:1];
        [e setBuffer:output offset:offset atIndex:2];
        [e setBytes:&p length:sizeof(p) atIndex:3];
        [e dispatchThreads:MTLSizeMake(span * 32, tokens, 1)
           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e endEncoding];
        if (!finish(command, "Q4 pool indexer", ns)) return false;
        std::memcpy(result, static_cast<uint8_t *>(output.contents) + offset, bytes);
        return true;
    }
}

// One DFlash2 draft block: Q8_0 projections, convolution mixes, RMSNorm/RoPE,
// causal sliding-window attention and SwiGLU in a single Metal command.
extern "C" bool pm_gpu_draft_block(const DraftSpec *spec, float *h, size_t tokens, size_t pos,
                                   const float *context, size_t ctxCount, uint64_t *ns) {
    @autoreleasepool {
        lastError[0] = 0;
        std::lock_guard<std::mutex> guard(lock);
        if (!spec || !h || !ns || !tokens || tokens > 8 || ctxCount > 2048 ||
            !spec->gamma_attn || !spec->gamma_ffn || !spec->gamma_q || !spec->gamma_k ||
            !spec->base_attn || !spec->base_ffn || (ctxCount && !context)) return false;
        void *weights[9] = {spec->attn_proj, spec->q, spec->k, spec->v, spec->out,
                            spec->ffn_proj, spec->gate, spec->up, spec->down};
        struct { void *handle; size_t bytes; } required[9] = {
            {weights[0], size_t(512) * 2176},
            {weights[1], size_t(2048) * 2176},
            {weights[2], size_t(256) * 2176},
            {weights[3], size_t(256) * 2176},
            {weights[4], size_t(2048) * 2176},
            {weights[5], size_t(512) * 2176},
            {weights[6], size_t(6144) * 2176},
            {weights[7], size_t(6144) * 2176},
            {weights[8], size_t(2048) * 6528},
        };
        for (const auto &w : required) {
            id<MTLBuffer> buf = (__bridge id<MTLBuffer>)w.handle;
            if (!buf || buf.length < w.bytes) return false;
        }
        std::memcpy(draftGA.contents, spec->gamma_attn, 2048 * sizeof(float));
        std::memcpy(draftGF.contents, spec->gamma_ffn, 2048 * sizeof(float));
        std::memcpy(draftGQ.contents, spec->gamma_q, 128 * sizeof(float));
        std::memcpy(draftGK.contents, spec->gamma_k, 128 * sizeof(float));
        std::memcpy(draftBA.contents, spec->base_attn, 8192 * sizeof(float));
        std::memcpy(draftBF.contents, spec->base_ffn, 8192 * sizeof(float));
        std::memcpy(draftH.contents, h, tokens * 2048 * sizeof(float));
        if (ctxCount) std::memcpy(draftCtx.contents, context, ctxCount * 512 * sizeof(float));

        DraftParams dp = { uint32_t(tokens), uint32_t(pos), uint32_t(ctxCount) };
        id<MTLCommandBuffer> command = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e =
            [command computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!e) return false;
        auto launch = [&](size_t threads) {
            [e dispatchThreads:MTLSizeMake(threads, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(std::min<size_t>(128, threads), 1, 1)];
            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        };
        auto normQuant = [&](id<MTLBuffer> gamma) {
            [e setComputePipelineState:psoDraftNorm];
            [e setBuffer:draftH offset:0 atIndex:0];
            [e setBuffer:gamma offset:0 atIndex:1];
            [e setBuffer:draftX offset:0 atIndex:2];
            [e setBuffer:draftQA offset:0 atIndex:3];
            [e setBuffer:draftDA offset:0 atIndex:4];
            [e setBytes:&dp length:sizeof(dp) atIndex:5];
            launch(tokens * 32);
        };
        auto quantize = [&](id<MTLBuffer> src, uint32_t cols) {
            uint32_t block = 32;
            [e setComputePipelineState:psoQuant];
            [e setBuffer:src offset:0 atIndex:0];
            [e setBuffer:draftQA offset:0 atIndex:1];
            [e setBuffer:draftDA offset:0 atIndex:2];
            [e setBytes:&block length:sizeof(block) atIndex:3];
            launch(tokens * cols);
        };
        auto project = [&](void *handle, uint32_t rows, uint32_t cols, id<MTLBuffer> out) {
            id<MTLBuffer> w = (__bridge id<MTLBuffer>)handle;
            for (size_t t0 = 0; t0 < tokens; t0 += 4) {
                uint32_t c = uint32_t(std::min<size_t>(4, tokens - t0));
                bool single = (c == 1);
                bool small = single && rows <= 512;
                id<MTLComputePipelineState> pso = single
                    ? (small ? psoQ8_1row : psoQ8_1) : psoQ8_n;
                size_t rowsPerSg = single ? (small ? 1 : 4) : 2;
                Params p = {8u, rows, cols, (cols / 32) * 34, 0u, c, cols, cols / 32, rows};
                [e setComputePipelineState:pso];
                [e setBuffer:w offset:0 atIndex:0];
                [e setBuffer:draftQA offset:t0 * cols atIndex:1];
                [e setBuffer:draftDA offset:t0 * (cols / 32) * sizeof(float) atIndex:2];
                [e setBuffer:out offset:t0 * rows * sizeof(float) atIndex:3];
                [e setBytes:&p length:sizeof(p) atIndex:5];
                size_t groups = (size_t(rows) + rowsPerSg - 1) / rowsPerSg;
                size_t threads = groups * 32;
                [e dispatchThreads:MTLSizeMake(threads, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(std::min<size_t>(128, threads), 1, 1)];
            }
        };
        auto convInput = [&](id<MTLBuffer> base) {
            [e setComputePipelineState:psoDraftConvIn];
            [e setBuffer:draftX offset:0 atIndex:0];
            [e setBuffer:draftCoeff offset:0 atIndex:1];
            [e setBuffer:base offset:0 atIndex:2];
            [e setBuffer:draftY offset:0 atIndex:3];
            [e setBytes:&dp length:sizeof(dp) atIndex:4];
            launch(tokens * 2048);
        };
        auto convResidual = [&](id<MTLBuffer> base) {
            [e setComputePipelineState:psoDraftConvOut];
            [e setBuffer:draftH offset:0 atIndex:0];
            [e setBuffer:draftHidden offset:0 atIndex:1];
            [e setBuffer:draftCoeff offset:0 atIndex:2];
            [e setBuffer:base offset:0 atIndex:3];
            [e setBytes:&dp length:sizeof(dp) atIndex:4];
            launch(tokens * 2048);
        };

        // Attention half: norm+Q8 -> conv coefficients -> dynamic mix -> QKV -> attention -> output.
        normQuant(draftGA);
        project(spec->attn_proj, 512, 2048, draftCoeff);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        convInput(draftBA);
        quantize(draftY, 2048);
        project(spec->q, 2048, 2048, draftQ);
        project(spec->k, 256, 2048, draftK);
        project(spec->v, 256, 2048, draftV);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [e setComputePipelineState:psoDraftRope];
        [e setBuffer:draftQ offset:0 atIndex:0];
        [e setBuffer:draftK offset:0 atIndex:1];
        [e setBuffer:draftGQ offset:0 atIndex:2];
        [e setBuffer:draftGK offset:0 atIndex:3];
        [e setBytes:&dp length:sizeof(dp) atIndex:4];
        launch(tokens * 18 * 32);

        [e setComputePipelineState:psoDraftAttn];
        [e setBuffer:draftQ offset:0 atIndex:0];
        [e setBuffer:draftK offset:0 atIndex:1];
        [e setBuffer:draftV offset:0 atIndex:2];
        [e setBuffer:draftCtx offset:0 atIndex:3];
        [e setBuffer:draftX offset:0 atIndex:4];
        [e setBytes:&dp length:sizeof(dp) atIndex:5];
        launch(tokens * 16 * 32);

        quantize(draftX, 2048);
        project(spec->out, 2048, 2048, draftHidden);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        convResidual(draftBA);

        // FFN half: norm+Q8 -> conv coefficients -> dynamic mix -> FFN -> mix back.
        normQuant(draftGF);
        project(spec->ffn_proj, 512, 2048, draftCoeff);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        convInput(draftBF);
        quantize(draftY, 2048);
        project(spec->gate, 6144, 2048, draftGate);
        project(spec->up, 6144, 2048, draftUp);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [e setComputePipelineState:psoDraftSwiGlu];
        [e setBuffer:draftGate offset:0 atIndex:0];
        [e setBuffer:draftUp offset:0 atIndex:1];
        [e setBuffer:draftQA offset:0 atIndex:2];
        [e setBuffer:draftDA offset:0 atIndex:3];
        [e setBytes:&dp length:sizeof(dp) atIndex:4];
        launch(tokens * 192 * 32);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

        project(spec->down, 2048, 6144, draftHidden);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        convResidual(draftBF);

        [e endEncoding];
        if (!finish(command, "DFlash2 draft block", ns)) return false;
        std::memcpy(h, draftH.contents, tokens * 2048 * sizeof(float));
        return true;
    }
}

