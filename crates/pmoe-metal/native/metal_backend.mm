#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mutex>
#include <cstring>
#include "shader_bytes.h"

namespace {
struct Job {
    void *handle;
    uint32_t offset, kind, rows, cols, stride;
    const int8_t *q;
    const float *d;
    float *result;
};
struct Params { uint32_t kind, rows, cols, stride, offset, tokens, qStep, dStep, oStep; };
id<MTLDevice> device;
id<MTLCommandQueue> queue;
id<MTLComputePipelineState> pipeline;
id<MTLBuffer> grids, activation, scales, output;
std::mutex lock;
constexpr size_t align256(size_t n) { return (n + 255) & ~size_t(255); }
}

extern "C" bool pm_gpu_init(const int8_t *bytes, size_t size) {
    @autoreleasepool {
        device = MTLCreateSystemDefaultDevice();
        if (!device || size != (256+512+1024+2048)*8) return false;
        NSError *error = nil;
        dispatch_data_t data = dispatch_data_create(libraryBytes, sizeof(libraryBytes),
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0), DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        id<MTLLibrary> lib = [device newLibraryWithData:data error:&error];
        id<MTLFunction> function = [lib newFunctionWithName:@"pmoe_projection"];
        if (!function) { NSLog(@"PocketMoE metallib %@",error); return false; }
        pipeline = [device newComputePipelineStateWithFunction:function error:&error];
        if (!pipeline || pipeline.threadExecutionWidth != 32) {
            NSLog(@"PocketMoE requires SIMD width 32. %@",error); return false;
        }
        queue = [device newCommandQueue];
        grids = [device newBufferWithBytes:bytes length:size options:MTLResourceStorageModeShared];
        activation = [device newBufferWithLength:256*1024 options:MTLResourceStorageModeShared];
        scales = [device newBufferWithLength:32*1024 options:MTLResourceStorageModeShared];
        output = [device newBufferWithLength:8*1024*1024 options:MTLResourceStorageModeShared];
        return queue && grids && activation && scales && output;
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
        std::lock_guard<std::mutex> guard(lock);
        if (!count || count>128) return false;
        size_t qCursor=0, dCursor=0, oCursor=0, offsets[128]={};
        id<MTLCommandBuffer> command = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (!encoder) return false;
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:grids offset:0 atIndex:4];
        size_t remaining=0;
        for (size_t i=0; i<count; ++i) {
            const Job &j = jobs[i];
            id<MTLBuffer> weights = (__bridge id<MTLBuffer>)j.handle;
            const size_t dBytes = j.cols / (j.kind==8 ? 32 : 256) * sizeof(float);
            const size_t oBytes = size_t(j.rows)*sizeof(float);
            if (qCursor+j.cols>activation.length || dCursor+dBytes>scales.length ||
                oCursor+oBytes>output.length || size_t(j.offset)+size_t(j.rows)*j.stride>weights.length) {
                [encoder endEncoding]; return false;
            }
            std::memcpy((char *)activation.contents+qCursor,j.q,j.cols);
            std::memcpy((char *)scales.contents+dCursor,j.d,dBytes);
            offsets[i]=oCursor;
            // Consecutive projections sharing the same matrix reuse one
            // SIMD group's weight loads. All uploads finish before commit.
            if (remaining) {
                --remaining;
                qCursor+=align256(j.cols); dCursor+=align256(dBytes); oCursor+=align256(oBytes);
                continue;
            }
            while (remaining<3 && i+remaining+1<count) {
                const Job &other=jobs[i+remaining+1];
                if (other.handle!=j.handle || other.offset!=j.offset || other.kind!=j.kind ||
                    other.cols!=j.cols || other.rows!=j.rows || other.stride!=j.stride) break;
                ++remaining;
            }
            Params p = {j.kind,j.rows,j.cols,j.stride,j.offset,uint32_t(remaining+1),
                        uint32_t(align256(j.cols)),uint32_t(align256(dBytes)/4),uint32_t(align256(oBytes)/4)};
            [encoder setBuffer:weights offset:0 atIndex:0];
            [encoder setBuffer:activation offset:qCursor atIndex:1];
            [encoder setBuffer:scales offset:dCursor atIndex:2];
            [encoder setBuffer:output offset:oCursor atIndex:3];
            [encoder setBytes:&p length:sizeof(p) atIndex:5];
            [encoder dispatchThreads:MTLSizeMake(size_t(j.rows)*32,1,1)
               threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            qCursor+=align256(j.cols); dCursor+=align256(dBytes); oCursor+=align256(oBytes);
        }
        [encoder endEncoding];
        [command commit]; [command waitUntilCompleted];
        if (command.status!=MTLCommandBufferStatusCompleted) return false;
        *ns = command.GPUEndTime>command.GPUStartTime ?
            uint64_t((command.GPUEndTime-command.GPUStartTime)*1.e9) : 0;
        for (size_t i=0; i<count; ++i)
            std::memcpy(jobs[i].result,(char *)output.contents+offsets[i],jobs[i].rows*sizeof(float));
        return true;
    }
}
