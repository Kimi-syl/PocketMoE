#include <metal_stdlib>
using namespace metal;

// Specialized quantized matrix-vector kernels and fused MoE / Mixer helpers.
// Quantized weights stay in the original GGUF byte layout.
struct Params {
    uint kind, rows, cols, stride, offset, tokens, qStep, dStep, oStep;
};

struct SwiGluParams {
    uint count, cols, gateStride, upStride, qStride, dStride, block32;
};

struct ReduceParams {
    uint tokens, rows, downStride, hasShared, sharedOffset, start[9];
};

struct MixerNormParams {
    uint tokens, qStep, dStep;
};

struct MixerSiluParams {
    uint tokens, zStride, qStep, dStep, block32, hasInject;
};

struct MixerCombineParams {
    uint tokens, gateStride, need256, need32;
};

struct DeltaStepParams {
    uint tokens, replayCount;
};

inline void load_q8_8(device const uchar *p, thread short4 &w0, thread short4 &w1) {
    ushort4 u = ushort4(*(device const packed_ushort4 *)p);
    w0 = short4(as_type<char4>(u.xy));
    w1 = short4(as_type<char4>(u.zw));
}

inline void load_act_8(device const char *p, thread short4 &x0, thread short4 &x1) {
    uint2 xv = *(device const uint2 *)p;
    x0 = short4(as_type<char4>(xv.x));
    x1 = short4(as_type<char4>(xv.y));
}

inline uint word16(device const uchar *b) {
    return uint(*(device const ushort *)b);
}

inline float scale16(device const uchar *b) {
    return float(*(device const half *)b);
}

inline float iq1m_scale(device const uchar *b) {
    ushort4 s = ushort4(*(device const packed_ushort4 *)(b + 48));
    ushort bits = ((s.x >> 12)      )
                | ((s.y >> 12) <<  4)
                | ((s.z >> 12) <<  8)
                | ((s.w >> 12) << 12);
    return float(as_type<half>(bits));
}

inline int4 read4_q(device const char *x, constant Params &p) {
    return int4(
        x[0],
        x[p.qStep],
        x[min(2u, p.tokens - 1) * p.qStep],
        x[min(3u, p.tokens - 1) * p.qStep]
    );
}

inline float4 read4_d(device const float *x, constant Params &p) {
    return float4(
        x[0],
        x[p.dStep],
        x[min(2u, p.tokens - 1) * p.dStep],
        x[min(3u, p.tokens - 1) * p.dStep]
    );
}

// ---------- F32 (kind == 0) ----------

kernel void pmoe_f32_1row(
    device const uchar *weights [[buffer(0)]],
    device const float *activation [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Params &p [[buffer(5)]],
    uint tid [[thread_position_in_grid]],
    ushort simdLane [[thread_index_in_simdgroup]])
{
    uint row = tid / 32;
    uint lane = uint(simdLane);
    if (row >= p.rows) return;
    device const float4 *w = (device const float4 *)(weights + p.offset + row * p.stride);
    device const float4 *x = (device const float4 *)activation;
    float4 a = 0.0f;
    uint vecs = p.cols / 4;
    for (uint i = lane; i < vecs; i += 32) {
        a = fma(w[i], x[i], a);
    }
    float total = simd_sum(a.x + a.y + a.z + a.w);
    if (lane == 0) out[row] = total;
}

kernel void pmoe_f32_1(
    device const uchar *weights [[buffer(0)]],
    device const float *activation [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Params &p [[buffer(5)]],
    uint tid [[thread_position_in_grid]],
    ushort simdLane [[thread_index_in_simdgroup]])
{
    uint row0 = (tid / 32) * 4;
    uint lane = uint(simdLane);
    if (row0 >= p.rows) return;
    bool has1 = (row0 + 1) < p.rows;
    bool has2 = (row0 + 2) < p.rows;
    bool has3 = (row0 + 3) < p.rows;
    device const uchar *base0 = weights + p.offset + row0 * p.stride;
    device const uchar *base1 = base0 + p.stride;
    device const uchar *base2 = base1 + p.stride;
    device const uchar *base3 = base2 + p.stride;
    float4 a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    uint vecs = p.cols / 4;
    if (row0 + 3 < p.rows) {
        for (uint i = lane; i < vecs; i += 32) {
            float4 xv = ((device const float4 *)activation)[i];
            a0 = fma(((device const float4 *)base0)[i], xv, a0);
            a1 = fma(((device const float4 *)base1)[i], xv, a1);
            a2 = fma(((device const float4 *)base2)[i], xv, a2);
            a3 = fma(((device const float4 *)base3)[i], xv, a3);
        }
        float4 tot = simd_sum(float4(
            a0.x + a0.y + a0.z + a0.w,
            a1.x + a1.y + a1.z + a1.w,
            a2.x + a2.y + a2.z + a2.w,
            a3.x + a3.y + a3.z + a3.w));
        if (lane == 0) {
            out[row0] = tot.x;
            out[row0 + 1] = tot.y;
            out[row0 + 2] = tot.z;
            out[row0 + 3] = tot.w;
        }
        return;
    }
    for (uint i = lane; i < vecs; i += 32) {
        float4 xv = ((device const float4 *)activation)[i];
        a0 = fma(((device const float4 *)base0)[i], xv, a0);
        if (has1) a1 = fma(((device const float4 *)base1)[i], xv, a1);
        if (has2) a2 = fma(((device const float4 *)base2)[i], xv, a2);
        if (has3) a3 = fma(((device const float4 *)base3)[i], xv, a3);
    }
    float t0 = simd_sum(a0.x + a0.y + a0.z + a0.w);
    float t1 = has1 ? simd_sum(a1.x + a1.y + a1.z + a1.w) : 0.0f;
    float t2 = has2 ? simd_sum(a2.x + a2.y + a2.z + a2.w) : 0.0f;
    float t3 = has3 ? simd_sum(a3.x + a3.y + a3.z + a3.w) : 0.0f;
    if (lane == 0) {
        out[row0] = t0;
        if (has1) out[row0 + 1] = t1;
        if (has2) out[row0 + 2] = t2;
        if (has3) out[row0 + 3] = t3;
    }
}

kernel void pmoe_f32_n(
    device const uchar *weights [[buffer(0)]],
    device const float *activation [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Params &p [[buffer(5)]],
    uint tid [[thread_position_in_grid]],
    ushort simdLane [[thread_index_in_simdgroup]])
{
    uint row = tid / 32, lane = uint(simdLane);
    if (row >= p.rows) return;
    device const float4 *w = (device const float4 *)(weights + p.offset + row * p.stride);
    float4 acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    uint vecs = p.cols / 4;
    uint qVecStep = p.qStep / 4;
    device const float4 *x0 = (device const float4 *)activation;
    device const float4 *x1 = x0 + qVecStep;
    device const float4 *x2 = x0 + min(2u, p.tokens - 1) * qVecStep;
    device const float4 *x3 = x0 + min(3u, p.tokens - 1) * qVecStep;
    for (uint i = lane; i < vecs; i += 32) {
        float4 wv = w[i];
        acc0 = fma(wv, x0[i], acc0);
        acc1 = fma(wv, x1[i], acc1);
        acc2 = fma(wv, x2[i], acc2);
        acc3 = fma(wv, x3[i], acc3);
    }
    float4 total = simd_sum(float4(
        acc0.x + acc0.y + acc0.z + acc0.w,
        acc1.x + acc1.y + acc1.z + acc1.w,
        acc2.x + acc2.y + acc2.z + acc2.w,
        acc3.x + acc3.y + acc3.z + acc3.w
    ));
    if (lane == 0) {
        for (uint t = 0; t < p.tokens; ++t) out[t * p.oStep + row] = total[t];
    }
}

// ---------- BF16 (kind == 30) ----------

inline float4 bf16_to_f32x4(ushort4 raw) {
    uint4 bits = uint4(raw) << 16;
    return as_type<float4>(bits);
}

inline float4 round_bf16x4(float4 v) {
    uint4 u = as_type<uint4>(v);
    uint4 lsb = (u >> 16) & 1u;
    return as_type<float4>((u + 0x7FFFu + lsb) & 0xFFFF0000u);
}

kernel void pmoe_bf16_1row(
    device const uchar *weights [[buffer(0)]],
    device const float *activation [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Params &p [[buffer(5)]],
    uint tid [[thread_position_in_grid]],
    ushort simdLane [[thread_index_in_simdgroup]])
{
    uint row = tid / 32;
    uint lane = uint(simdLane);
    if (row >= p.rows) return;
    device const ushort4 *w = (device const ushort4 *)(weights + p.offset + row * p.stride);
    device const float4 *x = (device const float4 *)activation;
    float4 a = 0.0f;
    uint vecs = p.cols / 4;
    for (uint i = lane; i < vecs; i += 32) {
        a = fma(bf16_to_f32x4(w[i]), round_bf16x4(x[i]), a);
    }
    float total = simd_sum(a.x + a.y + a.z + a.w);
    if (lane == 0) out[row] = total;
}

kernel void pmoe_bf16_1(
    device const uchar *weights [[buffer(0)]],
    device const float *activation [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Params &p [[buffer(5)]],
    uint tid [[thread_position_in_grid]],
    ushort simdLane [[thread_index_in_simdgroup]])
{
    uint row0 = (tid / 32) * 4;
    uint lane = uint(simdLane);
    if (row0 >= p.rows) return;
    bool has1 = (row0 + 1) < p.rows;
    bool has2 = (row0 + 2) < p.rows;
    bool has3 = (row0 + 3) < p.rows;
    device const uchar *base0 = weights + p.offset + row0 * p.stride;
    device const uchar *base1 = base0 + p.stride;
    device const uchar *base2 = base1 + p.stride;
    device const uchar *base3 = base2 + p.stride;
    float4 a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    uint vecs = p.cols / 4;
    if (row0 + 3 < p.rows) {
        for (uint i = lane; i < vecs; i += 32) {
            float4 xv = round_bf16x4(((device const float4 *)activation)[i]);
            a0 = fma(bf16_to_f32x4(((device const ushort4 *)base0)[i]), xv, a0);
            a1 = fma(bf16_to_f32x4(((device const ushort4 *)base1)[i]), xv, a1);
            a2 = fma(bf16_to_f32x4(((device const ushort4 *)base2)[i]), xv, a2);
            a3 = fma(bf16_to_f32x4(((device const ushort4 *)base3)[i]), xv, a3);
        }
        float4 tot = simd_sum(float4(
            a0.x + a0.y + a0.z + a0.w,
            a1.x + a1.y + a1.z + a1.w,
            a2.x + a2.y + a2.z + a2.w,
            a3.x + a3.y + a3.z + a3.w));
        if (lane == 0) {
            out[row0] = tot.x;
            out[row0 + 1] = tot.y;
            out[row0 + 2] = tot.z;
            out[row0 + 3] = tot.w;
        }
        return;
    }
    for (uint i = lane; i < vecs; i += 32) {
        float4 xv = round_bf16x4(((device const float4 *)activation)[i]);
        a0 = fma(bf16_to_f32x4(((device const ushort4 *)base0)[i]), xv, a0);
        if (has1) a1 = fma(bf16_to_f32x4(((device const ushort4 *)base1)[i]), xv, a1);
        if (has2) a2 = fma(bf16_to_f32x4(((device const ushort4 *)base2)[i]), xv, a2);
        if (has3) a3 = fma(bf16_to_f32x4(((device const ushort4 *)base3)[i]), xv, a3);
    }
    float t0 = simd_sum(a0.x + a0.y + a0.z + a0.w);
    float t1 = has1 ? simd_sum(a1.x + a1.y + a1.z + a1.w) : 0.0f;
    float t2 = has2 ? simd_sum(a2.x + a2.y + a2.z + a2.w) : 0.0f;
    float t3 = has3 ? simd_sum(a3.x + a3.y + a3.z + a3.w) : 0.0f;
    if (lane == 0) {
        out[row0] = t0;
        if (has1) out[row0 + 1] = t1;
        if (has2) out[row0 + 2] = t2;
        if (has3) out[row0 + 3] = t3;
    }
}

kernel void pmoe_bf16_n(
    device const uchar *weights [[buffer(0)]],
    device const float *activation [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Params &p [[buffer(5)]],
    uint tid [[thread_position_in_grid]],
    ushort simdLane [[thread_index_in_simdgroup]])
{
    uint row = tid / 32, lane = uint(simdLane);
    if (row >= p.rows) return;
    device const ushort4 *w = (device const ushort4 *)(weights + p.offset + row * p.stride);
    float4 acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    uint vecs = p.cols / 4;
    uint qVecStep = p.qStep / 4;
    device const float4 *x0 = (device const float4 *)activation;
    device const float4 *x1 = x0 + qVecStep;
    device const float4 *x2 = x0 + min(2u, p.tokens - 1) * qVecStep;
    device const float4 *x3 = x0 + min(3u, p.tokens - 1) * qVecStep;
    for (uint i = lane; i < vecs; i += 32) {
        float4 wv = bf16_to_f32x4(w[i]);
        acc0 = fma(wv, round_bf16x4(x0[i]), acc0);
        acc1 = fma(wv, round_bf16x4(x1[i]), acc1);
        acc2 = fma(wv, round_bf16x4(x2[i]), acc2);
        acc3 = fma(wv, round_bf16x4(x3[i]), acc3);
    }
    float4 total = simd_sum(float4(
        acc0.x + acc0.y + acc0.z + acc0.w,
        acc1.x + acc1.y + acc1.z + acc1.w,
        acc2.x + acc2.y + acc2.z + acc2.w,
        acc3.x + acc3.y + acc3.z + acc3.w
    ));
    if (lane == 0) {
        for (uint t = 0; t < p.tokens; ++t) out[t * p.oStep + row] = total[t];
    }
}

// 16-bit short4 FMA dot product: overflow-free for all int8 x int8 pairs
// (|a*b| <= 16256, |a0*b0 + a1*b1| <= 32512 <= 32767), then exact int32 sum.
inline int dot_short4x2(short4 t0, short4 t1, short4 x0, short4 x1) {
    short4 s = t0 * x0 + t1 * x1;
    return (int(s.x) + int(s.y)) + (int(s.z) + int(s.w));
}

inline int sum8(short4 x, short4 y) {
    short4 z = x + y;
    return int((z.x + z.y) + (z.z + z.w));
}

// ---------- Q8_0 (kind == 8) ----------
// 4 lanes per 32-element block -> 8 blocks (256 elements) per iteration per
// simdgroup, with a single simd_sum reduction after the loop.

kernel void pmoe_q8_0_1row(
    device const uchar *weights [[buffer(0)]],
    device const char *activation [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Params &p [[buffer(5)]],
    uint tid [[thread_position_in_grid]],
    ushort simdLane [[thread_index_in_simdgroup]])
{
    uint row = tid / 32;
    uint lane = uint(simdLane);
    if (row >= p.rows) return;
    device const uchar *base = weights + p.offset + row * p.stride;
    uint blocks = p.cols / 32;
    uint b_off = lane >> 2;
    uint q_off = (lane & 3) * 8;
    float total = 0.0f;
    for (uint i = b_off; i < blocks; i += 8) {
        short4 x0, x1, w0, w1;
        load_act_8(activation + 32 * i + q_off, x0, x1);
        device const uchar *b = base + 34 * i;
        load_q8_8(b + 2 + q_off, w0, w1);
        total = fma(scale16(b) * scales[i], float(dot_short4x2(w0, w1, x0, x1)), total);
    }
    total = simd_sum(total);
    if (lane == 0) out[row] = total;
}

kernel void pmoe_q8_0_1(
    device const uchar *weights [[buffer(0)]],
    device const char *activation [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Params &p [[buffer(5)]],
    uint tid [[thread_position_in_grid]],
    ushort simdLane [[thread_index_in_simdgroup]])
{
    uint row0 = (tid / 32) * 4;
    uint lane = uint(simdLane);
    if (row0 >= p.rows) return;
    device const uchar *base0 = weights + p.offset + row0 * p.stride;
    device const uchar *base1 = base0 + p.stride;
    device const uchar *base2 = base1 + p.stride;
    device const uchar *base3 = base2 + p.stride;
    uint blocks = p.cols / 32;
    uint b_off = lane >> 2;
    uint q_off = (lane & 3) * 8;
    float4 total = 0.0f;
    if (row0 + 3 < p.rows) {
        for (uint i = b_off; i < blocks; i += 8) {
            short4 x0, x1, w0, w1;
            load_act_8(activation + 32 * i + q_off, x0, x1);
            float sc = scales[i];
            device const uchar *b0 = base0 + 34 * i;
            device const uchar *b1 = base1 + 34 * i;
            device const uchar *b2 = base2 + 34 * i;
            device const uchar *b3 = base3 + 34 * i;
            load_q8_8(b0 + 2 + q_off, w0, w1);
            total.x = fma(scale16(b0) * sc, float(dot_short4x2(w0, w1, x0, x1)), total.x);
            load_q8_8(b1 + 2 + q_off, w0, w1);
            total.y = fma(scale16(b1) * sc, float(dot_short4x2(w0, w1, x0, x1)), total.y);
            load_q8_8(b2 + 2 + q_off, w0, w1);
            total.z = fma(scale16(b2) * sc, float(dot_short4x2(w0, w1, x0, x1)), total.z);
            load_q8_8(b3 + 2 + q_off, w0, w1);
            total.w = fma(scale16(b3) * sc, float(dot_short4x2(w0, w1, x0, x1)), total.w);
        }
        total = simd_sum(total);
        if (lane == 0) {
            out[row0] = total.x;
            out[row0 + 1] = total.y;
            out[row0 + 2] = total.z;
            out[row0 + 3] = total.w;
        }
        return;
    }
    bool has1 = (row0 + 1) < p.rows;
    bool has2 = (row0 + 2) < p.rows;
    for (uint i = b_off; i < blocks; i += 8) {
        short4 x0, x1, w0, w1;
        load_act_8(activation + 32 * i + q_off, x0, x1);
        float sc = scales[i];
        device const uchar *b0 = base0 + 34 * i;
        load_q8_8(b0 + 2 + q_off, w0, w1);
        total.x = fma(scale16(b0) * sc, float(dot_short4x2(w0, w1, x0, x1)), total.x);
        if (has1) {
            device const uchar *b1 = base1 + 34 * i;
            load_q8_8(b1 + 2 + q_off, w0, w1);
            total.y = fma(scale16(b1) * sc, float(dot_short4x2(w0, w1, x0, x1)), total.y);
        }
        if (has2) {
            device const uchar *b2 = base2 + 34 * i;
            load_q8_8(b2 + 2 + q_off, w0, w1);
            total.z = fma(scale16(b2) * sc, float(dot_short4x2(w0, w1, x0, x1)), total.z);
        }
    }
    total = simd_sum(total);
    if (lane == 0) {
        out[row0] = total.x;
        if (has1) out[row0 + 1] = total.y;
        if (has2) out[row0 + 2] = total.z;
    }
}

// 2 rows per simdgroup multi-token Q8_0: caches token activations in short4 registers.
// Runtime indexing of thread-local activation arrays can spill them to
// thread memory. Select the fixed batch width outside the weight loop.
template<uint N>
inline void q8_group(device const uchar *weights, device const char *activation,
                     device const float *scales, device float *out, constant Params &p,
                     uint tid, ushort simdLane)
{
    uint row0 = (tid / 32) * 2;
    uint lane = uint(simdLane);
    if (row0 >= p.rows) return;
    bool has1 = (row0 + 1) < p.rows;
    device const uchar *base0 = weights + p.offset + row0 * p.stride;
    device const uchar *base1 = base0 + p.stride;
    float4 total0 = 0.0f, total1 = 0.0f;
    uint blocks = p.cols / 32;
    uint b_off = lane >> 2;
    uint q_off = (lane & 3) * 8;
    for (uint i = b_off; i < blocks; i += 8) {
        short4 x0[4], x1[4];
        float4 sc = (N == 1) ? float4(scales[i]) : read4_d(scales + i, p);
        device const char *xbase = activation + 32 * i + q_off;
        #pragma unroll
        for (uint t = 0; t < N; ++t) {
            load_act_8(xbase + t * p.qStep, x0[t], x1[t]);
        }
        device const uchar *b0 = base0 + 34 * i;
        short4 w0, w1;
        load_q8_8(b0 + 2 + q_off, w0, w1);
        float4 s0 = scale16(b0) * sc;
        #pragma unroll
        for (uint t = 0; t < N; ++t) {
            total0[t] = fma(s0[t], float(dot_short4x2(w0, w1, x0[t], x1[t])), total0[t]);
        }
        if (has1) {
            device const uchar *b1 = base1 + 34 * i;
            load_q8_8(b1 + 2 + q_off, w0, w1);
            float4 s1 = scale16(b1) * sc;
            #pragma unroll
            for (uint t = 0; t < N; ++t) {
                total1[t] = fma(s1[t], float(dot_short4x2(w0, w1, x0[t], x1[t])), total1[t]);
            }
        }
    }
    total0 = simd_sum(total0);
    if (has1) total1 = simd_sum(total1);
    if (lane == 0) {
        #pragma unroll
        for (uint t = 0; t < N; ++t) {
            out[t * p.oStep + row0] = total0[t];
            if (has1) out[t * p.oStep + row0 + 1] = total1[t];
        }
    }
}

kernel void pmoe_q8_0_n(
    device const uchar *weights [[buffer(0)]],
    device const char *activation [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Params &p [[buffer(5)]],
    uint tid [[thread_position_in_grid]],
    ushort simdLane [[thread_index_in_simdgroup]])
{
    switch (p.tokens) {
        case 2: q8_group<2>(weights, activation, scales, out, p, tid, simdLane); break;
        case 3: q8_group<3>(weights, activation, scales, out, p, tid, simdLane); break;
        case 4: q8_group<4>(weights, activation, scales, out, p, tid, simdLane); break;
    }
}

// ---------- Q4_K and Q5_K ----------
// Four lanes own each group of 32 values using uniform uint3 scale loads,
// 64-bit uint2 weight loads, and 16-bit short4 ALU.
template<bool five>
inline void k_lane(device const uchar *b, uint lane, thread short4 &w0, thread short4 &w1,
                   thread int &scale, thread int &bias) {
    uint g = lane >> 2;
    uint col = (lane & 3) * 8;
    device const uint *su = (device const uint *)(b + 4);
    uint sh = (g & 3u) * 8u;
    uint lo = (su[0] >> sh) & 0xFFu;
    uint hi = (su[1] >> sh) & 0xFFu;
    uint ext = (su[2] >> sh) & 0xFFu;
    scale = int(g < 4 ? lo & 63u : (ext & 15u) | ((lo >> 6) << 4));
    bias = int(g < 4 ? hi & 63u : (ext >> 4) | ((hi >> 6) << 4));
    uint2 vq = uint2(*(device const packed_uint2 *)(b + (five ? 48 : 16) + 32 * (g >> 1) + col));
    uint shift = 4u * (g & 1u);
    uint q0 = (vq.x >> shift) & 0x0F0F0F0Fu;
    uint q1 = (vq.y >> shift) & 0x0F0F0F0Fu;
    w0 = short4(as_type<uchar4>(q0));
    w1 = short4(as_type<uchar4>(q1));
    if (five) {
        uint2 hq = uint2(*(device const packed_uint2 *)(b + 16 + col));
        uint h0 = ((hq.x >> g) & 0x01010101u) << 4;
        uint h1 = ((hq.y >> g) & 0x01010101u) << 4;
        w0 |= short4(as_type<uchar4>(h0));
        w1 |= short4(as_type<uchar4>(h1));
    }
}

template<bool five>
inline float k_row_lane(device const uchar *b, uint lane, short4 x0, short4 x1, int sum, float sc, float acc) {
    short4 w0, w1;
    int scale, bias;
    k_lane<five>(b, lane, w0, w1, scale, bias);
    int a = dot_short4x2(w0, w1, x0, x1) * scale;
    int m = sum * bias;
    float2 dm = float2(*(device const half2 *)b) * sc;
    return fma(dm.x, float(a), fma(-dm.y, float(m), acc));
}

template<bool five>
inline void k_single(device const uchar *weights, device const char *activation,
                     device const float *scales, device float *out, constant Params &p,
                     uint tid, uint lane) {
    uint first = (tid >> 5) * 4;
    if (first >= p.rows) return;
    device const uchar *base = weights + p.offset + first * p.stride;
    float4 total = 0;
    uint blocks = p.cols / 256;
    if (first + 3 < p.rows) {
        for (uint i = 0; i < blocks; ++i) {
            uint2 xv = *(device const uint2 *)(activation + i * 256 + 8 * lane);
            short4 x0 = short4(as_type<char4>(xv.x)), x1 = short4(as_type<char4>(xv.y));
            int sum = sum8(x0, x1);
            float sc = scales[i];
            device const uchar *b = base + i * (five ? 176 : 144);
            total.x = k_row_lane<five>(b, lane, x0, x1, sum, sc, total.x);
            total.y = k_row_lane<five>(b + p.stride, lane, x0, x1, sum, sc, total.y);
            total.z = k_row_lane<five>(b + 2 * p.stride, lane, x0, x1, sum, sc, total.z);
            total.w = k_row_lane<five>(b + 3 * p.stride, lane, x0, x1, sum, sc, total.w);
        }
        total = simd_sum(total);
        if (lane == 0) {
            out[first] = total.x;
            out[first + 1] = total.y;
            out[first + 2] = total.z;
            out[first + 3] = total.w;
        }
        return;
    }
    for (uint i = 0; i < blocks; ++i) {
        uint2 xv = *(device const uint2 *)(activation + i * 256 + 8 * lane);
        short4 x0 = short4(as_type<char4>(xv.x)), x1 = short4(as_type<char4>(xv.y));
        int sum = sum8(x0, x1);
        float sc = scales[i];
        device const uchar *b = base + i * (five ? 176 : 144);
        for (uint r = 0; r < 4; ++r) {
            if (first + r < p.rows)
                total[r] = k_row_lane<five>(b + r * p.stride, lane, x0, x1, sum, sc, total[r]);
        }
    }
    total = simd_sum(total);
    if (lane == 0) {
        for (uint r = 0; r < 4 && first + r < p.rows; ++r) out[first + r] = total[r];
    }
}

template<bool five, uint N>
inline void k_tile(device const uchar *weights, device const char *activation,
                    device const float *scales, device float *out, constant Params &p,
                    uint tid, uint lane) {
    uint row0 = (tid >> 5) * 2;
    if (row0 >= p.rows) return;
    bool has1 = (row0 + 1) < p.rows;
    device const uchar *base0 = weights + p.offset + row0 * p.stride;
    device const uchar *base1 = base0 + p.stride;
    float4 total0 = 0, total1 = 0;
    uint blocks = p.cols / 256;
    for (uint i = 0; i < blocks; ++i) {
        short4 x0[4], x1[4];
        int4 sx = 0;
        #pragma unroll
        for (uint t = 0; t < N; ++t) {
            device const char4 *x = (device const char4 *)(activation + t * p.qStep + i * 256 + 8 * lane);
            x0[t] = short4(x[0]);
            x1[t] = short4(x[1]);
            sx[t] = sum8(x0[t], x1[t]);
        }
        float4 sc = (N == 1) ? float4(scales[i]) : read4_d(scales + i, p);
        device const uchar *b0 = base0 + i * (five ? 176 : 144);
        short4 w0, w1;
        int scale, bias;
        k_lane<five>(b0, lane, w0, w1, scale, bias);
        int4 a0 = 0;
        #pragma unroll
        for (uint t = 0; t < N; ++t) {
            a0[t] = dot_short4x2(w0, w1, x0[t], x1[t]) * scale;
        }
        float2 dm0 = float2(*(device const half2 *)b0);
        // Preserve k_row_lane's nested FMAs. Adding the block to the running
        // sum separately changes logits when the same token is verified.
        total0 = fma(dm0.x * sc, float4(a0), fma(-(dm0.y * sc), float4(sx * bias), total0));
        if (has1) {
            device const uchar *b1 = base1 + i * (five ? 176 : 144);
            k_lane<five>(b1, lane, w0, w1, scale, bias);
            int4 a1 = 0;
            #pragma unroll
            for (uint t = 0; t < N; ++t) {
                a1[t] = dot_short4x2(w0, w1, x0[t], x1[t]) * scale;
            }
            float2 dm1 = float2(*(device const half2 *)b1);
            total1 = fma(dm1.x * sc, float4(a1), fma(-(dm1.y * sc), float4(sx * bias), total1));
        }
    }
    total0 = simd_sum(total0);
    if (has1) total1 = simd_sum(total1);
    if (lane == 0) {
        #pragma unroll
        for (uint t = 0; t < N; ++t) {
            out[t * p.oStep + row0] = total0[t];
            if (has1) out[t * p.oStep + row0 + 1] = total1[t];
        }
    }
}

template<bool five>
inline void k_group(device const uchar *weights, device const char *activation,
                    device const float *scales, device float *out, constant Params &p,
                    uint tid, uint lane) {
    switch (p.tokens) {
        case 1: k_tile<five,1>(weights, activation, scales, out, p, tid, lane); break;
        case 2: k_tile<five,2>(weights, activation, scales, out, p, tid, lane); break;
        case 3: k_tile<five,3>(weights, activation, scales, out, p, tid, lane); break;
        case 4: k_tile<five,4>(weights, activation, scales, out, p, tid, lane); break;
    }
}

kernel void pmoe_q4k_1(
    device const uchar *weights [[buffer(0)]],
    device const char *activation [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Params &p [[buffer(5)]],
    uint tid [[thread_position_in_grid]],
    ushort simdLane [[thread_index_in_simdgroup]])
{
    k_single<false>(weights, activation, scales, out, p, tid, uint(simdLane));
}

kernel void pmoe_q4k_n(
    device const uchar *weights [[buffer(0)]],
    device const char *activation [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Params &p [[buffer(5)]],
    uint tid [[thread_position_in_grid]],
    ushort simdLane [[thread_index_in_simdgroup]])
{
    k_group<false>(weights, activation, scales, out, p, tid, uint(simdLane));
}

kernel void pmoe_q5k_1(
    device const uchar *weights [[buffer(0)]],
    device const char *activation [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Params &p [[buffer(5)]],
    uint tid [[thread_position_in_grid]],
    ushort simdLane [[thread_index_in_simdgroup]])
{
    k_single<true>(weights, activation, scales, out, p, tid, uint(simdLane));
}

kernel void pmoe_q5k_n(
    device const uchar *weights [[buffer(0)]],
    device const char *activation [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Params &p [[buffer(5)]],
    uint tid [[thread_position_in_grid]],
    ushort simdLane [[thread_index_in_simdgroup]])
{
    k_group<true>(weights, activation, scales, out, p, tid, uint(simdLane));
}

// ---------- IQ1_M (29), IQ1_S (19), IQ2_XXS (16), IQ2_XS (17), IQ2_S (22) ----------
// Codebook table uses `device const` (L1 data cache, 32-lane parallel lookups)
// instead of `constant` (which serializes divergent lane indices on Apple GPUs),
// paired with 16-bit short4 ALU and 2-row multi-token / 4-row single-token kernels.

inline int iq1m_lane(device const uchar *b, device const char *table, uint lane,
                     short4 x0, short4 x1, int sumx) {
    uint high = uint(b[32 + (lane >> 1)]) >> (4 * (lane & 1));
    uint code = 1792 + (high & 7) * 256 + uint(b[lane]);
    int delta = (high & 8) ? -1 : 1;
    uint group = (word16(b + 48 + 2 * (lane >> 3)) >> (3 * ((lane >> 1) & 3))) & 7;
    device const char4 *tv = (device const char4 *)(table + code * 8);
    int dp = dot_short4x2(short4(tv[0]), short4(tv[1]), x0, x1);
    return ((dp << 3) + delta * sumx) * int(1 + 2 * group);
}

inline int iq1s_lane(device const uchar *b, device const char *table, uint lane,
                     short4 x0, short4 x1, int sumx) {
    uint h = word16(b + 34 + 2 * (lane >> 2));
    uint page = (h >> (3 * (lane & 3))) & 7;
    uint index = 1792 + 256 * page + uint(b[2 + lane]);
    device const char4 *tv = (device const char4 *)(table + 8 * index);
    int delta = (h & 0x8000) ? -1 : 1;
    int mult = int(1 + 2 * ((h >> 12) & 7));
    int dp = dot_short4x2(short4(tv[0]), short4(tv[1]), x0, x1);
    return ((dp << 3) + delta * sumx) * mult;
}

inline void iq2xxs_weights(device const uchar *b, device const char *table, uint lane,
                           thread short4 &t0, thread short4 &t1, thread int &mult) {
    device const uchar *part = b + 2 + 8 * (lane >> 2);
    uint bits = word16(part + 4) | (word16(part + 6) << 16);
    uint mask = (bits >> (7 * (lane & 3))) & 127;
    mask |= (popcount(mask) & 1) << 7;
    mult = int(1 + 2 * (bits >> 28));
    uint code = part[lane & 3];
    device const char4 *tv = (device const char4 *)(table + code * 8);
    short4 r0 = short4(tv[0]), r1 = short4(tv[1]);
    t0 = select(r0, -r0, bool4((mask & 1) != 0, (mask & 2) != 0, (mask & 4) != 0, (mask & 8) != 0));
    t1 = select(r1, -r1, bool4((mask & 16) != 0, (mask & 32) != 0, (mask & 64) != 0, (mask & 128) != 0));
}

inline void iq2xs_weights(device const uchar *b, device const char *table, uint lane,
                          thread short4 &t0, thread short4 &t1, thread int &mult) {
    uint data = word16(b + 2 + 2 * lane);
    uint code = 256 + (data & 511);
    uint mask = data >> 9;
    mask |= (popcount(mask) & 1) << 7;
    uint group = (uint(b[66 + (lane >> 2)]) >> (4 * ((lane >> 1) & 1))) & 15;
    device const char4 *tv = (device const char4 *)(table + code * 8);
    short4 r0 = short4(tv[0]), r1 = short4(tv[1]);
    t0 = select(r0, -r0, bool4((mask & 1) != 0, (mask & 2) != 0, (mask & 4) != 0, (mask & 8) != 0));
    t1 = select(r1, -r1, bool4((mask & 16) != 0, (mask & 32) != 0, (mask & 64) != 0, (mask & 128) != 0));
    mult = int(1 + 2 * group);
}

inline void iq2s_weights(device const uchar *b, device const char *table, uint lane,
                         thread short4 &t0, thread short4 &t1, thread int &mult) {
    uint hi = (uint(b[66 + (lane >> 2)]) >> (2 * (lane & 3))) & 3;
    uint code = 768 + hi * 256 + uint(b[2 + lane]);
    uint mask = b[34 + lane];
    uint group = (uint(b[74 + (lane >> 2)]) >> (4 * ((lane >> 1) & 1))) & 15;
    device const char4 *tv = (device const char4 *)(table + code * 8);
    short4 r0 = short4(tv[0]), r1 = short4(tv[1]);
    t0 = select(r0, -r0, bool4((mask & 1) != 0, (mask & 2) != 0, (mask & 4) != 0, (mask & 8) != 0));
    t1 = select(r1, -r1, bool4((mask & 16) != 0, (mask & 32) != 0, (mask & 64) != 0, (mask & 128) != 0));
    mult = int(1 + 2 * group);
}

template<uint KIND>
inline float iq_row_1(device const uchar *b, device const char *table, uint lane,
                      short4 x0, short4 x1, int sumx, float sc) {
    if (KIND == 29) {
        return (iq1m_scale(b) * sc) * float(iq1m_lane(b, table, lane, x0, x1, sumx));
    } else if (KIND == 19) {
        return (scale16(b) * sc) * float(iq1s_lane(b, table, lane, x0, x1, sumx));
    } else {
        short4 t0, t1;
        int mult;
        if (KIND == 16) iq2xxs_weights(b, table, lane, t0, t1, mult);
        else if (KIND == 17) iq2xs_weights(b, table, lane, t0, t1, mult);
        else iq2s_weights(b, table, lane, t0, t1, mult);
        return (scale16(b) * sc) * float(dot_short4x2(t0, t1, x0, x1) * mult);
    }
}

template<uint KIND, uint BLK>
inline void iq_single(device const uchar *weights, device const char *activation,
                      device const float *scales, device float *out,
                      device const char *table, constant Params &p,
                      uint tid, uint lane) {
    uint row0 = (tid >> 5) * 4;
    if (row0 >= p.rows) return;
    device const uchar *base0 = weights + p.offset + row0 * p.stride;
    device const uchar *base1 = base0 + p.stride;
    device const uchar *base2 = base1 + p.stride;
    device const uchar *base3 = base2 + p.stride;
    float4 total = 0.0f;
    uint blocks = p.cols / 256;
    if (row0 + 3 < p.rows) {
        for (uint i = 0; i < blocks; ++i) {
            device const char4 *xv = (device const char4 *)(activation + 256 * i + lane * 8);
            short4 x0 = short4(xv[0]), x1 = short4(xv[1]);
            int sumx = (KIND == 29 || KIND == 19) ? sum8(x0, x1) : 0;
            float sc = scales[i] * 0.125f;
            total.x += iq_row_1<KIND>(base0 + i * BLK, table, lane, x0, x1, sumx, sc);
            total.y += iq_row_1<KIND>(base1 + i * BLK, table, lane, x0, x1, sumx, sc);
            total.z += iq_row_1<KIND>(base2 + i * BLK, table, lane, x0, x1, sumx, sc);
            total.w += iq_row_1<KIND>(base3 + i * BLK, table, lane, x0, x1, sumx, sc);
        }
        total = simd_sum(total);
        if (lane == 0) {
            out[row0] = total.x;
            out[row0 + 1] = total.y;
            out[row0 + 2] = total.z;
            out[row0 + 3] = total.w;
        }
        return;
    }
    bool has1 = (row0 + 1) < p.rows;
    bool has2 = (row0 + 2) < p.rows;
    for (uint i = 0; i < blocks; ++i) {
        device const char4 *xv = (device const char4 *)(activation + 256 * i + lane * 8);
        short4 x0 = short4(xv[0]), x1 = short4(xv[1]);
        int sumx = (KIND == 29 || KIND == 19) ? sum8(x0, x1) : 0;
        float sc = scales[i] * 0.125f;
        total.x += iq_row_1<KIND>(base0 + i * BLK, table, lane, x0, x1, sumx, sc);
        if (has1) total.y += iq_row_1<KIND>(base1 + i * BLK, table, lane, x0, x1, sumx, sc);
        if (has2) total.z += iq_row_1<KIND>(base2 + i * BLK, table, lane, x0, x1, sumx, sc);
    }
    total = simd_sum(total);
    if (lane == 0) {
        out[row0] = total.x;
        if (has1) out[row0 + 1] = total.y;
        if (has2) out[row0 + 2] = total.z;
    }
}

template<uint KIND, uint N>
inline float4 iq_row_n(device const uchar *b, device const char *table, uint lane,
                       thread const short4 *x0, thread const short4 *x1,
                       int4 sx, float4 sc) {
    if (KIND == 29) {
        uint high = uint(b[32 + (lane >> 1)]) >> (4 * (lane & 1));
        uint code = 1792 + (high & 7) * 256 + uint(b[lane]);
        int delta = (high & 8) ? -1 : 1;
        int mult = int(1 + 2 * ((word16(b + 48 + 2 * (lane >> 3)) >> (3 * ((lane >> 1) & 3))) & 7));
        device const char4 *tv = (device const char4 *)(table + code * 8);
        short4 t0 = short4(tv[0]), t1 = short4(tv[1]);
        int4 z = 0;
        #pragma unroll
        for (uint t = 0; t < N; ++t) {
            z[t] = ((dot_short4x2(t0, t1, x0[t], x1[t]) << 3) + delta * sx[t]) * mult;
        }
        return (iq1m_scale(b) * sc) * float4(z);
    } else if (KIND == 19) {
        uint h = word16(b + 34 + 2 * (lane >> 2));
        uint page = (h >> (3 * (lane & 3))) & 7;
        uint index = 1792 + 256 * page + uint(b[2 + lane]);
        device const char4 *tv = (device const char4 *)(table + 8 * index);
        short4 t0 = short4(tv[0]), t1 = short4(tv[1]);
        int delta = (h & 0x8000) ? -1 : 1;
        int mult = int(1 + 2 * ((h >> 12) & 7));
        int4 z = 0;
        #pragma unroll
        for (uint t = 0; t < N; ++t) {
            z[t] = ((dot_short4x2(t0, t1, x0[t], x1[t]) << 3) + delta * sx[t]) * mult;
        }
        return (scale16(b) * sc) * float4(z);
    } else {
        short4 t0, t1;
        int mult;
        if (KIND == 16) iq2xxs_weights(b, table, lane, t0, t1, mult);
        else if (KIND == 17) iq2xs_weights(b, table, lane, t0, t1, mult);
        else iq2s_weights(b, table, lane, t0, t1, mult);
        int4 z = 0;
        #pragma unroll
        for (uint t = 0; t < N; ++t) {
            z[t] = dot_short4x2(t0, t1, x0[t], x1[t]) * mult;
        }
        return (scale16(b) * sc) * float4(z);
    }
}

template<uint KIND, uint BLK, uint N>
inline void iq_tile(device const uchar *weights, device const char *activation,
                     device const float *scales, device float *out,
                     device const char *table, constant Params &p,
                     uint tid, uint lane) {
    uint row0 = (tid >> 5) * 2;
    if (row0 >= p.rows) return;
    bool has1 = (row0 + 1) < p.rows;
    device const uchar *base0 = weights + p.offset + row0 * p.stride;
    device const uchar *base1 = base0 + p.stride;
    float4 total0 = 0.0f, total1 = 0.0f;
    uint blocks = p.cols / 256;
    for (uint i = 0; i < blocks; ++i) {
        short4 x0[4], x1[4];
        int4 sx = 0;
        device const char *xbase = activation + 256 * i + lane * 8;
        #pragma unroll
        for (uint t = 0; t < N; ++t) {
            device const char4 *xv = (device const char4 *)(xbase + t * p.qStep);
            x0[t] = short4(xv[0]);
            x1[t] = short4(xv[1]);
            if (KIND == 29 || KIND == 19) sx[t] = sum8(x0[t], x1[t]);
        }
        float4 sc = 0.125f * ((N == 1) ? float4(scales[i]) : read4_d(scales + i, p));
        total0 += iq_row_n<KIND, N>(base0 + i * BLK, table, lane, x0, x1, sx, sc);
        if (has1) total1 += iq_row_n<KIND, N>(base1 + i * BLK, table, lane, x0, x1, sx, sc);
    }
    total0 = simd_sum(total0);
    if (has1) total1 = simd_sum(total1);
    if (lane == 0) {
        #pragma unroll
        for (uint t = 0; t < N; ++t) {
            out[t * p.oStep + row0] = total0[t];
            if (has1) out[t * p.oStep + row0 + 1] = total1[t];
        }
    }
}

template<uint KIND, uint BLK>
inline void iq_group(device const uchar *weights, device const char *activation,
                     device const float *scales, device float *out,
                     device const char *table, constant Params &p,
                     uint tid, uint lane) {
    switch (p.tokens) {
        case 2: iq_tile<KIND,BLK,2>(weights, activation, scales, out, table, p, tid, lane); break;
        case 3: iq_tile<KIND,BLK,3>(weights, activation, scales, out, table, p, tid, lane); break;
        case 4: iq_tile<KIND,BLK,4>(weights, activation, scales, out, table, p, tid, lane); break;
    }
}

kernel void pmoe_iq1m_1(
    device const uchar *weights [[buffer(0)]], device const char *activation [[buffer(1)]],
    device const float *scales [[buffer(2)]], device float *out [[buffer(3)]],
    device const char *table [[buffer(4)]], constant Params &p [[buffer(5)]],
    uint tid [[thread_position_in_grid]], ushort simdLane [[thread_index_in_simdgroup]]) {
    iq_single<29, 56>(weights, activation, scales, out, table, p, tid, uint(simdLane));
}
kernel void pmoe_iq1m_n(
    device const uchar *weights [[buffer(0)]], device const char *activation [[buffer(1)]],
    device const float *scales [[buffer(2)]], device float *out [[buffer(3)]],
    device const char *table [[buffer(4)]], constant Params &p [[buffer(5)]],
    uint tid [[thread_position_in_grid]], ushort simdLane [[thread_index_in_simdgroup]]) {
    iq_group<29, 56>(weights, activation, scales, out, table, p, tid, uint(simdLane));
}
kernel void pmoe_iq1s_1(
    device const uchar *weights [[buffer(0)]], device const char *activation [[buffer(1)]],
    device const float *scales [[buffer(2)]], device float *out [[buffer(3)]],
    device const char *table [[buffer(4)]], constant Params &p [[buffer(5)]],
    uint tid [[thread_position_in_grid]], ushort simdLane [[thread_index_in_simdgroup]]) {
    iq_single<19, 50>(weights, activation, scales, out, table, p, tid, uint(simdLane));
}
kernel void pmoe_iq1s_n(
    device const uchar *weights [[buffer(0)]], device const char *activation [[buffer(1)]],
    device const float *scales [[buffer(2)]], device float *out [[buffer(3)]],
    device const char *table [[buffer(4)]], constant Params &p [[buffer(5)]],
    uint tid [[thread_position_in_grid]], ushort simdLane [[thread_index_in_simdgroup]]) {
    iq_group<19, 50>(weights, activation, scales, out, table, p, tid, uint(simdLane));
}
kernel void pmoe_iq2xxs_1(
    device const uchar *weights [[buffer(0)]], device const char *activation [[buffer(1)]],
    device const float *scales [[buffer(2)]], device float *out [[buffer(3)]],
    device const char *table [[buffer(4)]], constant Params &p [[buffer(5)]],
    uint tid [[thread_position_in_grid]], ushort simdLane [[thread_index_in_simdgroup]]) {
    iq_single<16, 66>(weights, activation, scales, out, table, p, tid, uint(simdLane));
}
kernel void pmoe_iq2xxs_n(
    device const uchar *weights [[buffer(0)]], device const char *activation [[buffer(1)]],
    device const float *scales [[buffer(2)]], device float *out [[buffer(3)]],
    device const char *table [[buffer(4)]], constant Params &p [[buffer(5)]],
    uint tid [[thread_position_in_grid]], ushort simdLane [[thread_index_in_simdgroup]]) {
    iq_group<16, 66>(weights, activation, scales, out, table, p, tid, uint(simdLane));
}
kernel void pmoe_iq2xs_1(
    device const uchar *weights [[buffer(0)]], device const char *activation [[buffer(1)]],
    device const float *scales [[buffer(2)]], device float *out [[buffer(3)]],
    device const char *table [[buffer(4)]], constant Params &p [[buffer(5)]],
    uint tid [[thread_position_in_grid]], ushort simdLane [[thread_index_in_simdgroup]]) {
    iq_single<17, 74>(weights, activation, scales, out, table, p, tid, uint(simdLane));
}
kernel void pmoe_iq2xs_n(
    device const uchar *weights [[buffer(0)]], device const char *activation [[buffer(1)]],
    device const float *scales [[buffer(2)]], device float *out [[buffer(3)]],
    device const char *table [[buffer(4)]], constant Params &p [[buffer(5)]],
    uint tid [[thread_position_in_grid]], ushort simdLane [[thread_index_in_simdgroup]]) {
    iq_group<17, 74>(weights, activation, scales, out, table, p, tid, uint(simdLane));
}
kernel void pmoe_iq2s_1(
    device const uchar *weights [[buffer(0)]], device const char *activation [[buffer(1)]],
    device const float *scales [[buffer(2)]], device float *out [[buffer(3)]],
    device const char *table [[buffer(4)]], constant Params &p [[buffer(5)]],
    uint tid [[thread_position_in_grid]], ushort simdLane [[thread_index_in_simdgroup]]) {
    iq_single<22, 82>(weights, activation, scales, out, table, p, tid, uint(simdLane));
}
kernel void pmoe_iq2s_n(
    device const uchar *weights [[buffer(0)]], device const char *activation [[buffer(1)]],
    device const float *scales [[buffer(2)]], device float *out [[buffer(3)]],
    device const char *table [[buffer(4)]], constant Params &p [[buffer(5)]],
    uint tid [[thread_position_in_grid]], ushort simdLane [[thread_index_in_simdgroup]]) {
    iq_group<22, 82>(weights, activation, scales, out, table, p, tid, uint(simdLane));
}

// ---------- Fused MoE helpers ----------

// Metal 3 tier-2 argument buffer. A single grid spans every routed expert,
// with up to four tokens per shared weight row. Inputs are already contiguous
// by expert; the first slot also determines the output and scale offsets.
struct ExpertRun {
    device const uchar *weight;
    uint first, count;
};
struct RoutedParams {
    uint kind, rows, cols, stride, offset, upOffset, blockBytes, outStep;
};
kernel void pmoe_routed(
    device const ExpertRun *runs [[buffer(0)]],
    device const char *activation [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device float *out [[buffer(3)]],
    device const char *table [[buffer(4)]],
    constant RoutedParams &p [[buffer(5)]],
    uint2 tid [[thread_position_in_grid]],
    ushort simdLane [[thread_index_in_simdgroup]])
{
    const uint lane = uint(simdLane);
    const uint line = tid.x / 32;
    const bool isUp = line >= p.rows;
    const uint row = isUp ? line - p.rows : line;
    const uint first = runs[tid.y].first;
    const uint count = runs[tid.y].count;
    device const uchar *base = runs[tid.y].weight +
        (isUp ? p.upOffset : p.offset) + row * p.stride;
    float4 total = 0;
    for (uint i = 0; i < p.cols / 256; ++i) {
        device const uchar *b = base + i * p.blockBytes;
        short4 w0, w1;
        int mult;
        if (p.kind == 16) iq2xxs_weights(b, table, lane, w0, w1, mult);
        else if (p.kind == 17) iq2xs_weights(b, table, lane, w0, w1, mult);
        else if (p.kind == 22) iq2s_weights(b, table, lane, w0, w1, mult);
        float scale = (p.kind == 29 ? iq1m_scale(b) : scale16(b)) * 0.125f;
        for (uint t = 0; t < count; ++t) {
            device const char4 *x = (device const char4 *)(activation + (first+t)*p.cols + i*256 + 8*lane);
            short4 x0 = short4(x[0]), x1 = short4(x[1]);
            int z = p.kind == 29 ? iq1m_lane(b, table, lane, x0, x1, sum8(x0,x1))
                  : p.kind == 19 ? iq1s_lane(b, table, lane, x0, x1, sum8(x0,x1))
                                 : dot_short4x2(w0,w1,x0,x1) * mult;
            total[t] = fma(scale * scales[(first+t)*64 + i], float(z), total[t]);
        }
    }
    total = simd_sum(total);
    if (lane == 0) {
        for (uint t = 0; t < count; ++t) {
            out[(first+t)*p.outStep + line] = total[t];
        }
    }
}


kernel void pmoe_swiglu_quant(
    device const float *gateBuf [[buffer(0)]],
    device const float *upBuf [[buffer(1)]],
    device char *qOut [[buffer(2)]],
    device float *dOut [[buffer(3)]],
    constant SwiGluParams &p [[buffer(4)]],
    uint tid [[thread_position_in_grid]],
    ushort simdLane [[thread_index_in_simdgroup]])
{
    uint sg = tid / 32;
    uint lane = uint(simdLane);
    if (p.block32) {
        uint blocksPerVec = p.cols / 32;
        uint vec = sg / blocksPerVec;
        uint blk = sg % blocksPerVec;
        if (vec >= p.count) return;
        uint idx = blk * 32 + lane;
        float g = gateBuf[vec * p.gateStride + idx];
        float u = upBuf[vec * p.upStride + idx];
        float v = (g / (1.0f + exp(-g))) * u;
        float maxAbs = simd_max(fabs(v));
        float d = float(half(maxAbs / 127.0f));
        float inv = (maxAbs > 0.0f) ? (127.0f / maxAbs) : 0.0f;
        qOut[vec * p.qStride + idx] = char(clamp(int(round(v * inv)), -127, 127));
        if (lane == 0) dOut[vec * p.dStride + blk] = d;
    } else {
        uint blocksPerVec = p.cols / 256;
        uint vec = sg / blocksPerVec;
        uint sb = sg % blocksPerVec;
        if (vec >= p.count) return;
        float h[8];
        float localMax = 0.0f;
        uint base = sb * 256 + lane;
        for (uint k = 0; k < 8; ++k) {
            uint idx = base + k * 32;
            float g = gateBuf[vec * p.gateStride + idx];
            float u = upBuf[vec * p.upStride + idx];
            float v = (g / (1.0f + exp(-g))) * u;
            h[k] = v;
            localMax = max(localMax, fabs(v));
        }
        float maxAbs = simd_max(localMax);
        float d = maxAbs / 127.0f;
        float inv = (maxAbs > 0.0f) ? (127.0f / maxAbs) : 0.0f;
        for (uint k = 0; k < 8; ++k) {
            qOut[vec * p.qStride + base + k * 32] = char(clamp(int(rint(h[k] * inv)), -127, 127));
        }
        if (lane == 0) dOut[vec * p.dStride + sb] = d;
    }
}

kernel void pmoe_weighted_reduce(
    device const float *downBuf [[buffer(0)]],
    device const uint *taskIndices [[buffer(1)]],
    device const float *taskWeights [[buffer(2)]],
    device const float *sharedAlphas [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant ReduceParams &p [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    uint total = p.tokens * p.rows;
    if (tid >= total) return;
    uint t = tid / p.rows;
    uint r = tid % p.rows;
    float acc = 0.0f;
    for (uint i = p.start[t]; i < p.start[t + 1]; ++i) {
        acc = fma(taskWeights[i], downBuf[taskIndices[i] * p.downStride + r], acc);
    }
    if (p.hasShared) {
        acc = fma(sharedAlphas[t], downBuf[(p.sharedOffset + t) * p.downStride + r], acc);
    }
    out[t * p.rows + r] = acc;
}

// ---------- Fused Mixer helpers ----------

kernel void pmoe_mixer_norm_q8(
    device const float *x [[buffer(0)]],
    device const float *gamma [[buffer(1)]],
    device float *normOut [[buffer(2)]],
    device char *qOut [[buffer(3)]],
    device float *dOut [[buffer(4)]],
    constant MixerNormParams &p [[buffer(5)]],
    uint tid [[thread_position_in_grid]],
    ushort simdLane [[thread_index_in_simdgroup]])
{
    uint sg = tid / 32;
    uint lane = uint(simdLane);
    uint t = sg / 4;
    uint stream = sg % 4;
    if (t >= p.tokens) return;
    uint base = t * 8192 + stream * 2048;
    uint gbase = stream * 2048;
    float sumSq = 0.0f;
    for (uint k = 0; k < 64; ++k) {
        float v = x[base + k * 32 + lane];
        sumSq = fma(v, v, sumSq);
    }
    sumSq = simd_sum(sumSq);
    float invRms = rsqrt(sumSq * (1.0f / 2048.0f) + 1e-6f);
    for (uint k = 0; k < 64; ++k) {
        uint idx = k * 32 + lane;
        float v = (x[base + idx] * invRms) * gamma[gbase + idx];
        normOut[base + idx] = v;
        float maxAbs = simd_max(fabs(v));
        float d = float(half(maxAbs / 127.0f));
        float inv = (maxAbs > 0.0f) ? (127.0f / maxAbs) : 0.0f;
        qOut[t * p.qStep + stream * 2048 + idx] = char(clamp(int(round(v * inv)), -127, 127));
        if (lane == 0) dOut[t * p.dStep + stream * 64 + k] = d;
    }
}

kernel void pmoe_mixer_silu_quant(
    device const float *zBuf [[buffer(0)]],
    device char *qOut [[buffer(1)]],
    device float *dOut [[buffer(2)]],
    device float *injectOut [[buffer(3)]],
    constant MixerSiluParams &p [[buffer(4)]],
    uint tid [[thread_position_in_grid]],
    ushort simdLane [[thread_index_in_simdgroup]])
{
    uint t = tid / 32;
    uint lane = uint(simdLane);
    if (t >= p.tokens) return;
    device const float *z = zBuf + t * p.zStride;
    if (p.block32) {
        for (uint k = 0; k < 8; ++k) {
            uint idx = k * 32 + lane;
            float a = z[idx] * 0.25f;
            float v = a / (1.0f + exp(-a));
            float maxAbs = simd_max(fabs(v));
            float d = float(half(maxAbs / 127.0f));
            float inv = (maxAbs > 0.0f) ? (127.0f / maxAbs) : 0.0f;
            qOut[t * p.qStep + idx] = char(clamp(int(round(v * inv)), -127, 127));
            if (lane == 0) dOut[t * p.dStep + k] = d;
        }
    } else {
        float h[8];
        float localMax = 0.0f;
        for (uint k = 0; k < 8; ++k) {
            float a = z[k * 32 + lane] * 0.25f;
            float v = a / (1.0f + exp(-a));
            h[k] = v;
            localMax = max(localMax, fabs(v));
        }
        float maxAbs = simd_max(localMax);
        float d = maxAbs / 127.0f;
        float inv = (maxAbs > 0.0f) ? (127.0f / maxAbs) : 0.0f;
        for (uint k = 0; k < 8; ++k) {
            qOut[t * p.qStep + k * 32 + lane] = char(clamp(int(rint(h[k] * inv)), -127, 127));
        }
        if (lane == 0) dOut[t * p.dStep] = d;
    }
    if (p.hasInject && lane < 4) {
        float a = z[256 + lane] * 0.25f;
        injectOut[t * 4 + lane] = 2.0f / (1.0f + exp(-a));
    }
}

kernel void pmoe_mixer_combine(
    device const float *normBuf [[buffer(0)]],
    device const float *gateBuf [[buffer(1)]],
    device float *mixedOut [[buffer(2)]],
    constant MixerCombineParams &p [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    uint total = p.tokens * 2048;
    if (tid >= total) return;
    uint t = tid / 2048;
    uint j = tid % 2048;
    device const float *n = normBuf + t * 8192;
    device const float *g = gateBuf + t * p.gateStride;
    float acc = 0.0f;
    for (uint s = 0; s < 4; ++s) {
        uint idx = s * 2048 + j;
        float sig = 1.0f / (1.0f + exp(-g[idx]));
        acc = fma(0.25f * n[idx], sig, acc);
    }
    mixedOut[t * 2048 + j] = acc;
}

// ---------- Fused DeltaNet recurrent step (fast-math with precise transcendentals) ----------
// paramsBuf layout: [0..32) a, [32..64) dt, [64..192) gamma, [192..32960) conv (4*8192).

// Rows 0..2 are the committed history, rows 3.. are raw projections.
// No thread writes these inputs. Every token can convolve concurrently.
inline float delta_sample(device const float *history, device const float *raw,
                          uint row, uint col) {
    return row < 3 ? history[row * 8192 + col] : raw[(row - 3) * 12288 + col];
}

kernel void pmoe_delta_conv_norm(
    device const float *raw [[buffer(0)]],
    device const float *live [[buffer(1)]],
    device const float *paramsBuf [[buffer(2)]],
    device float *tape [[buffer(3)]],
    constant DeltaStepParams &p [[buffer(4)]],
    device float *staged [[buffer(5)]],
    device float *normalized [[buffer(6)]],
    device const float *ba [[buffer(7)]],
    device float2 *factors [[buffer(8)]],
    uint tid [[thread_position_in_grid]],
    ushort simdLane [[thread_index_in_simdgroup]])
{
    uint t = tid / 2048, sg = (tid / 32) & 63u, lane = uint(simdLane);
    uint base = sg * 128;
    device const float *hist = live + 32 * 128 * 128;
    device float *next = staged + 32 * 128 * 128;
    device const float *convW = paramsBuf + 192;
    // One SIMD group per token computes the 32 head parameters once.
    if (sg == 0) {
        float beta = 1.0f / (1.0f + precise::exp(-ba[t * 64 + lane]));
        float a = ba[t * 64 + 32 + lane] + paramsBuf[32 + lane];
        float sp = a > 20.0f ? a : precise::log(1.0f + precise::exp(a));
        float decay = precise::exp(paramsBuf[lane] * sp);
        factors[t * 32 + lane] = float2(beta, decay);
        if (t < p.replayCount) tape[t * 14368 + 14336 + lane] = decay;
    }
    float v[4];
    for (uint k = 0; k < 4; ++k) {
        uint i = base + k * 32 + lane;
        float x = raw[t * 12288 + i];
        float h0 = delta_sample(hist, raw, t, i);
        float h1 = delta_sample(hist, raw, t + 1, i);
        float h2 = delta_sample(hist, raw, t + 2, i);
        if (t + 1 == p.tokens) {
            next[i] = h1;
            next[8192 + i] = h2;
            next[16384 + i] = x;
        }
        if (t < p.replayCount) tape[t * 14368 + i] = x;
        float acc = fma(x, convW[4 * i + 3],
                    fma(h2, convW[4 * i + 2],
                    fma(h1, convW[4 * i + 1], h0 * convW[4 * i])));
        v[k] = acc / (1.0f + precise::exp(-acc));
    }
    if (sg < 32) {
        float sq = fma(v[0], v[0], fma(v[1], v[1], fma(v[2], v[2], v[3] * v[3])));
        float s = precise::rsqrt((simd_sum(sq) + 1e-6f) * (1.0f / 128.0f));
        for (uint k = 0; k < 4; ++k) {
            v[k] = (v[k] * s) * 0.08838834764831845f;
        }
    }
    for (uint k = 0; k < 4; ++k) {
        normalized[t * 8192 + base + k * 32 + lane] = v[k];
        if (t < p.replayCount && sg >= 16 && sg < 32) {
            tape[t * 14368 + 8192 + base - 2048 + k * 32 + lane] = v[k];
        }
    }
}

// One group owns one recurrent row across the entire verification batch.
// Keep its 128 floats in registers. A failed command only dirties staging.
kernel void pmoe_delta_recur(
    device const float *normalized [[buffer(0)]],
    device const float2 *factors [[buffer(1)]],
    device const float4 *live [[buffer(2)]],
    device float4 *staged [[buffer(3)]],
    device float *deltaMid [[buffer(4)]],
    constant DeltaStepParams &p [[buffer(5)]],
    device float *tape [[buffer(6)]],
    uint tid [[thread_position_in_grid]],
    ushort simdLane [[thread_index_in_simdgroup]])
{
    uint sg = tid / 32, lane = uint(simdLane);
    uint h = sg / 128, at = (h & 15u) * 128;
    float4 r = live[tid];
    for (uint t = 0; t < p.tokens; ++t) {
        device const float *qkv = normalized + t * 8192;
        float2 f = factors[t * 32 + h];
        float4 k = ((device const float4 *)(qkv + 2048 + at))[lane];
        float4 q = ((device const float4 *)(qkv + at))[lane];
        r *= f.y;
        float dk = simd_sum(fma(r.x, k.x, fma(r.y, k.y, fma(r.z, k.z, r.w * k.w))));
        float d = f.x * (qkv[4096 + sg] - dk);
        if (t < p.replayCount && lane == 0) tape[t * 14368 + 10240 + sg] = d;
        r = fma(float4(d), k, r);
        float dq = simd_sum(fma(r.x, q.x, fma(r.y, q.y, fma(r.z, q.z, r.w * q.w))));
        if (lane == 0) deltaMid[t * 4096 + sg] = dq * 0.08838834764831845f;
    }
    staged[tid] = r;
}

kernel void pmoe_delta_norm_gate(
    device const float *deltaMid [[buffer(0)]],
    device const float *qkvzBuf [[buffer(1)]],
    device const float *paramsBuf [[buffer(2)]],
    device float *yOut [[buffer(3)]],
    uint tid [[thread_position_in_grid]],
    ushort simdLane [[thread_index_in_simdgroup]])
{
    uint t = tid / 1024, h = (tid / 32) & 31u, lane = uint(simdLane);
    device const float *mid = deltaMid + t * 4096 + h * 128;
    device const float *z = qkvzBuf + t * 12288 + 8192 + h * 128;
    device const float *gamma = paramsBuf + 64;
    device float *dst = yOut + t * 4096 + h * 128;
    float v[4];
    for (uint k = 0; k < 4; ++k) v[k] = mid[k * 32 + lane];
    float sq = fma(v[0], v[0], fma(v[1], v[1], fma(v[2], v[2], v[3] * v[3])));
    float invRms = precise::rsqrt(simd_sum(sq) * (1.0f / 128.0f) + 1e-6f);
    for (uint k = 0; k < 4; ++k) {
        uint idx = k * 32 + lane;
        dst[idx] = ((v[k] * invRms) * gamma[idx]) / (1.0f + precise::exp(-z[idx]));
    }
}

// Chain boundaries must reproduce the CPU's separate multiply and add,
// and quantize the same bytes even on values bordering a half-integer.
// Keep fast math in the matrix kernels. Restrict the stricter FP mode to
// this small part of the pipeline.
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

inline float quant_div(float a, float b) {
    if (b == 0.0f) return 0.0f;
    // Correct a reciprocal estimate using the unrounded residual. Both
    // arguments are normal for the activation scales used here.
    float r = 1.0f / b;
    r = fma(r, fma(-r, b, 1.0f), r);
    float q = a * r;
    return fma(fma(-q, b, a), r, q);
}

// Reuse one quantized mixed vector across every matrix of the same block
// size. Q8_0 uses half scales and round-away; Q8_K uses signed reciprocal
// scales and round-to-even, as in pmoe_quant::Input.
kernel void pmoe_project_quant(
    device const float *input [[buffer(0)]],
    device char *q [[buffer(1)]],
    device float *d [[buffer(2)]],
    constant uint &block [[buffer(3)]],
    uint tid [[thread_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint group = tid / 32;
    if (block == 32) {
        float v = input[tid];
        float scale = quant_div(simd_max(fabs(v)), 127.0f);
        float inv = quant_div(1.0f, scale);
        q[tid] = char(clamp(int(round(v * inv)), -127, 127));
        if (lane == 0) d[group] = float(half(scale));
    } else {
        uint base = group * 256 + lane;
        float v[8];
        float peak = 0.0f;
        uint best = 0;
        for (uint i = 0; i < 8; ++i) {
            v[i] = input[base + i * 32];
            if (fabs(v[i]) > fabs(peak)) { peak = v[i]; best = i; }
        }
        float maximum = simd_max(fabs(peak));
        uint index = simd_min(fabs(peak) == maximum ? best * 32 + lane : 256u);
        peak = simd_shuffle(peak, ushort(index & 31u));
        float inv = quant_div(-127.0f, peak);
        for (uint i = 0; i < 8; ++i) {
            q[base + i * 32] = char(clamp(int(rint(v[i] * inv)), -127, 127));
        }
        if (lane == 0) d[group] = quant_div(1.0f, inv);
    }
}

kernel void pmoe_residual(
    device float *streams [[buffer(0)]],
    device const float *projected [[buffer(1)]],
    constant float *inject [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    streams[tid] += inject[tid / 2048] * projected[(tid / 8192) * 2048 + tid % 2048];
}

kernel void pmoe_residual_save(
    device float *streams [[buffer(0)]],
    device const float *projected [[buffer(1)]],
    constant float *inject [[buffer(2)]],
    device float *saved [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    float v = streams[tid] + inject[tid / 2048] * projected[(tid / 8192) * 2048 + tid % 2048];
    streams[tid] = v;
    saved[tid] = v;
}

// Fused Stage 5 + projection quantization: computes mixed[2048] from normBuf & gateBuf
// and quantizes in registers directly into Q8_K (256-block) and/or Q8_0 (32-block)
// matching pmoe_project_quant bit-for-bit while eliminating one full-GPU memory barrier.
kernel void pmoe_mixer_combine_quant(
    device const float *normBuf [[buffer(0)]],
    device const float *gateBuf [[buffer(1)]],
    device float *mixedOut [[buffer(2)]],
    device char *q256 [[buffer(3)]],
    device float *d256 [[buffer(4)]],
    device char *q32 [[buffer(5)]],
    device float *d32 [[buffer(6)]],
    constant MixerCombineParams &p [[buffer(7)]],
    uint tid [[thread_position_in_grid]],
    ushort simdLane [[thread_index_in_simdgroup]])
{
    uint group = tid / 32;
    uint lane = uint(simdLane);
    uint t = group / 8;
    uint sb = group % 8;
    if (t >= p.tokens) return;
    device const float *n = normBuf + t * 8192;
    device const float *g = gateBuf + t * p.gateStride;
    uint base = sb * 256 + lane;
    uint outBase = group * 256 + lane;
    float v[8];
    float peak = 0.0f;
    uint best = 0;
    for (uint i = 0; i < 8; ++i) {
        uint j = base + i * 32;
        float acc = 0.0f;
        for (uint s = 0; s < 4; ++s) {
            uint idx = s * 2048 + j;
            float sig = 1.0f / (1.0f + exp(-g[idx]));
            acc = fma(0.25f * n[idx], sig, acc);
        }
        v[i] = acc;
        mixedOut[outBase + i * 32] = acc;
        if (p.need32) {
            float scale = quant_div(simd_max(fabs(acc)), 127.0f);
            float inv = quant_div(1.0f, scale);
            q32[outBase + i * 32] = char(clamp(int(round(acc * inv)), -127, 127));
            if (lane == 0) d32[group * 8 + i] = float(half(scale));
        }
        if (p.need256 && fabs(acc) > fabs(peak)) {
            peak = acc;
            best = i;
        }
    }
    if (p.need256) {
        float maximum = simd_max(fabs(peak));
        uint index = simd_min(fabs(peak) == maximum ? best * 32 + lane : 256u);
        peak = simd_shuffle(peak, ushort(index & 31u));
        float inv = quant_div(-127.0f, peak);
        for (uint i = 0; i < 8; ++i) {
            q256[outBase + i * 32] = char(clamp(int(rint(v[i] * inv)), -127, 127));
        }
        if (lane == 0) d256[group] = quant_div(1.0f, inv);
    }
}

// Visible Q4_0 cache rows: K[2][144] followed by V[2][144]. Each token
// owns a different list of causal positions, rounded up to 64 for dispatch.
struct SparseParams {
    uint visible[4];
    uint span;
    uint parts;
};

// Eight lanes cover a key, one per quant block. Do the eight FP32 additions
// in the same order as the CPU, after each integer dot product is complete.
kernel void pmoe_sparse_scores(
    device const uchar *kv [[buffer(0)]],
    device const char *queries [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device float *scores [[buffer(3)]],
    constant SparseParams &p [[buffer(4)]],
    uint tid [[thread_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint item = tid / 8, block = tid & 7u;
    uint head = item / p.span, pos = item % p.span, token = head / 16;
    bool valid = pos < p.visible[token];
    float v = 0;
    if (valid) {
        uint key = (token * p.span + pos) * 576 + ((head / 8) & 1u) * 144;
        device const uchar *b = kv + key + block * 18;
        device const char4 *x = (device const char4 *)(queries + head * 256 + block * 32);
        short4 z = 0;
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            uchar4 q = uchar4(*(device const packed_uchar4 *)(b + 2 + 4 * i));
            short4 lo = short4(q & uchar4(15)) - short4(8);
            short4 hi = short4(q >> 4) - short4(8);
            z += lo * short4(x[i]) + hi * short4(x[i + 4]);
        }
        int dotval = int(z.x) + int(z.y) + int(z.z) + int(z.w);
        v = (float(dotval) * scale16(b)) * scales[head * 8 + block];
    }
    float total = 0;
    #pragma unroll
    for (ushort b = 0; b < 8; ++b) {
        total += simd_shuffle(v, ushort((lane & 24u) + b));
    }
    if (block == 0) scores[item] = valid ? total * 0.0625f : -INFINITY;
}

// Each SIMD group computes an independent 64-key softmax partition for
// one query head. Retain a maximum and mass for a stable final reduction.
kernel void pmoe_sparse_values(
    device const uchar *kv [[buffer(0)]],
    device const float *scores [[buffer(1)]],
    device float *partials [[buffer(2)]],
    constant SparseParams &p [[buffer(3)]],
    uint tid [[thread_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint sg = tid / 32, head = sg / p.parts, token = head / 16;
    uint first = (sg % p.parts) * 64;
    if (first >= p.visible[token]) return;
    uint n = min(64u, p.visible[token] - first);
    uint start = head * p.span + first;
    float a = scores[start + lane], b = scores[start + lane + 32];
    float peak = simd_max(max(a, b));
    float wa = precise::exp(a - peak), wb = precise::exp(b - peak);
    float mass = simd_sum(wa + wb);
    uint block = lane / 4, column = (lane & 3u) * 4;
    device const uchar *base = kv + (token * p.span + first) * 576
        + 288 + ((head / 8) & 1u) * 144 + block * 18;
    float4 low = 0, high = 0;
    for (uint j = 0; j < n; ++j) {
        float prob = simd_shuffle(j < 32 ? wa : wb, ushort(j & 31u));
        device const uchar *v = base + j * 576;
        uchar4 raw = uchar4(*(device const packed_uchar4 *)(v + 2 + column));
        float d = scale16(v);
        low  += prob * (d * (float4(raw & uchar4(15)) - 8.0f));
        high += prob * (d * (float4(raw >> 4) - 8.0f));
    }
    device float *dst = partials + sg * 260;
    device float4 *vec = (device float4 *)(dst + block * 32 + column);
    vec[0] = low;
    vec[4] = high;
    if (lane == 0) {
        dst[256] = peak;
        dst[257] = mass;
    }
}

kernel void pmoe_sparse_merge(
    device const float *partials [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant SparseParams &p [[buffer(2)]],
    uint tid [[thread_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    uint head = tid / 32, n = (p.visible[head / 16] + 63) / 64;
    device const float *base = partials + head * p.parts * 260;
    float peak = lane < n ? base[lane * 260 + 256] : -INFINITY;
    if (n > 32 && lane == 0) peak = max(peak, base[32 * 260 + 256]);
    peak = simd_max(peak);
    float mass = 0;
    float4 low = 0, high = 0;
    for (uint j = 0; j < n; ++j) {
        device const float *part = base + j * 260;
        float factor = precise::exp(part[256] - peak);
        mass += part[257] * factor;
        device const float4 *src = (device const float4 *)part;
        low  += src[lane] * factor;
        high += src[32 + lane] * factor;
    }
    device float4 *dst = (device float4 *)(out + head * 256);
    dst[lane] = low / mass;
    dst[32 + lane] = high / mass;
}

// One SIMD group covers all 128 components and all four query heads.
// Return an error scale as well as a score for exact cutoff refinement.
struct PoolParams { uint count[8], span; };
kernel void pmoe_pool_scores(
    device const uchar *keys [[buffer(0)]],
    device const float4 *queries [[buffer(1)]],
    device float2 *out [[buffer(2)]],
    constant PoolParams &p [[buffer(3)]],
    uint2 tid [[thread_position_in_grid]],
    ushort simdLane [[thread_index_in_simdgroup]])
{
    uint pool = tid.x / 32, t = tid.y, lane = uint(simdLane);
    uint dst = t * p.span + pool;
    if (pool >= p.count[t]) {
        if (lane == 0) out[dst] = float2(0);
        return;
    }
    float4 sum = 0, mag = 0;
    device const uchar *row = keys + pool * 72;
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        device const uchar *b = row + 18 * i;
        uint bits = word16(b);
        // Metal half arithmetic may flush subnormals on mobile devices.
        float scale = ((bits & 0x7c00u) == 0)
            ? float(bits & 1023u) * ((bits & 0x8000u) ? -0x1p-24f : 0x1p-24f)
            : scale16(b);
        int code = int((b[2 + (lane & 15u)] >> (lane >> 4u) * 4u) & 15u) - 8;
        float4 term = queries[t * 128 + 32 * i + lane] * (float(code) * scale);
        sum += term;
        mag += fabs(term);
    }
    sum = max(simd_sum(sum), float4(0));
    mag = simd_sum(mag);
    if (lane == 0) out[dst] = float2((sum.x + sum.y) + (sum.z + sum.w),
                                     (mag.x + mag.y) + (mag.z + mag.w));
}

// ---------- DFlash2 draft block (Q8_0 weights, one command per block) ----------
#pragma METAL fp math_mode(fast)
struct DraftParams { uint tokens, pos, ctx; };

inline void draft_attend(float4 q4, device const float *kp, device const float *vp,
                         uint lane, thread float &peak, thread float &mass, thread float4 &acc)
{
    float4 k4 = ((device const float4 *)kp)[lane];
    float dotv = fma(q4.x, k4.x, fma(q4.y, k4.y, fma(q4.z, k4.z, q4.w * k4.w)));
    float s = simd_sum(dotv) * 0.08838834764831845f;
    float np = max(peak, s);
    float corr = exp(peak - np);
    float w = exp(s - np);
    float4 v4 = ((device const float4 *)vp)[lane];
    mass = mass * corr + w;
    acc = fma(v4, w, acc * corr);
    peak = np;
}

kernel void draft_norm_quant(
    device const float *x [[buffer(0)]],
    device const float *gamma [[buffer(1)]],
    device float *normOut [[buffer(2)]],
    device char *qOut [[buffer(3)]],
    device float *dOut [[buffer(4)]],
    constant DraftParams &p [[buffer(5)]],
    uint tid [[thread_position_in_grid]],
    ushort simdLane [[thread_index_in_simdgroup]])
{
    uint t = tid / 32, lane = uint(simdLane);
    if (t >= p.tokens) return;
    device const float *xr = x + t * 2048;
    device float *nr = normOut + t * 2048;
    device char *qr = qOut + t * 2048;
    float sumSq = 0.0f;
    for (uint k = 0; k < 64; ++k) {
        float v = xr[k * 32 + lane];
        sumSq = fma(v, v, sumSq);
    }
    float inv = precise::rsqrt(simd_sum(sumSq) * (1.0f / 2048.0f) + 1e-6f);
    for (uint k = 0; k < 64; ++k) {
        uint idx = k * 32 + lane;
        float v = (xr[idx] * inv) * gamma[idx];
        nr[idx] = v;
        float maxAbs = simd_max(fabs(v));
        float d = float(half(maxAbs * (1.0f / 127.0f)));
        float invq = (maxAbs > 0.0f) ? (127.0f / maxAbs) : 0.0f;
        qr[idx] = char(clamp(int(round(v * invq)), -127, 127));
        if (lane == 0) dOut[t * 64 + k] = d;
    }
}

kernel void draft_conv_input(
    device const float *x [[buffer(0)]],
    device const float *coeff [[buffer(1)]],
    device const float *base [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant DraftParams &p [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    uint t = tid / 2048, j = tid % 2048;
    if (t >= p.tokens) return;
    uint g = j >> 4;
    float v = x[t * 2048 + j] * (base[j] + coeff[t * 512 + g]);
    if (t > 0) {
        v += x[(t - 1) * 2048 + j] * (base[2048 + j] + coeff[t * 512 + 128 + g]);
    }
    out[t * 2048 + j] = v;
}

kernel void draft_conv_residual(
    device float *h [[buffer(0)]],
    device const float *y [[buffer(1)]],
    device const float *coeff [[buffer(2)]],
    device const float *base [[buffer(3)]],
    constant DraftParams &p [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    uint t = tid / 2048, j = tid % 2048;
    if (t >= p.tokens) return;
    uint g = j >> 4;
    float v = y[t * 2048 + j] * (base[4096 + j] + coeff[t * 512 + 256 + g]);
    if (t > 0) {
        v += y[(t - 1) * 2048 + j] * (base[6144 + j] + coeff[t * 512 + 384 + g]);
    }
    h[t * 2048 + j] += v;
}

kernel void draft_norm_rope(
    device float *q [[buffer(0)]],
    device float *k [[buffer(1)]],
    device const float *gammaQ [[buffer(2)]],
    device const float *gammaK [[buffer(3)]],
    constant DraftParams &p [[buffer(4)]],
    uint tid [[thread_position_in_grid]],
    ushort simdLane [[thread_index_in_simdgroup]])
{
    uint sg = tid / 32, lane = uint(simdLane);
    if (sg >= p.tokens * 18) return;
    uint t = sg / 18, which = sg % 18;
    bool isQ = which < 16;
    uint head = isQ ? which : which - 16;
    device float *rows = (isQ ? q + t * 2048 : k + t * 256) + head * 128;
    device const float *gamma = isQ ? gammaQ : gammaK;
    float v0 = rows[lane], v1 = rows[32 + lane], v2 = rows[64 + lane], v3 = rows[96 + lane];
    float inv = precise::rsqrt(
        simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3) * (1.0f / 128.0f) + 1e-6f);
    v0 *= inv * gamma[lane];
    v1 *= inv * gamma[32 + lane];
    v2 *= inv * gamma[64 + lane];
    v3 *= inv * gamma[96 + lane];
    float pos = float(p.pos + t);
    float theta0 = pos * precise::pow(10000000.0f, -2.0f * float(lane) / 128.0f);
    float theta1 = pos * precise::pow(10000000.0f, -2.0f * float(lane + 32) / 128.0f);
    float s0 = precise::sin(theta0), c0 = precise::cos(theta0);
    float s1 = precise::sin(theta1), c1 = precise::cos(theta1);
    rows[lane] = v0 * c0 - v2 * s0;
    rows[64 + lane] = v0 * s0 + v2 * c0;
    rows[32 + lane] = v1 * c1 - v3 * s1;
    rows[96 + lane] = v1 * s1 + v3 * c1;
}

kernel void draft_attention(
    device const float *q [[buffer(0)]],
    device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]],
    device const float *ctx [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant DraftParams &p [[buffer(5)]],
    uint tid [[thread_position_in_grid]],
    ushort simdLane [[thread_index_in_simdgroup]])
{
    uint sg = tid / 32, lane = uint(simdLane);
    if (sg >= p.tokens * 16) return;
    uint token = sg / 16, head = sg % 16, kvh = head / 8;
    float4 q4 = ((device const float4 *)(q + token * 2048 + head * 128))[lane];
    float4 acc = 0.0f;
    float peak = -INFINITY, mass = 0.0f;
    // Sliding window: oldest context rows are evicted before noise tokens.
    uint skip = (p.ctx + token + 1 > 2048u) ? (p.ctx + token + 1 - 2048u) : 0u;
    for (uint i = skip; i < p.ctx; ++i) {
        draft_attend(q4, ctx + i * 512 + kvh * 128, ctx + i * 512 + 256 + kvh * 128,
                     lane, peak, mass, acc);
    }
    for (uint j = 0; j <= token; ++j) {
        draft_attend(q4, k + j * 256 + kvh * 128, v + j * 256 + kvh * 128,
                     lane, peak, mass, acc);
    }
    ((device float4 *)(out + token * 2048 + head * 128))[lane] = acc * (1.0f / mass);
}

kernel void draft_swiglu_quant(
    device const float *gateBuf [[buffer(0)]],
    device const float *upBuf [[buffer(1)]],
    device char *qOut [[buffer(2)]],
    device float *dOut [[buffer(3)]],
    constant DraftParams &p [[buffer(4)]],
    uint tid [[thread_position_in_grid]],
    ushort simdLane [[thread_index_in_simdgroup]])
{
    uint group = tid / 32, lane = uint(simdLane);
    if (group >= p.tokens * 192) return;
    uint token = group / 192, blk = group % 192;
    uint idx = blk * 32 + lane;
    float g = gateBuf[token * 6144 + idx];
    float u = upBuf[token * 6144 + idx];
    float val = (g / (1.0f + exp(-g))) * u;
    float maxAbs = simd_max(fabs(val));
    float d = float(half(maxAbs * (1.0f / 127.0f)));
    float inv = (maxAbs > 0.0f) ? (127.0f / maxAbs) : 0.0f;
    qOut[token * 6144 + idx] = char(clamp(int(round(val * inv)), -127, 127));
    if (lane == 0) dOut[token * 192 + blk] = d;
}
