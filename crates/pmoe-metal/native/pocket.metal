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
    uint tokens, rows, routedCount, downStride, hasShared, sharedOffset;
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
    uint qkvzOffset, baOffset, yOffset, stateOffset, histOffset, saveReplay, replayOffset;
};

inline int4 load_char4_u(device const uchar *p) {
    return int4(char4(*(device const packed_char4 *)p));
}

inline uint word16(device const uchar *b) {
    return uint(b[0]) | (uint(b[1]) << 8);
}

inline float scale16(device const uchar *b) {
    return float(as_type<half>(ushort(word16(b))));
}

inline float iq1m_scale(device const uchar *b) {
    uint bits = ((word16(b + 48) >> 12)      )
              | ((word16(b + 50) >> 12) <<  4)
              | ((word16(b + 52) >> 12) <<  8)
              | ((word16(b + 54) >> 12) << 12);
    return float(as_type<half>(ushort(bits)));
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

inline int dot_char4x2(int4 t0, int4 t1, int4 x0, int4 x1) {
    return t0.x * x0.x + t0.y * x0.y + t0.z * x0.z + t0.w * x0.w
         + t1.x * x1.x + t1.y * x1.y + t1.z * x1.z + t1.w * x1.w;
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
        device const char4 *xv = (device const char4 *)(activation + 32 * i + q_off);
        int4 x0 = int4(xv[0]), x1 = int4(xv[1]);
        device const uchar *b = base + 34 * i;
        int dp = dot_char4x2(load_char4_u(b + 2 + q_off), load_char4_u(b + 6 + q_off), x0, x1);
        total = fma(scale16(b) * scales[i], float(dp), total);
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
            device const char4 *xv = (device const char4 *)(activation + 32 * i + q_off);
            int4 x0 = int4(xv[0]), x1 = int4(xv[1]);
            float sc = scales[i];
            device const uchar *b0 = base0 + 34 * i;
            device const uchar *b1 = base1 + 34 * i;
            device const uchar *b2 = base2 + 34 * i;
            device const uchar *b3 = base3 + 34 * i;
            int d0 = dot_char4x2(load_char4_u(b0 + 2 + q_off), load_char4_u(b0 + 6 + q_off), x0, x1);
            int d1 = dot_char4x2(load_char4_u(b1 + 2 + q_off), load_char4_u(b1 + 6 + q_off), x0, x1);
            int d2 = dot_char4x2(load_char4_u(b2 + 2 + q_off), load_char4_u(b2 + 6 + q_off), x0, x1);
            int d3 = dot_char4x2(load_char4_u(b3 + 2 + q_off), load_char4_u(b3 + 6 + q_off), x0, x1);
            total.x = fma(scale16(b0) * sc, float(d0), total.x);
            total.y = fma(scale16(b1) * sc, float(d1), total.y);
            total.z = fma(scale16(b2) * sc, float(d2), total.z);
            total.w = fma(scale16(b3) * sc, float(d3), total.w);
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
        device const char4 *xv = (device const char4 *)(activation + 32 * i + q_off);
        int4 x0 = int4(xv[0]), x1 = int4(xv[1]);
        float sc = scales[i];
        device const uchar *b0 = base0 + 34 * i;
        int d0 = dot_char4x2(load_char4_u(b0 + 2 + q_off), load_char4_u(b0 + 6 + q_off), x0, x1);
        total.x = fma(scale16(b0) * sc, float(d0), total.x);
        if (has1) {
            device const uchar *b1 = base1 + 34 * i;
            int d1 = dot_char4x2(load_char4_u(b1 + 2 + q_off), load_char4_u(b1 + 6 + q_off), x0, x1);
            total.y = fma(scale16(b1) * sc, float(d1), total.y);
        }
        if (has2) {
            device const uchar *b2 = base2 + 34 * i;
            int d2 = dot_char4x2(load_char4_u(b2 + 2 + q_off), load_char4_u(b2 + 6 + q_off), x0, x1);
            total.z = fma(scale16(b2) * sc, float(d2), total.z);
        }
    }
    total = simd_sum(total);
    if (lane == 0) {
        out[row0] = total.x;
        if (has1) out[row0 + 1] = total.y;
        if (has2) out[row0 + 2] = total.z;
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
    uint row = tid / 32, lane = uint(simdLane);
    if (row >= p.rows) return;
    device const uchar *base = weights + p.offset + row * p.stride;
    float4 total = 0.0f;
    uint blocks = p.cols / 32;
    uint b_off = lane >> 2;
    uint q_off = (lane & 3) * 8;
    for (uint i = b_off; i < blocks; i += 8) {
        device const uchar *b = base + 34 * i;
        int4 w0 = load_char4_u(b + 2 + q_off);
        int4 w1 = load_char4_u(b + 6 + q_off);
        float d = scale16(b);
        device const char *xbase = activation + 32 * i + q_off;
        for (uint t = 0; t < p.tokens; ++t) {
            device const char4 *xv = (device const char4 *)(xbase + t * p.qStep);
            int dp = dot_char4x2(w0, w1, int4(xv[0]), int4(xv[1]));
            total[t] = fma(d * scales[t * p.dStep + i], float(dp), total[t]);
        }
    }
    total = simd_sum(total);
    if (lane == 0) {
        for (uint t = 0; t < p.tokens; ++t) out[t * p.oStep + row] = total[t];
    }
}

// ---------- Q4_K and Q5_K ----------
// Four lanes own each group of 32 values. A lane loads two adjacent
// four-byte vectors and only its own scale/min pair, instead of unpacking
// all eight scales and minima for eight independent strided loads.
template<bool five>
inline void k_lane(device const uchar *b, uint lane, thread int4 &w0, thread int4 &w1,
                   thread int &scale, thread int &bias) {
    uint g = lane >> 2;
    uint col = (lane & 3) * 8;
    device const uchar *s = b + 4;
    uint lo = uint(s[g & 3]);
    uint hi = uint(s[4 + (g & 3)]);
    uint ext = uint(s[8 + (g & 3)]);
    scale = int(g < 4 ? lo & 63u : (ext & 15u) | ((lo >> 6) << 4));
    bias = int(g < 4 ? hi & 63u : (ext >> 4) | ((hi >> 6) << 4));
    device const uchar4 *v = (device const uchar4 *)(b + (five ? 48 : 16) + 32 * (g >> 1) + col);
    uint shift = 4 * (g & 1);
    w0 = int4((uint4(v[0]) >> shift) & 15u);
    w1 = int4((uint4(v[1]) >> shift) & 15u);
    if (five) {
        device const uchar4 *h = (device const uchar4 *)(b + 16 + col);
        w0 |= int4(((uint4(h[0]) >> g) & 1u) << 4);
        w1 |= int4(((uint4(h[1]) >> g) & 1u) << 4);
    }
}
inline int sum8(int4 x, int4 y) {
    int4 z = x + y;
    return (z.x + z.y) + (z.z + z.w);
}
template<bool five>
inline float k_row_lane(device const uchar *b, uint lane, int4 x0, int4 x1, int sum, float sc) {
    int4 w0, w1;
    int scale, bias;
    k_lane<five>(b, lane, w0, w1, scale, bias);
    int a = dot_char4x2(w0, w1, x0, x1) * scale;
    int m = sum * bias;
    return fma(scale16(b) * sc, float(a), -(scale16(b + 2) * sc) * float(m));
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
            device const char4 *x = (device const char4 *)(activation + i * 256 + 8 * lane);
            int4 x0 = int4(x[0]), x1 = int4(x[1]);
            int sum = sum8(x0, x1);
            float sc = scales[i];
            device const uchar *b = base + i * (five ? 176 : 144);
            total.x += k_row_lane<five>(b, lane, x0, x1, sum, sc);
            total.y += k_row_lane<five>(b + p.stride, lane, x0, x1, sum, sc);
            total.z += k_row_lane<five>(b + 2 * p.stride, lane, x0, x1, sum, sc);
            total.w += k_row_lane<five>(b + 3 * p.stride, lane, x0, x1, sum, sc);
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
        device const char4 *x = (device const char4 *)(activation + i * 256 + 8 * lane);
        int4 x0 = int4(x[0]), x1 = int4(x[1]);
        int sum = sum8(x0, x1);
        float sc = scales[i];
        device const uchar *b = base + i * (five ? 176 : 144);
        for (uint r = 0; r < 4; ++r) {
            if (first + r < p.rows)
                total[r] += k_row_lane<five>(b + r * p.stride, lane, x0, x1, sum, sc);
        }
    }
    total = simd_sum(total);
    if (lane == 0) {
        for (uint r = 0; r < 4 && first + r < p.rows; ++r) out[first + r] = total[r];
    }
}

template<bool five>
inline void k_group(device const uchar *weights, device const char *activation,
                    device const float *scales, device float *out, constant Params &p,
                    uint tid, uint lane) {
    uint row = tid >> 5;
    if (row >= p.rows) return;
    device const uchar *base = weights + p.offset + row * p.stride;
    float4 total = 0;
    uint blocks = p.cols / 256;
    for (uint i = 0; i < blocks; ++i) {
        device const uchar *b = base + i * (five ? 176 : 144);
        int4 w0, w1;
        int scale, bias;
        k_lane<five>(b, lane, w0, w1, scale, bias);
        int4 a = 0, m = 0;
        for (uint t = 0; t < p.tokens; ++t) {
            device const char4 *x = (device const char4 *)(activation + t * p.qStep + i * 256 + 8 * lane);
            int4 x0 = int4(x[0]), x1 = int4(x[1]);
            a[t] = dot_char4x2(w0, w1, x0, x1) * scale;
            m[t] = sum8(x0, x1) * bias;
        }
        float4 sc = (p.tokens == 1) ? float4(scales[i]) : read4_d(scales + i, p);
        // Match the exact per-lane accumulation order of k_single for draft verification.
        total += fma(scale16(b) * sc, float4(a), -(scale16(b + 2) * sc) * float4(m));
    }
    total = simd_sum(total);
    if (lane == 0) {
        for (uint t = 0; t < p.tokens; ++t) out[t * p.oStep + row] = total[t];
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

// ---------- IQ1_M (kind == 29) ----------

inline int iq1m_lane(device const uchar *b, constant char *table, uint lane,
                     int4 x0, int4 x1, int sumx) {
    uint high = uint(b[32 + (lane >> 1)]) >> (4 * (lane & 1));
    uint code = 1792 + (high & 7) * 256 + uint(b[lane]);
    int delta = (high & 8) ? -1 : 1;
    uint group = (word16(b + 48 + 2 * (lane >> 3)) >> (3 * ((lane >> 1) & 3))) & 7;
    constant char4 *tv = (constant char4 *)(table + code * 8);
    int dp = dot_char4x2(int4(tv[0]), int4(tv[1]), x0, x1);
    return ((dp << 3) + delta * sumx) * int(1 + 2 * group);
}

kernel void pmoe_iq1m_1(
    device const uchar *weights [[buffer(0)]],
    device const char *activation [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant char *table [[buffer(4)]],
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
    float4 total = 0.0f;
    uint blocks = p.cols / 256;
    if (row0 + 3 < p.rows) {
        for (uint i = 0; i < blocks; ++i) {
            device const char4 *xv = (device const char4 *)(activation + 256 * i + lane * 8);
            int4 x0 = int4(xv[0]), x1 = int4(xv[1]);
            int sumx = sum8(x0, x1);
            float sc = scales[i] * 0.125f;
            device const uchar *b0 = base0 + i * 56;
            device const uchar *b1 = base1 + i * 56;
            device const uchar *b2 = base2 + i * 56;
            device const uchar *b3 = base3 + i * 56;
            total.x = fma(iq1m_scale(b0) * sc, float(iq1m_lane(b0, table, lane, x0, x1, sumx)), total.x);
            total.y = fma(iq1m_scale(b1) * sc, float(iq1m_lane(b1, table, lane, x0, x1, sumx)), total.y);
            total.z = fma(iq1m_scale(b2) * sc, float(iq1m_lane(b2, table, lane, x0, x1, sumx)), total.z);
            total.w = fma(iq1m_scale(b3) * sc, float(iq1m_lane(b3, table, lane, x0, x1, sumx)), total.w);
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
        int4 x0 = int4(xv[0]), x1 = int4(xv[1]);
        int sumx = sum8(x0, x1);
        float sc = scales[i] * 0.125f;
        device const uchar *b0 = base0 + i * 56;
        total.x = fma(iq1m_scale(b0) * sc, float(iq1m_lane(b0, table, lane, x0, x1, sumx)), total.x);
        if (has1) {
            device const uchar *b1 = base1 + i * 56;
            total.y = fma(iq1m_scale(b1) * sc, float(iq1m_lane(b1, table, lane, x0, x1, sumx)), total.y);
        }
        if (has2) {
            device const uchar *b2 = base2 + i * 56;
            total.z = fma(iq1m_scale(b2) * sc, float(iq1m_lane(b2, table, lane, x0, x1, sumx)), total.z);
        }
    }
    total = simd_sum(total);
    if (lane == 0) {
        out[row0] = total.x;
        if (has1) out[row0 + 1] = total.y;
        if (has2) out[row0 + 2] = total.z;
    }
}

kernel void pmoe_iq1m_n(
    device const uchar *weights [[buffer(0)]],
    device const char *activation [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant char *table [[buffer(4)]],
    constant Params &p [[buffer(5)]],
    uint tid [[thread_position_in_grid]],
    ushort simdLane [[thread_index_in_simdgroup]])
{
    uint row = tid / 32, lane = uint(simdLane);
    if (row >= p.rows) return;
    device const uchar *base = weights + p.offset + row * p.stride;
    float4 total = 0.0f;
    uint blocks = p.cols / 256;
    for (uint i = 0; i < blocks; ++i) {
        device const uchar *b = base + i * 56;
        uint high = uint(b[32 + (lane >> 1)]) >> (4 * (lane & 1));
        uint code = 1792 + (high & 7) * 256 + uint(b[lane]);
        int delta = (high & 8) ? -1 : 1;
        int mult = int(1 + 2 * ((word16(b + 48 + 2 * (lane >> 3)) >> (3 * ((lane >> 1) & 3))) & 7));
        constant char4 *tv = (constant char4 *)(table + code * 8);
        int4 t0 = int4(tv[0]), t1 = int4(tv[1]);
        int4 z = 0;
        device const char *xbase = activation + 256 * i + lane * 8;
        for (uint t = 0; t < p.tokens; ++t) {
            device const char4 *xv = (device const char4 *)(xbase + t * p.qStep);
            int4 x0 = int4(xv[0]), x1 = int4(xv[1]);
            z[t] = ((dot_char4x2(t0, t1, x0, x1) << 3) + delta * sum8(x0, x1)) * mult;
        }
        float4 sc = iq1m_scale(b) * 0.125f * ((p.tokens == 1) ? float4(scales[i]) : read4_d(scales + i, p));
        total = fma(sc, float4(z), total);
    }
    total = simd_sum(total);
    if (lane == 0) {
        for (uint t = 0; t < p.tokens; ++t) out[t * p.oStep + row] = total[t];
    }
}

// ---------- IQ1_S (kind == 19) ----------

inline int iq1s_lane(device const uchar *b, constant char *table, uint lane,
                     int4 x0, int4 x1, int sumx) {
    uint h = word16(b + 34 + 2 * (lane >> 2));
    uint page = (h >> (3 * (lane & 3))) & 7;
    uint index = 1792 + 256 * page + uint(b[2 + lane]);
    constant char4 *tv = (constant char4 *)(table + 8 * index);
    int delta = (h & 0x8000) ? -1 : 1;
    int mult = int(1 + 2 * ((h >> 12) & 7));
    int dp = dot_char4x2(int4(tv[0]), int4(tv[1]), x0, x1);
    return ((dp << 3) + delta * sumx) * mult;
}

kernel void pmoe_iq1s_1(
    device const uchar *weights [[buffer(0)]],
    device const char *activation [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant char *table [[buffer(4)]],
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
    float4 total = 0.0f;
    uint blocks = p.cols / 256;
    if (row0 + 3 < p.rows) {
        for (uint i = 0; i < blocks; ++i) {
            device const char4 *xv = (device const char4 *)(activation + 256 * i + lane * 8);
            int4 x0 = int4(xv[0]), x1 = int4(xv[1]);
            int sumx = sum8(x0, x1);
            float sc = scales[i] * 0.125f;
            device const uchar *b0 = base0 + i * 50;
            device const uchar *b1 = base1 + i * 50;
            device const uchar *b2 = base2 + i * 50;
            device const uchar *b3 = base3 + i * 50;
            total.x = fma(scale16(b0) * sc, float(iq1s_lane(b0, table, lane, x0, x1, sumx)), total.x);
            total.y = fma(scale16(b1) * sc, float(iq1s_lane(b1, table, lane, x0, x1, sumx)), total.y);
            total.z = fma(scale16(b2) * sc, float(iq1s_lane(b2, table, lane, x0, x1, sumx)), total.z);
            total.w = fma(scale16(b3) * sc, float(iq1s_lane(b3, table, lane, x0, x1, sumx)), total.w);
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
        int4 x0 = int4(xv[0]), x1 = int4(xv[1]);
        int sumx = sum8(x0, x1);
        float sc = scales[i] * 0.125f;
        device const uchar *b0 = base0 + i * 50;
        total.x = fma(scale16(b0) * sc, float(iq1s_lane(b0, table, lane, x0, x1, sumx)), total.x);
        if (has1) {
            device const uchar *b1 = base1 + i * 50;
            total.y = fma(scale16(b1) * sc, float(iq1s_lane(b1, table, lane, x0, x1, sumx)), total.y);
        }
        if (has2) {
            device const uchar *b2 = base2 + i * 50;
            total.z = fma(scale16(b2) * sc, float(iq1s_lane(b2, table, lane, x0, x1, sumx)), total.z);
        }
    }
    total = simd_sum(total);
    if (lane == 0) {
        out[row0] = total.x;
        if (has1) out[row0 + 1] = total.y;
        if (has2) out[row0 + 2] = total.z;
    }
}

kernel void pmoe_iq1s_n(
    device const uchar *weights [[buffer(0)]],
    device const char *activation [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant char *table [[buffer(4)]],
    constant Params &p [[buffer(5)]],
    uint tid [[thread_position_in_grid]],
    ushort simdLane [[thread_index_in_simdgroup]])
{
    uint row = tid / 32, lane = uint(simdLane);
    if (row >= p.rows) return;
    device const uchar *base = weights + p.offset + row * p.stride;
    float4 total = 0.0f;
    uint blocks = p.cols / 256;
    for (uint i = 0; i < blocks; ++i) {
        device const uchar *b = base + i * 50;
        uint h = word16(b + 34 + 2 * (lane >> 2));
        uint page = (h >> (3 * (lane & 3))) & 7;
        uint index = 1792 + 256 * page + uint(b[2 + lane]);
        constant char4 *tv = (constant char4 *)(table + 8 * index);
        int4 t0 = int4(tv[0]), t1 = int4(tv[1]);
        int delta = (h & 0x8000) ? -1 : 1;
        int mult = int(1 + 2 * ((h >> 12) & 7));
        int4 z = 0;
        device const char *xbase = activation + 256 * i + lane * 8;
        for (uint t = 0; t < p.tokens; ++t) {
            device const char4 *xv = (device const char4 *)(xbase + t * p.qStep);
            int4 x0 = int4(xv[0]), x1 = int4(xv[1]);
            z[t] = ((dot_char4x2(t0, t1, x0, x1) << 3) + delta * sum8(x0, x1)) * mult;
        }
        float4 sc = scale16(b) * 0.125f * ((p.tokens == 1) ? float4(scales[i]) : read4_d(scales + i, p));
        total = fma(sc, float4(z), total);
    }
    total = simd_sum(total);
    if (lane == 0) {
        for (uint t = 0; t < p.tokens; ++t) out[t * p.oStep + row] = total[t];
    }
}

// ---------- IQ2_XXS (kind == 16) ----------

inline void iq2xxs_weights(device const uchar *b, constant char *table, uint lane,
                           thread int4 &t0, thread int4 &t1, thread int &mult) {
    device const uchar *part = b + 2 + 8 * (lane >> 2);
    uint bits = word16(part + 4) | (word16(part + 6) << 16);
    uint mask = (bits >> (7 * (lane & 3))) & 127;
    mask |= (popcount(mask) & 1) << 7;
    mult = int(1 + 2 * (bits >> 28));
    uint code = part[lane & 3];
    constant char4 *tv = (constant char4 *)(table + code * 8);
    int4 r0 = int4(tv[0]), r1 = int4(tv[1]);
    t0 = select(r0, -r0, bool4((mask & 1) != 0, (mask & 2) != 0, (mask & 4) != 0, (mask & 8) != 0));
    t1 = select(r1, -r1, bool4((mask & 16) != 0, (mask & 32) != 0, (mask & 64) != 0, (mask & 128) != 0));
}

kernel void pmoe_iq2xxs_1(
    device const uchar *weights [[buffer(0)]],
    device const char *activation [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant char *table [[buffer(4)]],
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
    float4 total = 0.0f;
    uint blocks = p.cols / 256;
    if (row0 + 3 < p.rows) {
        for (uint i = 0; i < blocks; ++i) {
            device const char4 *xv = (device const char4 *)(activation + 256 * i + lane * 8);
            int4 x0 = int4(xv[0]), x1 = int4(xv[1]);
            float sc = scales[i] * 0.125f;
            int4 t0, t1; int mult;
            device const uchar *b0 = base0 + i * 66;
            iq2xxs_weights(b0, table, lane, t0, t1, mult);
            total.x = fma(scale16(b0) * sc, float(dot_char4x2(t0, t1, x0, x1) * mult), total.x);
            device const uchar *b1 = base1 + i * 66;
            iq2xxs_weights(b1, table, lane, t0, t1, mult);
            total.y = fma(scale16(b1) * sc, float(dot_char4x2(t0, t1, x0, x1) * mult), total.y);
            device const uchar *b2 = base2 + i * 66;
            iq2xxs_weights(b2, table, lane, t0, t1, mult);
            total.z = fma(scale16(b2) * sc, float(dot_char4x2(t0, t1, x0, x1) * mult), total.z);
            device const uchar *b3 = base3 + i * 66;
            iq2xxs_weights(b3, table, lane, t0, t1, mult);
            total.w = fma(scale16(b3) * sc, float(dot_char4x2(t0, t1, x0, x1) * mult), total.w);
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
        int4 x0 = int4(xv[0]), x1 = int4(xv[1]);
        float sc = scales[i] * 0.125f;
        int4 t0, t1; int mult;
        device const uchar *b0 = base0 + i * 66;
        iq2xxs_weights(b0, table, lane, t0, t1, mult);
        total.x = fma(scale16(b0) * sc, float(dot_char4x2(t0, t1, x0, x1) * mult), total.x);
        if (has1) {
            device const uchar *b1 = base1 + i * 66;
            iq2xxs_weights(b1, table, lane, t0, t1, mult);
            total.y = fma(scale16(b1) * sc, float(dot_char4x2(t0, t1, x0, x1) * mult), total.y);
        }
        if (has2) {
            device const uchar *b2 = base2 + i * 66;
            iq2xxs_weights(b2, table, lane, t0, t1, mult);
            total.z = fma(scale16(b2) * sc, float(dot_char4x2(t0, t1, x0, x1) * mult), total.z);
        }
    }
    total = simd_sum(total);
    if (lane == 0) {
        out[row0] = total.x;
        if (has1) out[row0 + 1] = total.y;
        if (has2) out[row0 + 2] = total.z;
    }
}

kernel void pmoe_iq2xxs_n(
    device const uchar *weights [[buffer(0)]],
    device const char *activation [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant char *table [[buffer(4)]],
    constant Params &p [[buffer(5)]],
    uint tid [[thread_position_in_grid]],
    ushort simdLane [[thread_index_in_simdgroup]])
{
    uint row = tid / 32, lane = uint(simdLane);
    if (row >= p.rows) return;
    device const uchar *base = weights + p.offset + row * p.stride;
    float4 total = 0.0f;
    uint blocks = p.cols / 256;
    for (uint i = 0; i < blocks; ++i) {
        device const uchar *b = base + i * 66;
        int4 t0, t1; int mult;
        iq2xxs_weights(b, table, lane, t0, t1, mult);
        int4 z = 0;
        device const char *xbase = activation + 256 * i + lane * 8;
        for (uint t = 0; t < p.tokens; ++t) {
            device const char4 *xv = (device const char4 *)(xbase + t * p.qStep);
            z[t] = dot_char4x2(t0, t1, int4(xv[0]), int4(xv[1])) * mult;
        }
        float4 sc = scale16(b) * 0.125f * ((p.tokens == 1) ? float4(scales[i]) : read4_d(scales + i, p));
        total = fma(sc, float4(z), total);
    }
    total = simd_sum(total);
    if (lane == 0) {
        for (uint t = 0; t < p.tokens; ++t) out[t * p.oStep + row] = total[t];
    }
}

// ---------- IQ2_XS (kind == 17) ----------

inline void iq2xs_weights(device const uchar *b, constant char *table, uint lane,
                          thread int4 &t0, thread int4 &t1, thread int &mult) {
    uint data = word16(b + 2 + 2 * lane);
    uint code = 256 + (data & 511);
    uint mask = data >> 9;
    mask |= (popcount(mask) & 1) << 7;
    uint group = (uint(b[66 + (lane >> 2)]) >> (4 * ((lane >> 1) & 1))) & 15;
    constant char4 *tv = (constant char4 *)(table + code * 8);
    int4 r0 = int4(tv[0]), r1 = int4(tv[1]);
    t0 = select(r0, -r0, bool4((mask & 1) != 0, (mask & 2) != 0, (mask & 4) != 0, (mask & 8) != 0));
    t1 = select(r1, -r1, bool4((mask & 16) != 0, (mask & 32) != 0, (mask & 64) != 0, (mask & 128) != 0));
    mult = int(1 + 2 * group);
}

kernel void pmoe_iq2xs_1(
    device const uchar *weights [[buffer(0)]],
    device const char *activation [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant char *table [[buffer(4)]],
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
    float4 total = 0.0f;
    uint blocks = p.cols / 256;
    if (row0 + 3 < p.rows) {
        for (uint i = 0; i < blocks; ++i) {
            device const char4 *xv = (device const char4 *)(activation + 256 * i + lane * 8);
            int4 x0 = int4(xv[0]), x1 = int4(xv[1]);
            float sc = scales[i] * 0.125f;
            int4 t0, t1; int mult;
            device const uchar *b0 = base0 + i * 74;
            iq2xs_weights(b0, table, lane, t0, t1, mult);
            total.x = fma(scale16(b0) * sc, float(dot_char4x2(t0, t1, x0, x1) * mult), total.x);
            device const uchar *b1 = base1 + i * 74;
            iq2xs_weights(b1, table, lane, t0, t1, mult);
            total.y = fma(scale16(b1) * sc, float(dot_char4x2(t0, t1, x0, x1) * mult), total.y);
            device const uchar *b2 = base2 + i * 74;
            iq2xs_weights(b2, table, lane, t0, t1, mult);
            total.z = fma(scale16(b2) * sc, float(dot_char4x2(t0, t1, x0, x1) * mult), total.z);
            device const uchar *b3 = base3 + i * 74;
            iq2xs_weights(b3, table, lane, t0, t1, mult);
            total.w = fma(scale16(b3) * sc, float(dot_char4x2(t0, t1, x0, x1) * mult), total.w);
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
        int4 x0 = int4(xv[0]), x1 = int4(xv[1]);
        float sc = scales[i] * 0.125f;
        int4 t0, t1; int mult;
        device const uchar *b0 = base0 + i * 74;
        iq2xs_weights(b0, table, lane, t0, t1, mult);
        total.x = fma(scale16(b0) * sc, float(dot_char4x2(t0, t1, x0, x1) * mult), total.x);
        if (has1) {
            device const uchar *b1 = base1 + i * 74;
            iq2xs_weights(b1, table, lane, t0, t1, mult);
            total.y = fma(scale16(b1) * sc, float(dot_char4x2(t0, t1, x0, x1) * mult), total.y);
        }
        if (has2) {
            device const uchar *b2 = base2 + i * 74;
            iq2xs_weights(b2, table, lane, t0, t1, mult);
            total.z = fma(scale16(b2) * sc, float(dot_char4x2(t0, t1, x0, x1) * mult), total.z);
        }
    }
    total = simd_sum(total);
    if (lane == 0) {
        out[row0] = total.x;
        if (has1) out[row0 + 1] = total.y;
        if (has2) out[row0 + 2] = total.z;
    }
}

kernel void pmoe_iq2xs_n(
    device const uchar *weights [[buffer(0)]],
    device const char *activation [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant char *table [[buffer(4)]],
    constant Params &p [[buffer(5)]],
    uint tid [[thread_position_in_grid]],
    ushort simdLane [[thread_index_in_simdgroup]])
{
    uint row = tid / 32, lane = uint(simdLane);
    if (row >= p.rows) return;
    device const uchar *base = weights + p.offset + row * p.stride;
    float4 total = 0.0f;
    uint blocks = p.cols / 256;
    for (uint i = 0; i < blocks; ++i) {
        device const uchar *b = base + i * 74;
        int4 t0, t1; int mult;
        iq2xs_weights(b, table, lane, t0, t1, mult);
        int4 z = 0;
        device const char *xbase = activation + 256 * i + lane * 8;
        for (uint t = 0; t < p.tokens; ++t) {
            device const char4 *xv = (device const char4 *)(xbase + t * p.qStep);
            z[t] = dot_char4x2(t0, t1, int4(xv[0]), int4(xv[1])) * mult;
        }
        float4 sc = scale16(b) * 0.125f * ((p.tokens == 1) ? float4(scales[i]) : read4_d(scales + i, p));
        total = fma(sc, float4(z), total);
    }
    total = simd_sum(total);
    if (lane == 0) {
        for (uint t = 0; t < p.tokens; ++t) out[t * p.oStep + row] = total[t];
    }
}

// ---------- IQ2_S (kind == 22) ----------

inline void iq2s_weights(device const uchar *b, constant char *table, uint lane,
                         thread int4 &t0, thread int4 &t1, thread int &mult) {
    uint hi = (uint(b[66 + (lane >> 2)]) >> (2 * (lane & 3))) & 3;
    uint code = 768 + hi * 256 + uint(b[2 + lane]);
    uint mask = b[34 + lane];
    uint group = (uint(b[74 + (lane >> 2)]) >> (4 * ((lane >> 1) & 1))) & 15;
    constant char4 *tv = (constant char4 *)(table + code * 8);
    int4 r0 = int4(tv[0]), r1 = int4(tv[1]);
    t0 = select(r0, -r0, bool4((mask & 1) != 0, (mask & 2) != 0, (mask & 4) != 0, (mask & 8) != 0));
    t1 = select(r1, -r1, bool4((mask & 16) != 0, (mask & 32) != 0, (mask & 64) != 0, (mask & 128) != 0));
    mult = int(1 + 2 * group);
}

kernel void pmoe_iq2s_1(
    device const uchar *weights [[buffer(0)]],
    device const char *activation [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant char *table [[buffer(4)]],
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
    float4 total = 0.0f;
    uint blocks = p.cols / 256;
    if (row0 + 3 < p.rows) {
        for (uint i = 0; i < blocks; ++i) {
            device const char4 *xv = (device const char4 *)(activation + 256 * i + lane * 8);
            int4 x0 = int4(xv[0]), x1 = int4(xv[1]);
            float sc = scales[i] * 0.125f;
            int4 t0, t1; int mult;
            device const uchar *b0 = base0 + i * 82;
            iq2s_weights(b0, table, lane, t0, t1, mult);
            total.x = fma(scale16(b0) * sc, float(dot_char4x2(t0, t1, x0, x1) * mult), total.x);
            device const uchar *b1 = base1 + i * 82;
            iq2s_weights(b1, table, lane, t0, t1, mult);
            total.y = fma(scale16(b1) * sc, float(dot_char4x2(t0, t1, x0, x1) * mult), total.y);
            device const uchar *b2 = base2 + i * 82;
            iq2s_weights(b2, table, lane, t0, t1, mult);
            total.z = fma(scale16(b2) * sc, float(dot_char4x2(t0, t1, x0, x1) * mult), total.z);
            device const uchar *b3 = base3 + i * 82;
            iq2s_weights(b3, table, lane, t0, t1, mult);
            total.w = fma(scale16(b3) * sc, float(dot_char4x2(t0, t1, x0, x1) * mult), total.w);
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
        int4 x0 = int4(xv[0]), x1 = int4(xv[1]);
        float sc = scales[i] * 0.125f;
        int4 t0, t1; int mult;
        device const uchar *b0 = base0 + i * 82;
        iq2s_weights(b0, table, lane, t0, t1, mult);
        total.x = fma(scale16(b0) * sc, float(dot_char4x2(t0, t1, x0, x1) * mult), total.x);
        if (has1) {
            device const uchar *b1 = base1 + i * 82;
            iq2s_weights(b1, table, lane, t0, t1, mult);
            total.y = fma(scale16(b1) * sc, float(dot_char4x2(t0, t1, x0, x1) * mult), total.y);
        }
        if (has2) {
            device const uchar *b2 = base2 + i * 82;
            iq2s_weights(b2, table, lane, t0, t1, mult);
            total.z = fma(scale16(b2) * sc, float(dot_char4x2(t0, t1, x0, x1) * mult), total.z);
        }
    }
    total = simd_sum(total);
    if (lane == 0) {
        out[row0] = total.x;
        if (has1) out[row0 + 1] = total.y;
        if (has2) out[row0 + 2] = total.z;
    }
}

kernel void pmoe_iq2s_n(
    device const uchar *weights [[buffer(0)]],
    device const char *activation [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant char *table [[buffer(4)]],
    constant Params &p [[buffer(5)]],
    uint tid [[thread_position_in_grid]],
    ushort simdLane [[thread_index_in_simdgroup]])
{
    uint row = tid / 32, lane = uint(simdLane);
    if (row >= p.rows) return;
    device const uchar *base = weights + p.offset + row * p.stride;
    float4 total = 0.0f;
    uint blocks = p.cols / 256;
    for (uint i = 0; i < blocks; ++i) {
        device const uchar *b = base + i * 82;
        int4 t0, t1; int mult;
        iq2s_weights(b, table, lane, t0, t1, mult);
        int4 z = 0;
        device const char *xbase = activation + 256 * i + lane * 8;
        for (uint t = 0; t < p.tokens; ++t) {
            device const char4 *xv = (device const char4 *)(xbase + t * p.qStep);
            z[t] = dot_char4x2(t0, t1, int4(xv[0]), int4(xv[1])) * mult;
        }
        float4 sc = scale16(b) * 0.125f * ((p.tokens == 1) ? float4(scales[i]) : read4_d(scales + i, p));
        total = fma(sc, float4(z), total);
    }
    total = simd_sum(total);
    if (lane == 0) {
        for (uint t = 0; t < p.tokens; ++t) out[t * p.oStep + row] = total[t];
    }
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
    uint kind, rows, cols, stride, offset, upOffset, blockBytes;
};
kernel void pmoe_routed(
    device const ExpertRun *runs [[buffer(0)]],
    device const char *activation [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant char *table [[buffer(4)]],
    constant RoutedParams &p [[buffer(5)]],
    device float *up [[buffer(6)]],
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
        int4 w0, w1;
        int mult;
        if (p.kind == 16) iq2xxs_weights(b, table, lane, w0, w1, mult);
        else if (p.kind == 17) iq2xs_weights(b, table, lane, w0, w1, mult);
        else if (p.kind == 22) iq2s_weights(b, table, lane, w0, w1, mult);
        float scale = (p.kind == 29 ? iq1m_scale(b) : scale16(b)) * 0.125f;
        for (uint t = 0; t < count; ++t) {
            device const char4 *x = (device const char4 *)(activation + (first+t)*p.cols + i*256 + 8*lane);
            int4 x0 = int4(x[0]), x1 = int4(x[1]);
            int z = p.kind == 29 ? iq1m_lane(b, table, lane, x0, x1, sum8(x0,x1))
                  : p.kind == 19 ? iq1s_lane(b, table, lane, x0, x1, sum8(x0,x1))
                                 : dot_char4x2(w0,w1,x0,x1) * mult;
            total[t] = fma(scale * scales[(first+t)*64 + i], float(z), total[t]);
        }
    }
    total = simd_sum(total);
    if (lane == 0) {
        for (uint t = 0; t < count; ++t) {
            uint idx = (first+t)*p.rows + row;
            if (isUp) up[idx] = total[t];
            else out[idx] = total[t];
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
    device const uint *taskTokens [[buffer(1)]],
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
    for (uint i = 0; i < p.routedCount; ++i) {
        if (taskTokens[i] == t) {
            acc = fma(taskWeights[i], downBuf[i * p.downStride + r], acc);
        }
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

// ---------- Fused DeltaNet recurrent step ----------
// paramsBuf layout: [0..32) a, [32..64) dt, [64..192) gamma, [192..32960) conv (4*8192).

kernel void pmoe_delta_conv_norm(
    device float *qkvzBuf [[buffer(0)]],
    device float *stateBuf [[buffer(1)]],
    device const float *paramsBuf [[buffer(2)]],
    device float *replayQkv [[buffer(3)]],
    constant DeltaStepParams &p [[buffer(4)]],
    uint tid [[thread_position_in_grid]],
    ushort simdLane [[thread_index_in_simdgroup]])
{
    uint sg = tid / 32;
    uint lane = uint(simdLane);
    if (sg >= 64) return;
    uint base = sg * 128;
    device float *qkv = qkvzBuf + p.qkvzOffset;
    device float *hist = stateBuf + p.histOffset;
    device const float *convW = paramsBuf + 192;
    float v[4];
    for (uint k = 0; k < 4; ++k) {
        uint i = base + k * 32 + lane;
        float raw = qkv[i];
        if (p.saveReplay) {
            replayQkv[p.replayOffset + i] = raw;
        }
        float h0 = hist[i];
        float h1 = hist[8192 + i];
        float h2 = hist[16384 + i];
        float acc = h0 * convW[4 * i + 0]
                  + h1 * convW[4 * i + 1]
                  + h2 * convW[4 * i + 2]
                  + raw * convW[4 * i + 3];
        v[k] = acc / (1.0f + exp(-acc));
        hist[i] = h1;
        hist[8192 + i] = h2;
        hist[16384 + i] = raw;
    }
    if (sg < 32) {
        float sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
        float sumSq = simd_sum(sq);
        float s = rsqrt((sumSq + 1e-6f) * (1.0f / 128.0f));
        const float invSqrt128 = 0.08838834764831845f;
        for (uint k = 0; k < 4; ++k) {
            qkv[base + k * 32 + lane] = (v[k] * s) * invSqrt128;
        }
    } else {
        for (uint k = 0; k < 4; ++k) {
            qkv[base + k * 32 + lane] = v[k];
        }
    }
}

kernel void pmoe_delta_recur(
    device const float *qkvzBuf [[buffer(0)]],
    device const float *baBuf [[buffer(1)]],
    device float *stateBuf [[buffer(2)]],
    device const float *paramsBuf [[buffer(3)]],
    device float *deltaMid [[buffer(4)]],
    constant DeltaStepParams &p [[buffer(5)]],
    uint tid [[thread_position_in_grid]],
    ushort simdLane [[thread_index_in_simdgroup]])
{
    uint sg = tid / 32;
    uint lane = uint(simdLane);
    if (sg >= 4096) return;
    uint h = sg / 128;
    uint j = sg % 128;
    uint at = (h & 15u) * 128;
    device const float *qkv = qkvzBuf + p.qkvzOffset;
    device const float *ba = baBuf + p.baOffset;
    float beta = 1.0f / (1.0f + exp(-ba[h]));
    float alpha = ba[h + 32] + paramsBuf[32 + h];
    float sp = (alpha > 20.0f) ? alpha : log(1.0f + exp(alpha));
    float decay = exp(paramsBuf[h] * sp);
    device float4 *rowPtr = (device float4 *)(stateBuf + p.stateOffset + (h * 128 + j) * 128);
    float4 r4 = rowPtr[lane] * decay;
    float4 k4 = ((device const float4 *)(qkv + 2048 + at))[lane];
    float4 q4 = ((device const float4 *)(qkv + at))[lane];
    float dk = simd_sum(dot(r4, k4));
    float d = beta * (qkv[4096 + h * 128 + j] - dk);
    r4 = fma(d, k4, r4);
    rowPtr[lane] = r4;
    float dq = simd_sum(dot(r4, q4));
    if (lane == 0) {
        deltaMid[h * 128 + j] = dq * 0.08838834764831845f;
    }
}

kernel void pmoe_delta_norm_gate(
    device const float *deltaMid [[buffer(0)]],
    device const float *qkvzBuf [[buffer(1)]],
    device const float *paramsBuf [[buffer(2)]],
    device float *yOut [[buffer(3)]],
    constant DeltaStepParams &p [[buffer(4)]],
    uint tid [[thread_position_in_grid]],
    ushort simdLane [[thread_index_in_simdgroup]])
{
    uint h = tid / 32;
    uint lane = uint(simdLane);
    if (h >= 32) return;
    device const float *mid = deltaMid + h * 128;
    device const float *z = qkvzBuf + p.qkvzOffset + 8192 + h * 128;
    device const float *gamma = paramsBuf + 64;
    device float *dst = yOut + p.yOffset + h * 128;
    float v[4];
    float sq = 0.0f;
    for (uint k = 0; k < 4; ++k) {
        v[k] = mid[k * 32 + lane];
        sq = fma(v[k], v[k], sq);
    }
    float invRms = rsqrt(simd_sum(sq) * (1.0f / 128.0f) + 1e-6f);
    for (uint k = 0; k < 4; ++k) {
        uint idx = k * 32 + lane;
        dst[idx] = ((v[k] * invRms) * gamma[idx]) * (1.0f / (1.0f + exp(-z[idx])));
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
