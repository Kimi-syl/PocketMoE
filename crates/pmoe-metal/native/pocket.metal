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
    uint tokens, gateStride;
};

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

// ---------- Q8_0 (kind == 8) ----------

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
    bool has1 = (row0 + 1) < p.rows;
    bool has2 = (row0 + 2) < p.rows;
    bool has3 = (row0 + 3) < p.rows;
    device const uchar *base0 = weights + p.offset + row0 * p.stride;
    device const uchar *base1 = base0 + p.stride;
    device const uchar *base2 = base1 + p.stride;
    device const uchar *base3 = base2 + p.stride;
    float total0 = 0.0f, total1 = 0.0f, total2 = 0.0f, total3 = 0.0f;
    uint blocks = p.cols / 32;
    for (uint i = 0; i < blocks; ++i) {
        int x = int(activation[32 * i + lane]);
        float sc = scales[i];
        device const uchar *b0 = base0 + 34 * i;
        int z0 = simd_sum(int(as_type<char>(b0[lane + 2])) * x);
        total0 = fma(scale16(b0) * sc, float(z0), total0);
        if (has1) {
            device const uchar *b1 = base1 + 34 * i;
            int z1 = simd_sum(int(as_type<char>(b1[lane + 2])) * x);
            total1 = fma(scale16(b1) * sc, float(z1), total1);
        }
        if (has2) {
            device const uchar *b2 = base2 + 34 * i;
            int z2 = simd_sum(int(as_type<char>(b2[lane + 2])) * x);
            total2 = fma(scale16(b2) * sc, float(z2), total2);
        }
        if (has3) {
            device const uchar *b3 = base3 + 34 * i;
            int z3 = simd_sum(int(as_type<char>(b3[lane + 2])) * x);
            total3 = fma(scale16(b3) * sc, float(z3), total3);
        }
    }
    if (lane == 0) {
        out[row0] = total0;
        if (has1) out[row0 + 1] = total1;
        if (has2) out[row0 + 2] = total2;
        if (has3) out[row0 + 3] = total3;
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
    for (uint i = 0; i < blocks; ++i) {
        device const uchar *b = base + 34 * i;
        int4 part = int(as_type<char>(b[lane + 2])) * read4_q(activation + 32 * i + lane, p);
        int4 z = simd_sum(part);
        total = fma(scale16(b) * read4_d(scales + i, p), float4(z), total);
    }
    if (lane == 0) {
        for (uint t = 0; t < p.tokens; ++t) out[t * p.oStep + row] = total[t];
    }
}

// ---------- Q4_K (kind == 12) ----------

inline void unpack_k_scales(device const uchar *s, thread uint (&c)[8], thread uint (&m)[8]) {
    uchar s0 = s[0], s1 = s[1], s2 = s[2], s3 = s[3];
    uchar s4 = s[4], s5 = s[5], s6 = s[6], s7 = s[7];
    uchar s8 = s[8], s9 = s[9], s10 = s[10], s11 = s[11];
    c[0] = s0 & 63; m[0] = s4 & 63;
    c[1] = s1 & 63; m[1] = s5 & 63;
    c[2] = s2 & 63; m[2] = s6 & 63;
    c[3] = s3 & 63; m[3] = s7 & 63;
    c[4] = (s8  & 15) | ((s0 >> 6) << 4); m[4] = (s8  >> 4) | ((s4 >> 6) << 4);
    c[5] = (s9  & 15) | ((s1 >> 6) << 4); m[5] = (s9  >> 4) | ((s5 >> 6) << 4);
    c[6] = (s10 & 15) | ((s2 >> 6) << 4); m[6] = (s10 >> 4) | ((s6 >> 6) << 4);
    c[7] = (s11 & 15) | ((s3 >> 6) << 4); m[7] = (s11 >> 4) | ((s7 >> 6) << 4);
}

inline float q4k_block_row(device const uchar *b, uint lane, float sc, thread const int (&q)[8]) {
    uint c[8], m[8];
    unpack_k_scales(b + 4, c, m);
    device const uchar *qs = b + 16;
    int accum = 0, bias = 0;
    for (uint g2 = 0; g2 < 4; ++g2) {
        uchar qb = qs[lane + 32 * g2];
        uint v0 = qb & 15;
        uint v1 = qb >> 4;
        int q0 = q[2 * g2];
        int q1 = q[2 * g2 + 1];
        accum += q0 * int(v0 * c[2 * g2]) + q1 * int(v1 * c[2 * g2 + 1]);
        bias  += q0 * int(m[2 * g2])      + q1 * int(m[2 * g2 + 1]);
    }
    int sa = simd_sum(accum);
    int sb = simd_sum(bias);
    return fma(scale16(b) * sc, float(sa), -(scale16(b + 2) * sc) * float(sb));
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
    float total0 = 0.0f, total1 = 0.0f, total2 = 0.0f, total3 = 0.0f;
    uint blocks = p.cols / 256;
    for (uint i = 0; i < blocks; ++i) {
        device const char *xa = activation + i * 256 + lane;
        int q[8];
        for (uint g = 0; g < 8; ++g) q[g] = int(xa[g * 32]);
        float sc = scales[i];
        total0 += q4k_block_row(base0 + i * 144, lane, sc, q);
        if (has1) total1 += q4k_block_row(base1 + i * 144, lane, sc, q);
        if (has2) total2 += q4k_block_row(base2 + i * 144, lane, sc, q);
        if (has3) total3 += q4k_block_row(base3 + i * 144, lane, sc, q);
    }
    if (lane == 0) {
        out[row0] = total0;
        if (has1) out[row0 + 1] = total1;
        if (has2) out[row0 + 2] = total2;
        if (has3) out[row0 + 3] = total3;
    }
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
    uint row = tid / 32, lane = uint(simdLane);
    if (row >= p.rows) return;
    device const uchar *base = weights + p.offset + row * p.stride;
    float4 total = 0.0f;
    uint blocks = p.cols / 256;
    for (uint i = 0; i < blocks; ++i) {
        device const uchar *b = base + i * 144;
        uint c[8], m[8];
        unpack_k_scales(b + 4, c, m);
        device const uchar *qs = b + 16;
        int4 accum = 0, bias = 0;
        for (uint g2 = 0; g2 < 4; ++g2) {
            uchar qb = qs[lane + 32 * g2];
            uint v0 = qb & 15;
            uint v1 = qb >> 4;
            int4 q0 = read4_q(activation + i * 256 + (2 * g2) * 32 + lane, p);
            int4 q1 = read4_q(activation + i * 256 + (2 * g2 + 1) * 32 + lane, p);
            accum += q0 * int(v0 * c[2 * g2]) + q1 * int(v1 * c[2 * g2 + 1]);
            bias  += q0 * int(m[2 * g2])      + q1 * int(m[2 * g2 + 1]);
        }
        float4 sc = read4_d(scales + i, p);
        total = fma(scale16(b) * sc, float4(simd_sum(accum)), total);
        total = fma(-scale16(b + 2) * sc, float4(simd_sum(bias)), total);
    }
    if (lane == 0) {
        for (uint t = 0; t < p.tokens; ++t) out[t * p.oStep + row] = total[t];
    }
}

// ---------- Q5_K (kind == 13) ----------

inline float q5k_block_row(device const uchar *b, uint lane, float sc, thread const int (&q)[8]) {
    uint c[8], m[8];
    unpack_k_scales(b + 4, c, m);
    uint qh = uint(b[16 + lane]);
    device const uchar *qs = b + 48;
    int accum = 0, bias = 0;
    for (uint g2 = 0; g2 < 4; ++g2) {
        uchar qb = qs[lane + 32 * g2];
        uint v0 = (qb & 15) | (((qh >> (2 * g2)) & 1) << 4);
        uint v1 = (qb >> 4) | (((qh >> (2 * g2 + 1)) & 1) << 4);
        int q0 = q[2 * g2];
        int q1 = q[2 * g2 + 1];
        accum += q0 * int(v0 * c[2 * g2]) + q1 * int(v1 * c[2 * g2 + 1]);
        bias  += q0 * int(m[2 * g2])      + q1 * int(m[2 * g2 + 1]);
    }
    int sa = simd_sum(accum);
    int sb = simd_sum(bias);
    return fma(scale16(b) * sc, float(sa), -(scale16(b + 2) * sc) * float(sb));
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
    float total0 = 0.0f, total1 = 0.0f, total2 = 0.0f, total3 = 0.0f;
    uint blocks = p.cols / 256;
    for (uint i = 0; i < blocks; ++i) {
        device const char *xa = activation + i * 256 + lane;
        int q[8];
        for (uint g = 0; g < 8; ++g) q[g] = int(xa[g * 32]);
        float sc = scales[i];
        total0 += q5k_block_row(base0 + i * 176, lane, sc, q);
        if (has1) total1 += q5k_block_row(base1 + i * 176, lane, sc, q);
        if (has2) total2 += q5k_block_row(base2 + i * 176, lane, sc, q);
        if (has3) total3 += q5k_block_row(base3 + i * 176, lane, sc, q);
    }
    if (lane == 0) {
        out[row0] = total0;
        if (has1) out[row0 + 1] = total1;
        if (has2) out[row0 + 2] = total2;
        if (has3) out[row0 + 3] = total3;
    }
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
    uint row = tid / 32, lane = uint(simdLane);
    if (row >= p.rows) return;
    device const uchar *base = weights + p.offset + row * p.stride;
    float4 total = 0.0f;
    uint blocks = p.cols / 256;
    for (uint i = 0; i < blocks; ++i) {
        device const uchar *b = base + i * 176;
        uint c[8], m[8];
        unpack_k_scales(b + 4, c, m);
        uint qh = uint(b[16 + lane]);
        device const uchar *qs = b + 48;
        int4 accum = 0, bias = 0;
        for (uint g2 = 0; g2 < 4; ++g2) {
            uchar qb = qs[lane + 32 * g2];
            uint v0 = (qb & 15) | (((qh >> (2 * g2)) & 1) << 4);
            uint v1 = (qb >> 4) | (((qh >> (2 * g2 + 1)) & 1) << 4);
            int4 q0 = read4_q(activation + i * 256 + (2 * g2) * 32 + lane, p);
            int4 q1 = read4_q(activation + i * 256 + (2 * g2 + 1) * 32 + lane, p);
            accum += q0 * int(v0 * c[2 * g2]) + q1 * int(v1 * c[2 * g2 + 1]);
            bias  += q0 * int(m[2 * g2])      + q1 * int(m[2 * g2 + 1]);
        }
        float4 sc = read4_d(scales + i, p);
        total = fma(scale16(b) * sc, float4(simd_sum(accum)), total);
        total = fma(-scale16(b + 2) * sc, float4(simd_sum(bias)), total);
    }
    if (lane == 0) {
        for (uint t = 0; t < p.tokens; ++t) out[t * p.oStep + row] = total[t];
    }
}

// ---------- IQ1_M (kind == 29) ----------

inline int dot_char4x2(int4 t0, int4 t1, int4 x0, int4 x1) {
    return t0.x * x0.x + t0.y * x0.y + t0.z * x0.z + t0.w * x0.w
         + t1.x * x1.x + t1.y * x1.y + t1.z * x1.z + t1.w * x1.w;
}

inline int iq1m_lane(device const uchar *b, constant char *table, uint lane,
                     int4 x0, int4 x1, int sumx) {
    uint high = uint(b[32 + lane / 2]) >> (4 * (lane & 1));
    uint code = 1792 + (high & 7) * 256 + uint(b[lane]);
    int delta = (high & 8) ? -1 : 1;
    uint group = (word16(b + 48 + 2 * (lane / 8)) >> (3 * ((lane / 2) & 3))) & 7;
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
    bool has1 = (row0 + 1) < p.rows;
    bool has2 = (row0 + 2) < p.rows;
    bool has3 = (row0 + 3) < p.rows;
    device const uchar *base0 = weights + p.offset + row0 * p.stride;
    device const uchar *base1 = base0 + p.stride;
    device const uchar *base2 = base1 + p.stride;
    device const uchar *base3 = base2 + p.stride;
    float total0 = 0.0f, total1 = 0.0f, total2 = 0.0f, total3 = 0.0f;
    uint blocks = p.cols / 256;
    for (uint i = 0; i < blocks; ++i) {
        device const char4 *xv = (device const char4 *)(activation + 256 * i + lane * 8);
        int4 x0 = int4(xv[0]), x1 = int4(xv[1]);
        int sumx = x0.x + x0.y + x0.z + x0.w + x1.x + x1.y + x1.z + x1.w;
        float sc = scales[i] * 0.125f;
        device const uchar *b0 = base0 + i * 56;
        int z0 = simd_sum(iq1m_lane(b0, table, lane, x0, x1, sumx));
        total0 = fma(iq1m_scale(b0) * sc, float(z0), total0);
        if (has1) {
            device const uchar *b1 = base1 + i * 56;
            int z1 = simd_sum(iq1m_lane(b1, table, lane, x0, x1, sumx));
            total1 = fma(iq1m_scale(b1) * sc, float(z1), total1);
        }
        if (has2) {
            device const uchar *b2 = base2 + i * 56;
            int z2 = simd_sum(iq1m_lane(b2, table, lane, x0, x1, sumx));
            total2 = fma(iq1m_scale(b2) * sc, float(z2), total2);
        }
        if (has3) {
            device const uchar *b3 = base3 + i * 56;
            int z3 = simd_sum(iq1m_lane(b3, table, lane, x0, x1, sumx));
            total3 = fma(iq1m_scale(b3) * sc, float(z3), total3);
        }
    }
    if (lane == 0) {
        out[row0] = total0;
        if (has1) out[row0 + 1] = total1;
        if (has2) out[row0 + 2] = total2;
        if (has3) out[row0 + 3] = total3;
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
        uint high = uint(b[32 + lane / 2]) >> (4 * (lane & 1));
        uint code = 1792 + (high & 7) * 256 + uint(b[lane]);
        int delta = (high & 8) ? -1 : 1;
        int mult = int(1 + 2 * ((word16(b + 48 + 2 * (lane / 8)) >> (3 * ((lane / 2) & 3))) & 7));
        constant char4 *tv = (constant char4 *)(table + code * 8);
        int4 t0 = int4(tv[0]), t1 = int4(tv[1]);
        int4 z = 0;
        device const char *xbase = activation + 256 * i + lane * 8;
        for (uint t = 0; t < p.tokens; ++t) {
            device const char4 *xv = (device const char4 *)(xbase + t * p.qStep);
            int4 x0 = int4(xv[0]), x1 = int4(xv[1]);
            int sumx = x0.x + x0.y + x0.z + x0.w + x1.x + x1.y + x1.z + x1.w;
            z[t] = ((dot_char4x2(t0, t1, x0, x1) << 3) + delta * sumx) * mult;
        }
        int4 sz = simd_sum(z);
        float4 sc = iq1m_scale(b) * 0.125f * read4_d(scales + i, p);
        total = fma(sc, float4(sz), total);
    }
    if (lane == 0) {
        for (uint t = 0; t < p.tokens; ++t) out[t * p.oStep + row] = total[t];
    }
}

// ---------- IQ2_XXS (kind == 16) ----------

inline void iq2xxs_weights(device const uchar *b, constant char *table, uint lane,
                           thread int4 &t0, thread int4 &t1, thread int &mult) {
    device const uchar *part = b + 2 + 8 * (lane / 4);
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
    bool has1 = (row0 + 1) < p.rows;
    bool has2 = (row0 + 2) < p.rows;
    bool has3 = (row0 + 3) < p.rows;
    device const uchar *base0 = weights + p.offset + row0 * p.stride;
    device const uchar *base1 = base0 + p.stride;
    device const uchar *base2 = base1 + p.stride;
    device const uchar *base3 = base2 + p.stride;
    float total0 = 0.0f, total1 = 0.0f, total2 = 0.0f, total3 = 0.0f;
    uint blocks = p.cols / 256;
    for (uint i = 0; i < blocks; ++i) {
        device const char4 *xv = (device const char4 *)(activation + 256 * i + lane * 8);
        int4 x0 = int4(xv[0]), x1 = int4(xv[1]);
        float sc = scales[i] * 0.125f;
        device const uchar *b0 = base0 + i * 66;
        int4 t0, t1; int mult;
        iq2xxs_weights(b0, table, lane, t0, t1, mult);
        int z0 = simd_sum(dot_char4x2(t0, t1, x0, x1) * mult);
        total0 = fma(scale16(b0) * sc, float(z0), total0);
        if (has1) {
            device const uchar *b1 = base1 + i * 66;
            iq2xxs_weights(b1, table, lane, t0, t1, mult);
            int z1 = simd_sum(dot_char4x2(t0, t1, x0, x1) * mult);
            total1 = fma(scale16(b1) * sc, float(z1), total1);
        }
        if (has2) {
            device const uchar *b2 = base2 + i * 66;
            iq2xxs_weights(b2, table, lane, t0, t1, mult);
            int z2 = simd_sum(dot_char4x2(t0, t1, x0, x1) * mult);
            total2 = fma(scale16(b2) * sc, float(z2), total2);
        }
        if (has3) {
            device const uchar *b3 = base3 + i * 66;
            iq2xxs_weights(b3, table, lane, t0, t1, mult);
            int z3 = simd_sum(dot_char4x2(t0, t1, x0, x1) * mult);
            total3 = fma(scale16(b3) * sc, float(z3), total3);
        }
    }
    if (lane == 0) {
        out[row0] = total0;
        if (has1) out[row0 + 1] = total1;
        if (has2) out[row0 + 2] = total2;
        if (has3) out[row0 + 3] = total3;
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
        int4 sz = simd_sum(z);
        float4 sc = scale16(b) * 0.125f * read4_d(scales + i, p);
        total = fma(sc, float4(sz), total);
    }
    if (lane == 0) {
        for (uint t = 0; t < p.tokens; ++t) out[t * p.oStep + row] = total[t];
    }
}

// ---------- IQ2_XS (kind == 17) & IQ2_S (kind == 22) ----------

kernel void pmoe_iq2_other(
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
    uint length = (p.kind == 17) ? 74 : 82;
    float4 total = 0.0f;
    uint blocks = p.cols / 256;
    for (uint i = 0; i < blocks; ++i) {
        device const uchar *b = base + i * length;
        uint code, mask, group;
        if (p.kind == 17) {
            uint data = word16(b + 2 + 2 * lane);
            code = 256 + (data & 511);
            mask = data >> 9;
            mask |= (popcount(mask) & 1) << 7;
            group = (uint(b[66 + lane / 4]) >> (4 * ((lane / 2) & 1))) & 15;
        } else {
            uint hi = (uint(b[66 + lane / 4]) >> (2 * (lane & 3))) & 3;
            code = 768 + hi * 256 + uint(b[2 + lane]);
            mask = b[34 + lane];
            group = (uint(b[74 + lane / 4]) >> (4 * ((lane / 2) & 1))) & 15;
        }
        constant char4 *tv = (constant char4 *)(table + code * 8);
        int4 r0 = int4(tv[0]), r1 = int4(tv[1]);
        int4 t0 = select(r0, -r0, bool4((mask & 1) != 0, (mask & 2) != 0, (mask & 4) != 0, (mask & 8) != 0));
        int4 t1 = select(r1, -r1, bool4((mask & 16) != 0, (mask & 32) != 0, (mask & 64) != 0, (mask & 128) != 0));
        int mult = int(1 + 2 * group);
        int4 z = 0;
        device const char *xbase = activation + 256 * i + lane * 8;
        for (uint t = 0; t < p.tokens; ++t) {
            device const char4 *xv = (device const char4 *)(xbase + t * p.qStep);
            z[t] = dot_char4x2(t0, t1, int4(xv[0]), int4(xv[1])) * mult;
        }
        int4 sz = simd_sum(z);
        float4 sc = scale16(b) * 0.125f * (p.tokens == 1 ? float4(scales[i]) : read4_d(scales + i, p));
        total = fma(sc, float4(sz), total);
    }
    if (lane == 0) {
        for (uint t = 0; t < p.tokens; ++t) out[t * p.oStep + row] = total[t];
    }
}

// ---------- Fused MoE helpers ----------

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
        float scale = simd_max(fabs(v)) / 127.0f;
        float inv = scale > 0 ? 1.0f / scale : 0.0f;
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
        float inv = maximum > 0 ? -127.0f / peak : 0.0f;
        for (uint i = 0; i < 8; ++i) {
            q[base + i * 32] = char(clamp(int(rint(v[i] * inv)), -127, 127));
        }
        if (lane == 0) d[group] = maximum > 0 ? 1.0f / inv : 0.0f;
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
