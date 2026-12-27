#include <metal_stdlib>
using namespace metal;

// One SIMD group owns one output row. Quantized weights remain in the
// original GGUF byte layout, including the split IQ1_M half scale.
struct Params { uint kind, rows, cols, stride, offset; };
inline uint word(device const uchar *b) { return uint(b[0]) | (uint(b[1]) << 8); }
inline float scale16(device const uchar *b) { return float(as_type<half>(ushort(word(b)))); }

inline int iqDot(uint kind, device const uchar *b, device const char *x,
                 device const char *table, uint lane) {
    uint code=0, mask=0, group=0;
    int delta=0;
    if (kind==29) {
        uint high=uint(b[32+lane/2]) >> (4*(lane%2));
        code=1792+(high&7)*256+uint(b[lane]);
        delta=(high&8) ? -1:1;
        group=(word(b+48+2*(lane/8)) >> (3*((lane/2)%4)))&7;
    } else if (kind==16) {
        device const uchar *part=b+2+8*(lane/4);
        uint bits=word(part+4)|(word(part+6)<<16);
        mask=(bits>>(7*(lane%4)))&127;
        group=bits>>28;
        code=part[lane%4];
    } else if (kind==17) {
        uint data=word(b+2+2*lane);
        code=256+(data&511); mask=data>>9;
        group=(uint(b[66+lane/4])>>(4*((lane/2)%2)))&15;
    } else {
        uint hi=(uint(b[66+lane/4])>>(2*(lane%4)))&3;
        code=768+hi*256+uint(b[2+lane]); mask=b[34+lane];
        group=(uint(b[74+lane/4])>>(4*((lane/2)%2)))&15;
    }
    if (kind==16 || kind==17) mask|=(popcount(mask)&1)<<7;
    int z=0;
    for(uint j=0;j<8;j++){
        int value=int(table[code*8+j]);
        if(kind==29) value=8*value+delta;
        else if(mask&(1u<<j)) value=-value;
        z+=value*int(x[lane*8+j]);
    }
    return z*int(1+2*group);
}

kernel void pmoe_projection(
    device const uchar *weights [[buffer(0)]],
    device const char *activation [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device float *out [[buffer(3)]],
    device const char *table [[buffer(4)]],
    constant Params &p [[buffer(5)]],
    uint tid [[thread_position_in_grid]],
    ushort simdLane [[thread_index_in_simdgroup]]) {
    uint row=tid/32,lane=uint(simdLane);
    if(row>=p.rows) return;
    device const uchar *base=weights+p.offset+row*p.stride;
    float total=0;
    if(p.kind==8) {
        for(uint i=0;i<p.cols/32;i++){
            device const uchar *b=base+34*i;
            int part=int(as_type<char>(b[lane+2]))*int(activation[32*i+lane]);
            int z=simd_sum(part);
            total+=(scale16(b)*scales[i])*float(z);
        }
    } else if(p.kind==12 || p.kind==13) {
        uint length=p.kind==12 ? 144:176;
        float partial=0;
        for(uint i=0;i<p.cols/256;i++){
            device const uchar *b=base+i*length;
            device const uchar *s=b+4;
            device const uchar *qs=b+length-128;
            int accum=0,bias=0;
            for(uint g=0;g<8;g++){
                uint coeff,sub;
                if(g<4){coeff=s[g]&63;sub=s[g+4]&63;}
                else{
                    coeff=(s[g+4]&15)|((s[g-4]>>6)<<4);
                    sub=(s[g+4]>>4)|((s[g]>>6)<<4);
                }
                uint v=(uint(qs[lane+32*(g/2)])>>(4*(g%2)))&15;
                if(p.kind==13) v|=((uint(b[16+lane])>>g)&1)<<4;
                int q=int(activation[i*256+g*32+lane]);
                accum+=q*int(v*coeff);
                bias+=q*int(sub);
            }
            // Respect the scalar eight-lane rounding order.
            accum+=simd_shuffle_xor(accum,ushort(16));
            accum+=simd_shuffle_xor(accum,ushort(8));
            partial+=(scale16(b)*scales[i])*float(accum);
            total-=(scale16(b+2)*scales[i])*float(simd_sum(bias));
        }
        for(ushort j=0;j<8;j++) total+=simd_shuffle(partial,j);
    } else {
        uint length=p.kind==29?56:(p.kind==16?66:(p.kind==17?74:82));
        for(uint i=0;i<p.cols/256;i++){
            device const uchar *b=base+i*length;
            float factor;
            if(p.kind==29){
                uint bits=0;
                for(uint j=0;j<4;j++) bits|=(word(b+48+2*j)>>12)<<(4*j);
                factor=float(as_type<half>(ushort(bits)));
            } else factor=scale16(b);
            int z=simd_sum(iqDot(p.kind,b,activation+256*i,table,lane));
            total+=factor*scales[i]*0.125f*float(z);
        }
    }
    if(lane==0) out[row]=total;
}
