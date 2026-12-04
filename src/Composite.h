#ifndef COMPOSITE_H
#define COMPOSITE_H

#include <cstdint>

namespace comp {

enum class Op : int32_t
{
    Off = 0,
    Over,
    Under,
    Add,
    Subtract,
    Difference,
    Multiply,
    Screen,
    Overlay,
    SoftLight,
    HardLight,
    Darken,
    Lighten,
    ColorDodge,
    ColorBurn,
    Exclusion,
    Divide,
    Negation,
    SignedDifference,
    WrapAdd,
    BitXor,
    BitAnd,
    BitOr,
    LumaMix,
    Interlace,
    Checker,
};

inline constexpr int kNumOps = 26;

inline const char* kNames[kNumOps] = {
    "Off", "Over", "Under", "Add", "Subtract", "Difference", "Multiply", "Screen",
    "Overlay", "Softlight", "Hardlight", "Darken", "Lighten", "Colordodge", "Colorburn",
    "Exclusion", "Divide", "Negation", "Signeddifference", "Wrapadd", "Bitxor", "Bitand",
    "Bitor", "Lumamix", "Interlace", "Checker"
};

inline const char* kLabels[kNumOps] = {
    "Off", "Over", "Under", "Add", "Subtract", "Difference", "Multiply", "Screen",
    "Overlay", "Soft Light", "Hard Light", "Darken (Min)", "Lighten (Max)", "Color Dodge",
    "Color Burn", "Exclusion", "Divide", "Negation", "Signed Difference", "Wrap Add",
    "Bitwise Xor", "Bitwise And", "Bitwise Or", "Luma Mix", "Interlace", "Checker"
};

#ifdef __CUDACC__

__device__ __forceinline__ float sat(float v)
{
    return fminf(fmaxf(v, 0.0f), 1.0f);
}

__device__ __forceinline__ uint32_t q8(float v)
{
    return (uint32_t)(sat(v) * 255.0f + 0.5f);
}

__device__ __forceinline__ float overlay1(float a, float b)
{
    return (b < 0.5f) ? (2.0f * a * b) : (1.0f - 2.0f * (1.0f - a) * (1.0f - b));
}

__device__ __forceinline__ float softLight1(float a, float b)
{
    return (a < 0.5f) ? (2.0f * a * b + b * b * (1.0f - 2.0f * a))
                      : (2.0f * b * (1.0f - a) + sqrtf(fmaxf(b, 0.0f)) * (2.0f * a - 1.0f));
}

__device__ __forceinline__ float dodge1(float a, float b)
{
    return (a >= 1.0f) ? 1.0f : fminf(1.0f, b / fmaxf(1.0f - a, 1e-6f));
}

__device__ __forceinline__ float burn1(float a, float b)
{
    return (a <= 0.0f) ? 0.0f : 1.0f - fminf(1.0f, (1.0f - b) / fmaxf(a, 1e-6f));
}

__device__ __forceinline__ float luma(float4 c)
{
    return fmaf(0.0722f, c.z, fmaf(0.7152f, c.y, __fmul_rn(0.2126f, c.x)));
}

// fx is the effect result, og the untouched input pixel. Alpha is premultiplied, which is what
// the stretcher already writes for uncovered pixels (all bits zero).
__device__ __forceinline__ float4
blend(Op op, float4 fx, float4 og, int x, int y)
{
    float3 c;
    float  a;

    switch (op)
    {
        case Op::Over:
            return make_float4(fx.x + og.x * (1.0f - fx.w),
                               fx.y + og.y * (1.0f - fx.w),
                               fx.z + og.z * (1.0f - fx.w),
                               fx.w + og.w * (1.0f - fx.w));
        case Op::Under:
            return make_float4(og.x + fx.x * (1.0f - og.w),
                               og.y + fx.y * (1.0f - og.w),
                               og.z + fx.z * (1.0f - og.w),
                               og.w + fx.w * (1.0f - og.w));

        case Op::Add:       c = make_float3(fx.x + og.x, fx.y + og.y, fx.z + og.z); break;
        case Op::Subtract:  c = make_float3(og.x - fx.x, og.y - fx.y, og.z - fx.z); break;
        case Op::Difference:c = make_float3(fabsf(fx.x - og.x), fabsf(fx.y - og.y),
                                            fabsf(fx.z - og.z)); break;
        case Op::Multiply:  c = make_float3(fx.x * og.x, fx.y * og.y, fx.z * og.z); break;
        case Op::Screen:    c = make_float3(1.0f - (1.0f - fx.x) * (1.0f - og.x),
                                            1.0f - (1.0f - fx.y) * (1.0f - og.y),
                                            1.0f - (1.0f - fx.z) * (1.0f - og.z)); break;
        case Op::Overlay:   c = make_float3(overlay1(fx.x, og.x), overlay1(fx.y, og.y),
                                            overlay1(fx.z, og.z)); break;
        case Op::SoftLight: c = make_float3(softLight1(fx.x, og.x), softLight1(fx.y, og.y),
                                            softLight1(fx.z, og.z)); break;
        case Op::HardLight: c = make_float3(overlay1(og.x, fx.x), overlay1(og.y, fx.y),
                                            overlay1(og.z, fx.z)); break;
        case Op::Darken:    c = make_float3(fminf(fx.x, og.x), fminf(fx.y, og.y),
                                            fminf(fx.z, og.z)); break;
        case Op::Lighten:   c = make_float3(fmaxf(fx.x, og.x), fmaxf(fx.y, og.y),
                                            fmaxf(fx.z, og.z)); break;
        case Op::ColorDodge:c = make_float3(dodge1(fx.x, og.x), dodge1(fx.y, og.y),
                                            dodge1(fx.z, og.z)); break;
        case Op::ColorBurn: c = make_float3(burn1(fx.x, og.x), burn1(fx.y, og.y),
                                            burn1(fx.z, og.z)); break;
        case Op::Exclusion: c = make_float3(fx.x + og.x - 2.0f * fx.x * og.x,
                                            fx.y + og.y - 2.0f * fx.y * og.y,
                                            fx.z + og.z - 2.0f * fx.z * og.z); break;
        case Op::Divide:    c = make_float3(og.x / fmaxf(fx.x, 1e-6f), og.y / fmaxf(fx.y, 1e-6f),
                                            og.z / fmaxf(fx.z, 1e-6f)); break;
        case Op::Negation:  c = make_float3(1.0f - fabsf(1.0f - fx.x - og.x),
                                            1.0f - fabsf(1.0f - fx.y - og.y),
                                            1.0f - fabsf(1.0f - fx.z - og.z)); break;

        case Op::SignedDifference:
            c = make_float3(0.5f + fx.x - og.x, 0.5f + fx.y - og.y, 0.5f + fx.z - og.z); break;
        case Op::WrapAdd:
            c = make_float3(fx.x + og.x - floorf(fx.x + og.x),
                            fx.y + og.y - floorf(fx.y + og.y),
                            fx.z + og.z - floorf(fx.z + og.z)); break;
        case Op::BitXor:
            c = make_float3((q8(fx.x) ^ q8(og.x)) * (1.0f / 255.0f),
                            (q8(fx.y) ^ q8(og.y)) * (1.0f / 255.0f),
                            (q8(fx.z) ^ q8(og.z)) * (1.0f / 255.0f)); break;
        case Op::BitAnd:
            c = make_float3((q8(fx.x) & q8(og.x)) * (1.0f / 255.0f),
                            (q8(fx.y) & q8(og.y)) * (1.0f / 255.0f),
                            (q8(fx.z) & q8(og.z)) * (1.0f / 255.0f)); break;
        case Op::BitOr:
            c = make_float3((q8(fx.x) | q8(og.x)) * (1.0f / 255.0f),
                            (q8(fx.y) | q8(og.y)) * (1.0f / 255.0f),
                            (q8(fx.z) | q8(og.z)) * (1.0f / 255.0f)); break;
        case Op::LumaMix:
        {
            const float t = sat(luma(og));
            c = make_float3(og.x + (fx.x - og.x) * t, og.y + (fx.y - og.y) * t,
                            og.z + (fx.z - og.z) * t);
            a = og.w + (fx.w - og.w) * t;
            return make_float4(c.x, c.y, c.z, a);
        }
        case Op::Interlace: return (y & 1) ? fx : og;
        case Op::Checker:   return (((x ^ y) & 1) != 0) ? fx : og;

        default:            return fx;
    }

    a = fmaxf(fx.w, og.w);
    return make_float4(c.x, c.y, c.z, a);
}

#endif

} // namespace comp

#endif
