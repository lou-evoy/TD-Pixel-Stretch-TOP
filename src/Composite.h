#ifndef COMPOSITE_H
#define COMPOSITE_H

#include <cstdint>

namespace comp {

// A is the effect result, B the untouched input; "A op B" as in the Composite TOP.
enum class Op : int32_t
{
    Off = 0,
    Over,
    Add,
    Subtract,
    Multiply,
    Screen,
    Difference,
    Maximum,
    Minimum,
};

inline constexpr int kNumOps = 9;

inline const char* kNames[kNumOps] = {
    "Off", "Over", "Add", "Subtract", "Multiply", "Screen", "Difference", "Maximum", "Minimum"
};

inline const char* kLabels[kNumOps] = {
    "Off", "Over", "Add", "Subtract", "Multiply", "Screen", "Difference", "Maximum", "Minimum"
};

#ifdef __CUDACC__

// Alpha is premultiplied. Over is Porter-Duff; the blend modes work on colour and keep the
// larger alpha, so an opaque input stays opaque. Maximum and Minimum apply to alpha too.
__device__ __forceinline__ float4
blend(Op op, float4 a, float4 b)
{
    switch (op)
    {
        case Op::Over:
        {
            const float k = 1.0f - a.w;
            return make_float4(a.x + b.x * k, a.y + b.y * k, a.z + b.z * k, a.w + b.w * k);
        }
        case Op::Maximum:
            return make_float4(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z), fmaxf(a.w, b.w));
        case Op::Minimum:
            return make_float4(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z), fminf(a.w, b.w));
        default:
            break;
    }

    float3 c;
    switch (op)
    {
        case Op::Add:        c = make_float3(a.x + b.x, a.y + b.y, a.z + b.z); break;
        case Op::Subtract:   c = make_float3(a.x - b.x, a.y - b.y, a.z - b.z); break;
        case Op::Multiply:   c = make_float3(a.x * b.x, a.y * b.y, a.z * b.z); break;
        case Op::Screen:     c = make_float3(1.0f - (1.0f - a.x) * (1.0f - b.x),
                                             1.0f - (1.0f - a.y) * (1.0f - b.y),
                                             1.0f - (1.0f - a.z) * (1.0f - b.z)); break;
        case Op::Difference: c = make_float3(fabsf(a.x - b.x), fabsf(a.y - b.y),
                                             fabsf(a.z - b.z)); break;
        default:             return a;
    }
    return make_float4(c.x, c.y, c.z, fmaxf(a.w, b.w));
}

#endif

} // namespace comp

#endif
