#ifndef AUX_INPUT_H
#define AUX_INPUT_H

#include "cuda_runtime.h"
#include <cstdint>

namespace auxtex {

enum class AuxSemantic : int32_t
{
    Mono = 0,
    Alpha,
    MonoAlpha,
    RedGreen,
};

struct AuxTex
{
    cudaTextureObject_t tex    = 0;
    int32_t             width  = 0;
    int32_t             height = 0;
    int32_t             nch    = 0;
    AuxSemantic         sem    = AuxSemantic::Mono;
    int32_t             bgra   = 0;
    int32_t             isFloat = 0;
};

#if defined(__CUDACC__)

__device__ __forceinline__ int auxClampi(int v, int lo, int hi)
{
    return v < lo ? lo : (v > hi ? hi : v);
}

__device__ __forceinline__ float4 auxSample(const AuxTex& t, int x, int y, int W, int H)
{
    int ax = (t.width  == W) ? x : (int)(((long long)x * t.width)  / (W > 0 ? W : 1));
    int ay = (t.height == H) ? y : (int)(((long long)y * t.height) / (H > 0 ? H : 1));
    float fx = (float)auxClampi(ax, 0, t.width  - 1) + 0.5f;
    float fy = (float)auxClampi(ay, 0, t.height - 1) + 0.5f;

    if (t.nch == 1)
    {
        float v = tex2D<float>(t.tex, fx, fy);
        return (t.sem == AuxSemantic::Alpha) ? make_float4(1.f, 1.f, 1.f, v)
                                             : make_float4(v, v, v, 1.f);
    }
    if (t.nch == 2)
    {
        float2 v = tex2D<float2>(t.tex, fx, fy);
        return (t.sem == AuxSemantic::MonoAlpha) ? make_float4(v.x, v.x, v.x, v.y)
                                                 : make_float4(v.x, v.y, 0.f, 1.f);
    }
    float4 v = tex2D<float4>(t.tex, fx, fy);
    if (t.bgra) { float tmp = v.x; v.x = v.z; v.z = tmp; }
    return v;
}

__device__ __forceinline__ float auxMaskValue(float4 c)
{
    float lum = 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
    return fminf(lum, c.w);
}

#endif

}

#endif
