/* Optional auxiliary image inputs (depth map / mask).
 *
 * TouchDesigner hands each input's texture over as a cudaArray. The aux inputs are
 * read-only, so they are sampled through CUDA texture objects rather than surface
 * objects: texture objects work on any cudaArray regardless of how it was created
 * (surface objects require surface-load-store arrays, which TD does not guarantee for
 * arbitrary input textures), and the texture hardware converts fixed-point and half
 * formats to float on read.
 *
 * The host derives the channel count / normalization from the TOP's declared pixel
 * format, and AuxSemantic supplies the meaning a raw layout cannot carry (an 8-bit
 * single channel is Mono8Fixed and A8Fixed alike).
 *
 * auxSample() returns RGBA in [0,1] (float formats pass through as-is) and rescales to
 * the main image's resolution (nearest), so an aux input needs to match neither the main
 * input's size nor its format.
 */
#ifndef AUX_INPUT_H
#define AUX_INPUT_H

#include "cuda_runtime.h"
#include <cstdint>

namespace auxtex {

// What 1- and 2-channel textures mean (the channel count alone cannot distinguish these).
enum class AuxSemantic : int32_t
{
    Mono = 0,   // 1ch: value is luminance, alpha = 1
    Alpha,      // 1ch: value is alpha,     rgb   = 1
    MonoAlpha,  // 2ch: x = luminance, y = alpha
    RedGreen,   // 2ch: x = red,       y = green
};

struct AuxTex
{
    cudaTextureObject_t tex    = 0;   // 0 => input not connected / not usable
    int32_t             width  = 0;
    int32_t             height = 0;
    int32_t             nch    = 0;   // 1, 2 or 4 (matches the array's channel count)
    AuxSemantic         sem    = AuxSemantic::Mono;
    int32_t             bgra   = 0;   // 8-bit 4-channel arrives BGRA-ordered
};

#if defined(__CUDACC__)

__device__ __forceinline__ int auxClampi(int v, int lo, int hi)
{
    return v < lo ? lo : (v > hi ? hi : v);
}

// Nearest sample at the main image's (x,y), rescaled into the aux texture's resolution.
// The texture object is created with point filtering, clamp addressing, unnormalized
// coordinates, and normalized-float reads for fixed-point formats — so every layout
// arrives here as float, already in [0,1] for fixed-point sources.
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

// Mask coverage in [0,1]. min(luminance, alpha) reads a plain black/white mask, a white
// shape on zero alpha, and a premultiplied or alpha-only mask all correctly.
__device__ __forceinline__ float auxMaskValue(float4 c)
{
    float lum = 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
    return fminf(lum, c.w);
}

#endif // __CUDACC__

} // namespace auxtex

#endif // AUX_INPUT_H
