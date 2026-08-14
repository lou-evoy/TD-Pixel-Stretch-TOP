/* Optional auxiliary image inputs (depth map / mask).
 *
 * TouchDesigner hands each input's texture over as a cudaArray whose element layout
 * follows that TOP's pixel format, so a depth map is commonly 32-bit float or 16-bit
 * half while a mask is usually 8-bit. AuxTex records how to decode one of those arrays;
 * the layout is read from the cudaArray itself on the host (cudaArrayGetInfo) rather
 * than guessed, and AuxSemantic supplies the meaning a raw layout cannot carry (an
 * 8-bit single channel is Mono8Fixed and A8Fixed alike).
 *
 * auxSample() normalizes any supported layout to RGBA in [0,1] and rescales to the main
 * image's resolution (nearest), so an aux input needs to match neither the main input's
 * size nor its format.
 */
#ifndef AUX_INPUT_H
#define AUX_INPUT_H

#include "cuda_runtime.h"
#include <cstdint>

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#endif

namespace auxtex {

// Element layout of the aux cudaArray. Derived on the host from the array's channel
// description, so it reflects real memory, not the declared TOP format.
enum class AuxFormat : int32_t
{
    None = 0,
    R8,   RG8,   RGBA8,
    R16U, RG16U, RGBA16U,
    R16F, RG16F, RGBA16F,
    R32F, RG32F, RGBA32F,
};

// What 1- and 2-channel textures mean (the layout alone cannot distinguish these).
enum class AuxSemantic : int32_t
{
    Mono = 0,   // 1ch: value is luminance, alpha = 1
    Alpha,      // 1ch: value is alpha,     rgb   = 1
    MonoAlpha,  // 2ch: x = luminance, y = alpha
    RedGreen,   // 2ch: x = red,       y = green
};

struct AuxTex
{
    cudaSurfaceObject_t surf   = 0;   // 0 => input not connected / not usable
    int32_t             width  = 0;
    int32_t             height = 0;
    AuxFormat           fmt    = AuxFormat::None;
    AuxSemantic         sem    = AuxSemantic::Mono;
    int32_t             bgra   = 0;   // 8-bit 4-channel arrives BGRA-ordered
};

#if defined(__CUDACC__)

__device__ __forceinline__ int auxClampi(int v, int lo, int hi)
{
    return v < lo ? lo : (v > hi ? hi : v);
}

// Nearest sample at the main image's (x,y), rescaled into the aux texture's resolution.
__device__ __forceinline__ float4 auxSample(const AuxTex& t, int x, int y, int W, int H)
{
    int ax = (t.width  == W) ? x : (int)(((long long)x * t.width)  / (W > 0 ? W : 1));
    int ay = (t.height == H) ? y : (int)(((long long)y * t.height) / (H > 0 ? H : 1));
    ax = auxClampi(ax, 0, t.width  - 1);
    ay = auxClampi(ay, 0, t.height - 1);

    float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 1.f;
    int   nch = 1;

    switch (t.fmt)
    {
        case AuxFormat::R8:
        { unsigned char s; surf2Dread(&s, t.surf, ax, ay, cudaBoundaryModeClamp);
          v0 = s * (1.f / 255.f); nch = 1; break; }
        case AuxFormat::RG8:
        { uchar2 s; surf2Dread(&s, t.surf, ax * 2, ay, cudaBoundaryModeClamp);
          v0 = s.x * (1.f / 255.f); v1 = s.y * (1.f / 255.f); nch = 2; break; }
        case AuxFormat::RGBA8:
        { uchar4 s; surf2Dread(&s, t.surf, ax * 4, ay, cudaBoundaryModeClamp);
          const float i = 1.f / 255.f;
          if (t.bgra) { v0 = s.z * i; v1 = s.y * i; v2 = s.x * i; v3 = s.w * i; }
          else        { v0 = s.x * i; v1 = s.y * i; v2 = s.z * i; v3 = s.w * i; }
          nch = 4; break; }

        case AuxFormat::R16U:
        { unsigned short s; surf2Dread(&s, t.surf, ax * 2, ay, cudaBoundaryModeClamp);
          v0 = s * (1.f / 65535.f); nch = 1; break; }
        case AuxFormat::RG16U:
        { ushort2 s; surf2Dread(&s, t.surf, ax * 4, ay, cudaBoundaryModeClamp);
          v0 = s.x * (1.f / 65535.f); v1 = s.y * (1.f / 65535.f); nch = 2; break; }
        case AuxFormat::RGBA16U:
        { ushort4 s; surf2Dread(&s, t.surf, ax * 8, ay, cudaBoundaryModeClamp);
          const float i = 1.f / 65535.f;
          v0 = s.x * i; v1 = s.y * i; v2 = s.z * i; v3 = s.w * i; nch = 4; break; }

        case AuxFormat::R16F:
        { unsigned short s; surf2Dread(&s, t.surf, ax * 2, ay, cudaBoundaryModeClamp);
          v0 = __half2float(__ushort_as_half(s)); nch = 1; break; }
        case AuxFormat::RG16F:
        { ushort2 s; surf2Dread(&s, t.surf, ax * 4, ay, cudaBoundaryModeClamp);
          v0 = __half2float(__ushort_as_half(s.x));
          v1 = __half2float(__ushort_as_half(s.y)); nch = 2; break; }
        case AuxFormat::RGBA16F:
        { ushort4 s; surf2Dread(&s, t.surf, ax * 8, ay, cudaBoundaryModeClamp);
          v0 = __half2float(__ushort_as_half(s.x));
          v1 = __half2float(__ushort_as_half(s.y));
          v2 = __half2float(__ushort_as_half(s.z));
          v3 = __half2float(__ushort_as_half(s.w)); nch = 4; break; }

        case AuxFormat::R32F:
        { float s; surf2Dread(&s, t.surf, ax * 4, ay, cudaBoundaryModeClamp);
          v0 = s; nch = 1; break; }
        case AuxFormat::RG32F:
        { float2 s; surf2Dread(&s, t.surf, ax * 8, ay, cudaBoundaryModeClamp);
          v0 = s.x; v1 = s.y; nch = 2; break; }
        case AuxFormat::RGBA32F:
        { float4 s; surf2Dread(&s, t.surf, ax * 16, ay, cudaBoundaryModeClamp);
          v0 = s.x; v1 = s.y; v2 = s.z; v3 = s.w; nch = 4; break; }

        default:
            return make_float4(0.f, 0.f, 0.f, 1.f);
    }

    if (nch == 4) return make_float4(v0, v1, v2, v3);
    if (nch == 2)
    {
        if (t.sem == AuxSemantic::MonoAlpha) return make_float4(v0, v0, v0, v1);
        return make_float4(v0, v1, 0.f, 1.f);
    }
    if (t.sem == AuxSemantic::Alpha) return make_float4(1.f, 1.f, 1.f, v0);
    return make_float4(v0, v0, v0, 1.f);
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
