#ifndef PIXEL_IO_H
#define PIXEL_IO_H

#include "CPlusPlus_Common.h"
#include "cuda_runtime.h"
#ifdef __CUDACC__
#include <cuda_fp16.h>
#endif
#include <cstdint>
#include <cstring>

#ifdef __CUDACC__
#define PIXIO_HD __host__ __device__
#else
#define PIXIO_HD
#endif

namespace pixio {

enum class Prec : uint8_t { U8 = 0, U16 = 1, F16 = 2, F32 = 3 };

enum class Sem : uint8_t { RGBA = 0, BGRA = 1, RG = 2, Mono = 3, MonoAlpha = 4, Alpha = 5 };

struct Format
{
    Prec    prec  = Prec::U8;
    Sem     sem   = Sem::BGRA;
    int32_t nch   = 4;
    int32_t bytes = 4;
};

PIXIO_HD constexpr int32_t
chanBytes(Prec p) { return (p == Prec::U8) ? 1 : (p == Prec::F32) ? 4 : 2; }

inline bool
describe(TD::OP_PixelFormat pf, Format& f)
{
    using PF = TD::OP_PixelFormat;
    switch (pf)
    {
        case PF::BGRA8Fixed:   f = { Prec::U8,  Sem::BGRA,      4, 4  }; return true;
        case PF::RGBA8Fixed:   f = { Prec::U8,  Sem::RGBA,      4, 4  }; return true;
        case PF::RGBA16Fixed:  f = { Prec::U16, Sem::RGBA,      4, 8  }; return true;
        case PF::RGBA16Float:  f = { Prec::F16, Sem::RGBA,      4, 8  }; return true;
        case PF::RGBA32Float:  f = { Prec::F32, Sem::RGBA,      4, 16 }; return true;

        case PF::RG8Fixed:     f = { Prec::U8,  Sem::RG,        2, 2  }; return true;
        case PF::RG16Fixed:    f = { Prec::U16, Sem::RG,        2, 4  }; return true;
        case PF::RG16Float:    f = { Prec::F16, Sem::RG,        2, 4  }; return true;
        case PF::RG32Float:    f = { Prec::F32, Sem::RG,        2, 8  }; return true;

        case PF::Mono8Fixed:   f = { Prec::U8,  Sem::Mono,      1, 1  }; return true;
        case PF::Mono16Fixed:  f = { Prec::U16, Sem::Mono,      1, 2  }; return true;
        case PF::Mono16Float:  f = { Prec::F16, Sem::Mono,      1, 2  }; return true;
        case PF::Mono32Float:  f = { Prec::F32, Sem::Mono,      1, 4  }; return true;

        case PF::A8Fixed:      f = { Prec::U8,  Sem::Alpha,     1, 1  }; return true;
        case PF::A16Fixed:     f = { Prec::U16, Sem::Alpha,     1, 2  }; return true;
        case PF::A16Float:     f = { Prec::F16, Sem::Alpha,     1, 2  }; return true;
        case PF::A32Float:     f = { Prec::F32, Sem::Alpha,     1, 4  }; return true;

        case PF::MonoA8Fixed:  f = { Prec::U8,  Sem::MonoAlpha, 2, 2  }; return true;
        case PF::MonoA16Fixed: f = { Prec::U16, Sem::MonoAlpha, 2, 4  }; return true;
        case PF::MonoA16Float: f = { Prec::F16, Sem::MonoAlpha, 2, 4  }; return true;
        case PF::MonoA32Float: f = { Prec::F32, Sem::MonoAlpha, 2, 8  }; return true;

        default: return false;
    }
}

inline const char*
unsupportedReason(TD::OP_PixelFormat pf)
{
    using PF = TD::OP_PixelFormat;
    if (pf == PF::RGB10A2Fixed || pf == PF::RGB11Float)
        return "Unsupported pixel format: RGB10A2 and RGB11Float pack their channels at bit "
               "offsets CUDA cannot address through a surface. Set the input TOP's pixel "
               "format to any 8-bit, 16-bit or 32-bit format.";
    return "Unsupported pixel format on the input.";
}

struct Word16B { uint32_t x, y, z, w; };

template <int BYTES> struct WordFor;
template <> struct WordFor<1>  { using type = uint8_t;  };
template <> struct WordFor<2>  { using type = uint16_t; };
template <> struct WordFor<4>  { using type = uint32_t; };
template <> struct WordFor<8>  { using type = uint64_t; };
template <> struct WordFor<16> { using type = Word16B;  };

#ifdef __CUDACC__

template <typename W> __device__ __forceinline__ W
readPixel(cudaSurfaceObject_t s, int x, int y)
{
    W w;
    surf2Dread(&w, s, x * (int)sizeof(W), y, cudaBoundaryModeZero);
    return w;
}

template <typename W> __device__ __forceinline__ void
writePixel(cudaSurfaceObject_t s, int x, int y, W w)
{
    surf2Dwrite(w, s, x * (int)sizeof(W), y, cudaBoundaryModeZero);
}

template <> __device__ __forceinline__ Word16B
readPixel<Word16B>(cudaSurfaceObject_t s, int x, int y)
{
    uint4 v;
    surf2Dread(&v, s, x * 16, y, cudaBoundaryModeZero);
    Word16B w; w.x = v.x; w.y = v.y; w.z = v.z; w.w = v.w;
    return w;
}

template <> __device__ __forceinline__ void
writePixel<Word16B>(cudaSurfaceObject_t s, int x, int y, Word16B w)
{
    surf2Dwrite(make_uint4(w.x, w.y, w.z, w.w), s, x * 16, y, cudaBoundaryModeZero);
}

template <typename W> __device__ __forceinline__ W zeroWord() { return (W)0; }
template <> __device__ __forceinline__ Word16B zeroWord<Word16B>() { return Word16B{0, 0, 0, 0}; }

template <Prec P, typename W> __device__ __forceinline__ uint32_t
rawChan(W w, int i)
{

    constexpr int bits = chanBytes(P) * 8;
    constexpr unsigned long long mask =
        (bits >= 32) ? 0xffffffffull : ((1ull << bits) - 1ull);
    return (uint32_t)((w >> (i * bits)) & (W)mask);
}

template <Prec P> __device__ __forceinline__ uint32_t
rawChanW16(Word16B w, int i)
{
    return (i == 0) ? w.x : (i == 1) ? w.y : (i == 2) ? w.z : w.w;
}

template <Prec P> __device__ __forceinline__ float
rawToFloat(uint32_t raw)
{
    if constexpr (P == Prec::U8)  return (float)raw * (1.0f / 255.0f);
    else if constexpr (P == Prec::U16) return (float)raw * (1.0f / 65535.0f);
    else if constexpr (P == Prec::F16) return __half2float(__ushort_as_half((unsigned short)raw));
    else return __uint_as_float(raw);
}

template <Prec P, typename W> __device__ __forceinline__ uint32_t
chanRaw(W w, int i)
{
    if constexpr (sizeof(W) == 16) return rawChanW16<P>(w, i);
    else                           return rawChan<P, W>(w, i);
}

template <Prec P, Sem S, typename W> __device__ __forceinline__ float4
decode(W w)
{
    const float c0 = rawToFloat<P>(chanRaw<P, W>(w, 0));
    if constexpr (S == Sem::Mono)  return make_float4(c0, c0, c0, 1.0f);
    else if constexpr (S == Sem::Alpha) return make_float4(0.0f, 0.0f, 0.0f, c0);
    else if constexpr (S == Sem::MonoAlpha)
    {
        const float a = rawToFloat<P>(chanRaw<P, W>(w, 1));
        return make_float4(c0, c0, c0, a);
    }
    else if constexpr (S == Sem::RG)
    {
        const float g = rawToFloat<P>(chanRaw<P, W>(w, 1));
        return make_float4(c0, g, 0.0f, 1.0f);
    }
    else if constexpr (S == Sem::BGRA)
    {
        const float g = rawToFloat<P>(chanRaw<P, W>(w, 1));
        const float r = rawToFloat<P>(chanRaw<P, W>(w, 2));
        const float a = rawToFloat<P>(chanRaw<P, W>(w, 3));
        return make_float4(r, g, c0, a);
    }
    else
    {
        const float g = rawToFloat<P>(chanRaw<P, W>(w, 1));
        const float b = rawToFloat<P>(chanRaw<P, W>(w, 2));
        const float a = rawToFloat<P>(chanRaw<P, W>(w, 3));
        return make_float4(c0, g, b, a);
    }
}

__device__ __forceinline__ uint32_t
orderedF32(uint32_t u) { return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }

__device__ __forceinline__ uint32_t
orderedF16(uint32_t u) { return (u & 0x8000u) ? (uint32_t)((~u) & 0xffffu)
                                             : (uint32_t)(u | 0x8000u); }

template <Prec P, typename W> __device__ __forceinline__ void
setRawChan(W& w, int i, uint32_t raw)
{
    if constexpr (sizeof(W) == 16)
    {
        if      (i == 0) w.x = raw;
        else if (i == 1) w.y = raw;
        else if (i == 2) w.z = raw;
        else             w.w = raw;
    }
    else
    {
        constexpr int bits = chanBytes(P) * 8;
        constexpr unsigned long long m =
            (bits >= 32) ? 0xffffffffull : ((1ull << bits) - 1ull);
        const W mask = (W)m;
        const int sh = i * bits;
        w = (W)((w & ~(W)(mask << sh)) | (W)(((W)raw & mask) << sh));
    }
}

template <Prec P> __device__ __forceinline__ uint32_t
floatToRaw(float v)
{
    switch (P)
    {

        case Prec::U8:  return (uint32_t)(v * 255.0f + 0.5f);
        case Prec::U16: return (uint32_t)(v * 65535.0f + 0.5f);
        case Prec::F16: { __half h = __float2half(v); unsigned short u;
                          memcpy(&u, &h, sizeof(u)); return (uint32_t)u; }
        default:        return __float_as_uint(v);
    }
}

PIXIO_HD constexpr int32_t
colourChans(Sem sem)
{
    switch (sem)
    {
        case Sem::RGBA:
        case Sem::BGRA:      return 3;
        case Sem::RG:        return 2;
        case Sem::Mono:
        case Sem::MonoAlpha: return 1;
        default:             return 0;
    }
}

template <Prec P, Sem S, typename W> __device__ __forceinline__ W
scaleColour(W w, float bright)
{
    constexpr int n = colourChans(S);
#pragma unroll
    for (int i = 0; i < n; ++i)
    {
        const uint32_t raw = chanRaw<P, W>(w, i);
        uint32_t out;
        if constexpr (P == Prec::U8 || P == Prec::U16)
            out = (uint32_t)((float)raw * bright + 0.5f);
        else
            out = floatToRaw<P>(rawToFloat<P>(raw) * bright);
        setRawChan<P, W>(w, i, out);
    }
    return w;
}

template <Prec P> __device__ __forceinline__ uint32_t
floatToRawSat(float v)
{
    if constexpr (P == Prec::U8)
        return (uint32_t)(fminf(fmaxf(v, 0.0f), 1.0f) * 255.0f + 0.5f);
    else if constexpr (P == Prec::U16)
        return (uint32_t)(fminf(fmaxf(v, 0.0f), 1.0f) * 65535.0f + 0.5f);
    else if constexpr (P == Prec::F16)
    {
        __half h = __float2half(v);
        unsigned short u;
        memcpy(&u, &h, sizeof(u));
        return (uint32_t)u;
    }
    else
        return __float_as_uint(v);
}

template <Prec P, Sem S, typename W> __device__ __forceinline__ W
encode(float4 c)
{
    W w = zeroWord<W>();
    if constexpr (S == Sem::Mono)
    {
        setRawChan<P, W>(w, 0, floatToRawSat<P>(c.x));
    }
    else if constexpr (S == Sem::Alpha)
    {
        setRawChan<P, W>(w, 0, floatToRawSat<P>(c.w));
    }
    else if constexpr (S == Sem::MonoAlpha)
    {
        setRawChan<P, W>(w, 0, floatToRawSat<P>(c.x));
        setRawChan<P, W>(w, 1, floatToRawSat<P>(c.w));
    }
    else if constexpr (S == Sem::RG)
    {
        setRawChan<P, W>(w, 0, floatToRawSat<P>(c.x));
        setRawChan<P, W>(w, 1, floatToRawSat<P>(c.y));
    }
    else if constexpr (S == Sem::BGRA)
    {
        setRawChan<P, W>(w, 0, floatToRawSat<P>(c.z));
        setRawChan<P, W>(w, 1, floatToRawSat<P>(c.y));
        setRawChan<P, W>(w, 2, floatToRawSat<P>(c.x));
        setRawChan<P, W>(w, 3, floatToRawSat<P>(c.w));
    }
    else
    {
        setRawChan<P, W>(w, 0, floatToRawSat<P>(c.x));
        setRawChan<P, W>(w, 1, floatToRawSat<P>(c.y));
        setRawChan<P, W>(w, 2, floatToRawSat<P>(c.z));
        setRawChan<P, W>(w, 3, floatToRawSat<P>(c.w));
    }
    return w;
}

#endif

PIXIO_HD constexpr int32_t
exactChanBits(Prec p) { return (p == Prec::U8) ? 8 : (p == Prec::F32) ? 32 : 16; }

}

#define PIXIO_DISPATCH_FORMAT(F, CALL)                                                   \
    switch ((F).prec)                                                                     \
    {                                                                                     \
    case pixio::Prec::U8:                                                                 \
        switch ((F).sem)                                                                  \
        {                                                                                 \
        case pixio::Sem::BGRA:      CALL(pixio::Prec::U8, pixio::Sem::BGRA,      uint32_t) \
        case pixio::Sem::RGBA:      CALL(pixio::Prec::U8, pixio::Sem::RGBA,      uint32_t) \
        case pixio::Sem::RG:        CALL(pixio::Prec::U8, pixio::Sem::RG,        uint16_t) \
        case pixio::Sem::MonoAlpha: CALL(pixio::Prec::U8, pixio::Sem::MonoAlpha, uint16_t) \
        case pixio::Sem::Mono:      CALL(pixio::Prec::U8, pixio::Sem::Mono,      uint8_t)  \
        case pixio::Sem::Alpha:     CALL(pixio::Prec::U8, pixio::Sem::Alpha,     uint8_t)  \
        }                                                                                 \
        break;                                                                            \
    case pixio::Prec::U16:                                                                \
        switch ((F).sem)                                                                  \
        {                                                                                 \
        case pixio::Sem::BGRA:      CALL(pixio::Prec::U16, pixio::Sem::BGRA,      uint64_t) \
        case pixio::Sem::RGBA:      CALL(pixio::Prec::U16, pixio::Sem::RGBA,      uint64_t) \
        case pixio::Sem::RG:        CALL(pixio::Prec::U16, pixio::Sem::RG,        uint32_t) \
        case pixio::Sem::MonoAlpha: CALL(pixio::Prec::U16, pixio::Sem::MonoAlpha, uint32_t) \
        case pixio::Sem::Mono:      CALL(pixio::Prec::U16, pixio::Sem::Mono,      uint16_t) \
        case pixio::Sem::Alpha:     CALL(pixio::Prec::U16, pixio::Sem::Alpha,     uint16_t) \
        }                                                                                 \
        break;                                                                            \
    case pixio::Prec::F16:                                                                \
        switch ((F).sem)                                                                  \
        {                                                                                 \
        case pixio::Sem::BGRA:      CALL(pixio::Prec::F16, pixio::Sem::BGRA,      uint64_t) \
        case pixio::Sem::RGBA:      CALL(pixio::Prec::F16, pixio::Sem::RGBA,      uint64_t) \
        case pixio::Sem::RG:        CALL(pixio::Prec::F16, pixio::Sem::RG,        uint32_t) \
        case pixio::Sem::MonoAlpha: CALL(pixio::Prec::F16, pixio::Sem::MonoAlpha, uint32_t) \
        case pixio::Sem::Mono:      CALL(pixio::Prec::F16, pixio::Sem::Mono,      uint16_t) \
        case pixio::Sem::Alpha:     CALL(pixio::Prec::F16, pixio::Sem::Alpha,     uint16_t) \
        }                                                                                 \
        break;                                                                            \
    case pixio::Prec::F32:                                                                \
        switch ((F).sem)                                                                  \
        {                                                                                 \
        case pixio::Sem::BGRA:      CALL(pixio::Prec::F32, pixio::Sem::BGRA,      pixio::Word16B) \
        case pixio::Sem::RGBA:      CALL(pixio::Prec::F32, pixio::Sem::RGBA,      pixio::Word16B) \
        case pixio::Sem::RG:        CALL(pixio::Prec::F32, pixio::Sem::RG,        uint64_t) \
        case pixio::Sem::MonoAlpha: CALL(pixio::Prec::F32, pixio::Sem::MonoAlpha, uint64_t) \
        case pixio::Sem::Mono:      CALL(pixio::Prec::F32, pixio::Sem::Mono,      uint32_t) \
        case pixio::Sem::Alpha:     CALL(pixio::Prec::F32, pixio::Sem::Alpha,     uint32_t) \
        }                                                                                 \
        break;                                                                            \
    }

#endif
