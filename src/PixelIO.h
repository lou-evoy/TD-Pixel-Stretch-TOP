/* Pixel format handling for the MAIN image input.
 *
 * TouchDesigner hands a TOP's texture over as a cudaArray whose element layout is whatever the
 * upstream TOP produced: 1, 2 or 4 channels, 8/16-bit fixed, 16-bit float or 32-bit float.
 * Surfaces do NO format conversion -- unlike textures, a surface read returns raw bits and the
 * type you read with must match the array's element SIZE exactly. So everything here is
 * organised around the pixel's byte width:
 *
 *     1 B   Mono8, A8
 *     2 B   MonoA8, RG8, Mono16(Fixed|Float), A16(Fixed|Float)
 *     4 B   RGBA8, BGRA8, MonoA16(Fixed|Float), RG16(Fixed|Float), Mono32Float, A32Float
 *     8 B   RGBA16Fixed, RGBA16Float, RG32Float, MonoA32Float
 *    16 B   RGBA32Float
 *
 * A kernel templated on the matching word type reads and writes the pixel without ever
 * interpreting it, which is all a permutation needs. Interpretation is separate: decode() turns
 * a word into RGBA, and sortKeyOf() produces an ORDER-PRESERVING INTEGER for the sort key.
 *
 * Two formats are refused: RGB10A2Fixed and RGB11Float. Both pack channels at bit offsets that
 * do not correspond to any CUDA channel description, so a surface read cannot address them
 * correctly. The aux (depth/mask) path has always refused them for the same reason; refusing
 * them here keeps the failure a clear message instead of scrambled colour.
 */
#ifndef PIXEL_IO_H
#define PIXEL_IO_H

#include "CPlusPlus_Common.h"
#include "cuda_runtime.h"
#ifdef __CUDACC__
#include <cuda_fp16.h>
#endif
#include <cstdint>
#include <cstring>

// The plain helpers below are needed by BOTH sides: the glue (compiled by cl.exe, which has
// never heard of __device__) sizes buffers with them, and the kernels build the key with them.
#ifdef __CUDACC__
#define PIXIO_HD __host__ __device__
#else
#define PIXIO_HD
#endif

namespace pixio {

// Channel precision, which decides both how a channel decodes and how wide an EXACT sort key
// for that channel has to be.
enum class Prec : uint8_t { U8 = 0, U16 = 1, F16 = 2, F32 = 3 };

// Which channels the format actually carries, and what the missing ones should read as.
enum class Sem : uint8_t { RGBA = 0, BGRA = 1, RG = 2, Mono = 3, MonoAlpha = 4, Alpha = 5 };

struct Format
{
    Prec    prec  = Prec::U8;
    Sem     sem   = Sem::BGRA;
    int32_t nch   = 4;   // channels stored per pixel
    int32_t bytes = 4;   // bytes per pixel == the surface element size
};

// Bytes per channel for a precision.
PIXIO_HD constexpr int32_t
chanBytes(Prec p) { return (p == Prec::U8) ? 1 : (p == Prec::F32) ? 4 : 2; }

// Describe a TD pixel format. False means this node cannot handle it.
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

        default: return false;   // RGB10A2Fixed, RGB11Float, Invalid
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

// ---------------------------------------------------------------------------------------
// Raw pixel words. One instantiation per surface element size; the sort moves these without
// looking inside them.
// ---------------------------------------------------------------------------------------
struct Word16B { uint32_t x, y, z, w; };   // RGBA32Float

template <int BYTES> struct WordFor;
template <> struct WordFor<1>  { using type = uint8_t;  };
template <> struct WordFor<2>  { using type = uint16_t; };
template <> struct WordFor<4>  { using type = uint32_t; };
template <> struct WordFor<8>  { using type = uint64_t; };
template <> struct WordFor<16> { using type = Word16B;  };

// Everything from here down touches surfaces and device intrinsics. The host compiler builds
// the TD glue against this header for describe()/Format alone, and knows none of it.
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

// surf2Dread/write have no 16-byte overload; go through the four words.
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

// ---------------------------------------------------------------------------------------
// Channel extraction. rawChan() returns a channel's stored bits; chanF() its value.
// ---------------------------------------------------------------------------------------
// Precision and semantic are TEMPLATE parameters, not arguments. A frame has one format, so
// carrying it in a register only stops the compiler folding the shifts and masks -- and that
// costs real time: measured ~7% slower on the stretcher at 4K than folding it.
template <Prec P, typename W> __device__ __forceinline__ uint32_t
rawChan(W w, int i)
{
    // Channels sit little-endian within the word, so channel i starts at bit i*chanBits.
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

// One stored channel, whatever the word width; the 16-byte word needs its own accessor.
template <Prec P, typename W> __device__ __forceinline__ uint32_t
chanRaw(W w, int i)
{
    if constexpr (sizeof(W) == 16) return rawChanW16<P>(w, i);
    else                           return rawChan<P, W>(w, i);
}

// Decode to RGBA, filling absent channels the way TouchDesigner presents them: a mono format
// reads as grey with alpha 1, an alpha-only format as black with that alpha, RG as R,G,0,1.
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
        return make_float4(r, g, c0, a);          // stored B,G,R,A
    }
    else
    {
        const float g = rawToFloat<P>(chanRaw<P, W>(w, 1));
        const float b = rawToFloat<P>(chanRaw<P, W>(w, 2));
        const float a = rawToFloat<P>(chanRaw<P, W>(w, 3));
        return make_float4(c0, g, b, a);
    }
}

// ---------------------------------------------------------------------------------------
// Order-preserving integer keys.
//
// For fixed point the stored integer IS the order. For floating point, an IEEE bit pattern is
// monotonic in value within a sign, so flipping the sign bit for positives and inverting
// negatives gives an unsigned integer that sorts exactly as the float does -- and unlike
// quantising to 16 bits, it keeps every distinct value distinct, including values above 1.
// ---------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t
orderedF32(uint32_t u) { return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }

__device__ __forceinline__ uint32_t
orderedF16(uint32_t u) { return (u & 0x8000u) ? (uint32_t)((~u) & 0xffffu)
                                             : (uint32_t)(u | 0x8000u); }


// ---------------------------------------------------------------------------------------
// Writing channels back. Only the stretcher needs this: its fade scales the colour while
// leaving alpha alone, so the pixel has to be taken apart and reassembled.
// ---------------------------------------------------------------------------------------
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
        // The fixed-point forms are deliberately "value * scale + 0.5" with no clamp, matching
        // what the 8-bit stretcher always did: the caller only ever scales DOWN, so the result
        // cannot leave the range, and reproducing the arithmetic exactly keeps 8-bit output
        // bit-identical.
        case Prec::U8:  return (uint32_t)(v * 255.0f + 0.5f);
        case Prec::U16: return (uint32_t)(v * 65535.0f + 0.5f);
        case Prec::F16: { __half h = __float2half(v); unsigned short u;
                          memcpy(&u, &h, sizeof(u)); return (uint32_t)u; }
        default:        return __float_as_uint(v);
    }
}

// How many leading channels carry colour. Alpha is never scaled -- fading to black must not
// also fade to transparent, or the effect eats the alpha channel.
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
        default:             return 0;   // Alpha-only: nothing to scale
    }
}

// Multiply the colour channels by 'bright', in the format's own domain.
//
// For fixed point this works on the STORED INTEGER (raw * bright + 0.5), which is exactly what
// the 8-bit path has always computed, so an 8-bit frame comes out bit-identical. For float
// formats it scales the value itself, which is the only thing that makes sense when the value
// may exceed 1.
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

#endif // __CUDACC__

// Bits an exact key needs for a single stored channel of this precision. Host and device both
// use this one -- the host to size buffers, the device to build the field.
PIXIO_HD constexpr int32_t
exactChanBits(Prec p) { return (p == Prec::U8) ? 8 : (p == Prec::F32) ? 32 : 16; }

} // namespace pixio


// ---------------------------------------------------------------------------------------
// Format dispatch.
//
// Turns a runtime pixio::Format into the one (precision, semantic, word) triple the kernels
// should be instantiated for, so every shift, mask and channel count inside them is a compile
// time constant. CALL(P, S, WORD) must RETURN -- there is no fallthrough.
//
// The word type is not free to choose: it must match the surface element size exactly, which
// is channels * bytes-per-channel.
// ---------------------------------------------------------------------------------------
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

#endif // PIXEL_IO_H
