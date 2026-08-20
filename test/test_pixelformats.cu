/* Every pixel format TouchDesigner can hand this node, end to end.
 *
 * The stretch is not a permutation, so the checks are different from the sorter's -- these are
 * the invariants that must hold in EVERY format, and each one fails loudly if a frame is read or
 * written at the wrong element size:
 *
 *   identity   threshold 1 (everything survives) with no stretch must return the frame
 *              bit-for-bit. This is the read/write round trip.
 *   bypass     must return the frame bit-for-bit.
 *   provenance with a real threshold, every output pixel is either transparent or a pixel that
 *              actually appears on that input line -- bit-for-bit. Reinterpret the format and
 *              the colours stop being input colours.
 *   fade 0     fading by zero must equal not fading at all, which pins the colour-scaling path
 *              (raw * 1.0 + 0.5 must return raw in fixed point, v * 1.0f must return v in float).
 *
 * The two packed formats must be REFUSED, not mangled.
 */
#include "PixelStretchCUDA.h"
#include "PixelIO.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include <set>
#include <random>

using namespace pixelstretch;
using TD::OP_PixelFormat;

static int failures = 0;

struct Case { OP_PixelFormat pf; const char* name; };

static const Case kCases[] = {
    { OP_PixelFormat::BGRA8Fixed,   "BGRA8Fixed"   },
    { OP_PixelFormat::RGBA8Fixed,   "RGBA8Fixed"   },
    { OP_PixelFormat::RGBA16Fixed,  "RGBA16Fixed"  },
    { OP_PixelFormat::RGBA16Float,  "RGBA16Float"  },
    { OP_PixelFormat::RGBA32Float,  "RGBA32Float"  },
    { OP_PixelFormat::RG8Fixed,     "RG8Fixed"     },
    { OP_PixelFormat::RG16Fixed,    "RG16Fixed"    },
    { OP_PixelFormat::RG16Float,    "RG16Float"    },
    { OP_PixelFormat::RG32Float,    "RG32Float"    },
    { OP_PixelFormat::Mono8Fixed,   "Mono8Fixed"   },
    { OP_PixelFormat::Mono16Fixed,  "Mono16Fixed"  },
    { OP_PixelFormat::Mono16Float,  "Mono16Float"  },
    { OP_PixelFormat::Mono32Float,  "Mono32Float"  },
    { OP_PixelFormat::A8Fixed,      "A8Fixed"      },
    { OP_PixelFormat::A16Fixed,     "A16Fixed"     },
    { OP_PixelFormat::A16Float,     "A16Float"     },
    { OP_PixelFormat::A32Float,     "A32Float"     },
    { OP_PixelFormat::MonoA8Fixed,  "MonoA8Fixed"  },
    { OP_PixelFormat::MonoA16Fixed, "MonoA16Fixed" },
    { OP_PixelFormat::MonoA16Float, "MonoA16Float" },
    { OP_PixelFormat::MonoA32Float, "MonoA32Float" },
};

static bool channelDesc(const pixio::Format& f, cudaChannelFormatDesc& cd)
{
    const int bits = pixio::chanBytes(f.prec) * 8;
    const cudaChannelFormatKind kind =
        (f.prec == pixio::Prec::U8 || f.prec == pixio::Prec::U16)
            ? cudaChannelFormatKindUnsigned : cudaChannelFormatKindFloat;
    switch (f.nch)
    {
        case 1: cd = cudaCreateChannelDesc(bits, 0, 0, 0, kind); return true;
        case 2: cd = cudaCreateChannelDesc(bits, bits, 0, 0, kind); return true;
        case 4: cd = cudaCreateChannelDesc(bits, bits, bits, bits, kind); return true;
        default: return false;
    }
}

struct Surf
{
    cudaArray_t arr = nullptr;
    cudaSurfaceObject_t s = 0;
    bool make(const cudaChannelFormatDesc& cd, int W, int H)
    {
        if (cudaMallocArray(&arr, &cd, W, H, cudaArraySurfaceLoadStore) != cudaSuccess) return false;
        cudaResourceDesc rd; memset(&rd, 0, sizeof(rd));
        rd.resType = cudaResourceTypeArray; rd.res.array.array = arr;
        return cudaCreateSurfaceObject(&s, &rd) == cudaSuccess;
    }
    void free() { if (s) cudaDestroySurfaceObject(s); if (arr) cudaFreeArray(arr); }
};

static bool runCase(const Case& c, int W, int H)
{
    pixio::Format f;
    if (!pixio::describe(c.pf, f)) { printf("  %-14s describe() refused it\n", c.name); return false; }
    const int px = f.bytes;
    const size_t bytes = (size_t)W * H * px;

    std::vector<uint8_t> in(bytes);
    std::mt19937 rng(31337u ^ (unsigned)c.pf);
    if (f.prec == pixio::Prec::U8 || f.prec == pixio::Prec::U16)
        for (auto& b : in) b = (uint8_t)(rng() & 255);
    else if (f.prec == pixio::Prec::F16)
        for (size_t i = 0; i < bytes; i += 2)
        { float v = (float)(rng() % 3001) / 1000.0f; __half h = __float2half(v);
          uint16_t u; memcpy(&u, &h, 2); memcpy(&in[i], &u, 2); }
    else
        for (size_t i = 0; i < bytes; i += 4)
        { float v = (float)(rng() % 300001) / 1000.0f; memcpy(&in[i], &v, 4); }

    cudaChannelFormatDesc cd;
    if (!channelDesc(f, cd)) { printf("  %-14s no channel desc\n", c.name); return false; }
    Surf sIn, sOut;
    if (!sIn.make(cd, W, H) || !sOut.make(cd, W, H))
    { printf("  %-14s surface alloc failed\n", c.name); return false; }
    cudaMemcpy2DToArray(sIn.arr, 0, 0, in.data(), W * px, W * px, H, cudaMemcpyHostToDevice);

    PixelStretcher st;
    std::vector<uint8_t> out(bytes);
    const char* err = nullptr;

    auto run = [&](Params p) -> bool {
        p.width = W; p.height = H; p.fmt = f;
        err = nullptr;
        cudaError_t r = st.process(sIn.s, sOut.s, p, 0, &err);
        cudaDeviceSynchronize();
        if (r != cudaSuccess || err)
        { printf("  %-14s process failed: %s\n", c.name, err ? err : cudaGetErrorString(r)); return false; }
        cudaMemcpy2DFromArray(out.data(), W * px, sOut.arr, 0, 0, W * px, H, cudaMemcpyDeviceToHost);
        return true;
    };

    // identity: everything survives, nothing stretches
    Params id; id.threshold = 1.0f; id.stretchLength = 0.0f; id.fade = false;
    if (!run(id)) { sIn.free(); sOut.free(); return false; }
    const bool identity = (memcmp(in.data(), out.data(), bytes) == 0);

    // bypass
    Params byp; byp.bypass = true;
    if (!run(byp)) { sIn.free(); sOut.free(); return false; }
    const bool bypassOk = (memcmp(in.data(), out.data(), bytes) == 0);

    // provenance: every output pixel is transparent or an input pixel from the same line
    Params pr; pr.threshold = 0.5f; pr.stretchLength = 1.0f; pr.fade = false;
    if (!run(pr)) { sIn.free(); sOut.free(); return false; }
    bool provenance = true;
    std::vector<uint8_t> zero((size_t)px, 0);
    for (int y = 0; y < H && provenance; ++y)
    {
        std::set<std::vector<uint8_t>> line;
        for (int x = 0; x < W; ++x)
        {
            const uint8_t* p = &in[((size_t)y * W + x) * px];
            line.insert(std::vector<uint8_t>(p, p + px));
        }
        for (int x = 0; x < W; ++x)
        {
            const uint8_t* p = &out[((size_t)y * W + x) * px];
            std::vector<uint8_t> v(p, p + px);
            if (v != zero && line.find(v) == line.end()) { provenance = false; break; }
        }
    }

    // fading by zero must equal not fading
    Params nf; nf.threshold = 0.5f; nf.stretchLength = 1.0f; nf.fade = false;
    if (!run(nf)) { sIn.free(); sOut.free(); return false; }
    std::vector<uint8_t> noFade = out;
    Params f0; f0.threshold = 0.5f; f0.stretchLength = 1.0f; f0.fade = true; f0.fadeAmount = 0.0f;
    if (!run(f0)) { sIn.free(); sOut.free(); return false; }
    const bool fadeZero = (noFade == out);

    printf("  %-14s %2d B/px  %-9s %-11s %-11s %s\n", c.name, px,
           identity ? "identity" : "IDENTITY!",
           bypassOk ? "bypass" : "BYPASS!",
           provenance ? "provenance" : "PROVENANCE!",
           fadeZero ? "fade0" : "FADE0!");

    sIn.free(); sOut.free();
    return identity && bypassOk && provenance && fadeZero;
}

int main()
{
    const int W = 197, H = 43;
    printf("Pixel Stretch, every supported format (%dx%d)\n\n", W, H);
    for (const Case& c : kCases)
        if (!runCase(c, W, H)) ++failures;

    printf("\nthe two packed formats must be refused, not mangled:\n");
    for (OP_PixelFormat pf : { OP_PixelFormat::RGB10A2Fixed, OP_PixelFormat::RGB11Float })
    {
        pixio::Format f;
        const bool refused = !pixio::describe(pf, f);
        printf("  %-14s %s\n", (pf == OP_PixelFormat::RGB10A2Fixed) ? "RGB10A2Fixed" : "RGB11Float",
               refused ? "refused" : "ACCEPTED -- WRONG");
        if (!refused) ++failures;
    }

    printf("\n%s (%d failure%s)\n", failures ? "FORMAT SUPPORT IS BROKEN" : "ALL FORMATS SOUND",
           failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
