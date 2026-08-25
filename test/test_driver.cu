#include "PixelStretchCUDA.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <vector>
#include <random>

using namespace pixelstretch;

static const int W = 160, H = 24;
static int failures = 0;

static void check(bool ok, const char* what)
{
    printf("  %-4s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++failures;
}

static cudaTextureObject_t makeTex(const std::vector<float>& v, int w, int h)
{
    cudaChannelFormatDesc cd = cudaCreateChannelDesc<float>();
    cudaArray_t a; cudaMallocArray(&a, &cd, w, h);
    cudaMemcpy2DToArray(a, 0, 0, v.data(), (size_t)w*4, (size_t)w*4, h, cudaMemcpyHostToDevice);
    cudaResourceDesc rd; memset(&rd,0,sizeof(rd));
    rd.resType = cudaResourceTypeArray; rd.res.array.array = a;
    cudaTextureDesc td; memset(&td,0,sizeof(td));
    td.addressMode[0] = td.addressMode[1] = cudaAddressModeClamp;
    td.filterMode = cudaFilterModePoint;
    td.readMode = cudaReadModeElementType;
    cudaTextureObject_t t = 0; cudaCreateTextureObject(&t, &rd, &td, nullptr);
    return t;
}

int main()
{
    std::vector<uchar4> in((size_t)W * H);
    { std::mt19937 rng(17);
      for (auto& c : in) c = make_uchar4(rng() & 255, rng() & 255, rng() & 255, 255); }

    cudaChannelFormatDesc cd = cudaCreateChannelDesc<uchar4>();
    cudaArray_t aIn, aOut;
    cudaMallocArray(&aIn, &cd, W, H, cudaArraySurfaceLoadStore);
    cudaMallocArray(&aOut, &cd, W, H, cudaArraySurfaceLoadStore);
    cudaMemcpy2DToArray(aIn, 0, 0, in.data(), W*4, W*4, H, cudaMemcpyHostToDevice);
    cudaResourceDesc rd; memset(&rd,0,sizeof(rd)); rd.resType = cudaResourceTypeArray;
    cudaSurfaceObject_t sIn = 0, sOut = 0;
    rd.res.array.array = aIn;  cudaCreateSurfaceObject(&sIn, &rd);
    rd.res.array.array = aOut; cudaCreateSurfaceObject(&sOut, &rd);

    std::vector<float> white((size_t)W*H, 1.0f), black((size_t)W*H, 0.0f);
    std::vector<float> step((size_t)W*H), ramp((size_t)W*H), tiny(16*4);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
        {
            step[(size_t)y*W + x] = (x >= W/2) ? 1.0f : 0.0f;
            ramp[(size_t)y*W + x] = (float)x / (float)(W - 1);
        }
    for (int y = 0; y < 4; ++y)
        for (int x = 0; x < 16; ++x) tiny[(size_t)y*16 + x] = (x >= 8) ? 1.0f : 0.0f;

    cudaTextureObject_t tWhite = makeTex(white, W, H);
    cudaTextureObject_t tBlack = makeTex(black, W, H);
    cudaTextureObject_t tStep  = makeTex(step,  W, H);
    cudaTextureObject_t tRamp  = makeTex(ramp,  W, H);
    cudaTextureObject_t tTiny  = makeTex(tiny,  16, 4);

    PixelStretcher ps;
    std::vector<uchar4> out((size_t)W*H);

    auto run = [&](cudaTextureObject_t drv, int dw, int dh, float mix, float thr) {
        Params p;
        p.width = W; p.height = H;
        p.fmt = { pixio::Prec::U8, pixio::Sem::RGBA, 4, 4 };
        p.criterion = Channel::Luminance;
        p.threshold = thr;
        p.stretchLength = 1.0f;
        if (drv)
        {
            p.driverTex.tex = drv; p.driverTex.width = dw; p.driverTex.height = dh;
            p.driverTex.nch = 1; p.driverTex.sem = auxtex::AuxSemantic::Mono;
        }
        p.driverMix = mix;
        const char* err = nullptr;
        ps.process(sIn, sOut, p, 0, &err);
        cudaDeviceSynchronize();
        cudaMemcpy2DFromArray(out.data(), W*4, aOut, 0, 0, W*4, H, cudaMemcpyDeviceToHost);
        return err == nullptr;
    };

    auto isInput = [&]() { return memcmp(out.data(), in.data(), out.size()*4) == 0; };

    printf("Driver TOP, stretcher, %dx%d\n\n", W, H);

    run(0, 0, 0, 1.0f, 0.5f);
    const std::vector<uchar4> plain = out;
    check(!isInput(), "no driver: the stretch still happens");

    run(tWhite, W, H, 1.0f, 0.5f);
    check(isInput(), "driver all white, mix 1: everything survives, input unchanged");

    run(tBlack, W, H, 1.0f, 0.5f);
    bool allClear = true;
    for (const uchar4& c : out) if (c.w != 0) { allClear = false; break; }
    check(allClear, "driver all black, mix 1: nothing survives, output fully transparent");

    run(tStep, W, H, 1.0f, 0.5f);
    int leftOpaque = 0, rightKept = 0;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
        {
            const size_t i = (size_t)y*W + x;
            if (x < W/2) { if (out[i].w != 0) ++leftOpaque; }
            else if (memcmp(&in[i], &out[i], 4) == 0) ++rightKept;
        }
    check(rightKept == (W/2) * H,
          "driver = step, mix 1: every pixel the driver lights up survives as itself");
    printf("       left half opaque pixels: %d of %d\n", leftOpaque, (W/2) * H);

    run(tWhite, W, H, 0.0f, 0.5f);
    check(memcmp(out.data(), plain.data(), out.size()*4) == 0,
          "driver connected, mix 0: identical to no driver");

    run(tRamp, W, H, 0.0f, 0.5f);
    const std::vector<uchar4> m0 = out;
    run(tRamp, W, H, 0.5f, 0.5f);
    const std::vector<uchar4> m5 = out;
    run(tRamp, W, H, 1.0f, 0.5f);
    const std::vector<uchar4> m1 = out;
    const bool crossfades = memcmp(m0.data(), m5.data(), m0.size()*4) != 0
                         && memcmp(m5.data(), m1.data(), m0.size()*4) != 0
                         && memcmp(m0.data(), m1.data(), m0.size()*4) != 0;
    check(crossfades, "ramp driver at mix 0, 0.5 and 1 gives three different results");

    run(tTiny, 16, 4, 1.0f, 0.5f);
    int tinyKept = 0;
    for (int y = 0; y < H; ++y)
        for (int x = W/2; x < W; ++x)
            if (memcmp(&in[(size_t)y*W + x], &out[(size_t)y*W + x], 4) == 0) ++tinyKept;
    check(tinyKept == (W/2) * H, "a 16x4 driver upscales to the frame and gates the same way");

    printf("\n%s (%d failure%s)\n", failures ? "DRIVER IS BROKEN" : "DRIVER SOUND",
           failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
