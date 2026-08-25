#include "PixelStretchCUDA.h"
#include "PixelIO.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <vector>
#include <random>

using namespace pixelstretch;

static const int W = 160, H = 65;
static int failures = 0;

static bool inMask(int x) { return (x >= 20 && x < 50) || (x >= 90 && x < 120); }

static void check(bool ok, const char* what)
{
    printf("  %-4s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++failures;
}

int main()
{
    std::vector<uchar4> in((size_t)W * H);
    { std::mt19937 rng(23);
      for (auto& c : in) c = make_uchar4(rng() & 255, rng() & 255, rng() & 255, 255); }

    cudaChannelFormatDesc cd = cudaCreateChannelDesc<uchar4>();
    cudaArray_t aIn, aOut;
    cudaMallocArray(&aIn, &cd, W, H, cudaArraySurfaceLoadStore);
    cudaMallocArray(&aOut, &cd, W, H, cudaArraySurfaceLoadStore);
    cudaMemcpy2DToArray(aIn, 0, 0, in.data(), W * 4, W * 4, H, cudaMemcpyHostToDevice);
    cudaResourceDesc rd; memset(&rd, 0, sizeof(rd)); rd.resType = cudaResourceTypeArray;
    cudaSurfaceObject_t sIn = 0, sOut = 0;
    rd.res.array.array = aIn;  cudaCreateSurfaceObject(&sIn, &rd);
    rd.res.array.array = aOut; cudaCreateSurfaceObject(&sOut, &rd);

    std::vector<float> mask((size_t)W * H);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) mask[(size_t)y * W + x] = inMask(x) ? 1.0f : 0.0f;
    cudaChannelFormatDesc mcd = cudaCreateChannelDesc<float>();
    cudaArray_t aMask; cudaMallocArray(&aMask, &mcd, W, H);
    cudaMemcpy2DToArray(aMask, 0, 0, mask.data(), W * 4, W * 4, H, cudaMemcpyHostToDevice);
    cudaResourceDesc mrd; memset(&mrd, 0, sizeof(mrd));
    mrd.resType = cudaResourceTypeArray; mrd.res.array.array = aMask;
    cudaTextureDesc mtd; memset(&mtd, 0, sizeof(mtd));
    mtd.addressMode[0] = mtd.addressMode[1] = cudaAddressModeClamp;
    mtd.filterMode = cudaFilterModePoint;
    mtd.readMode = cudaReadModeElementType;
    cudaTextureObject_t tMask = 0;
    cudaCreateTextureObject(&tMask, &mrd, &mtd, nullptr);

    PixelStretcher ps;
    std::vector<uchar4> out((size_t)W * H);

    auto run = [&](float threshold, bool haveMask, bool confine, Order o) {
        Params p;
        p.width = W; p.height = H;
        p.fmt = { pixio::Prec::U8, pixio::Sem::RGBA, 4, 4 };
        p.criterion = Channel::Luminance;
        p.threshold = threshold;
        p.stretchLength = 1.0f;
        p.confine = confine;
        p.order = o;
        if (haveMask)
        {
            p.maskTex.tex = tMask; p.maskTex.width = W; p.maskTex.height = H;
            p.maskTex.nch = 1; p.maskTex.sem = auxtex::AuxSemantic::Mono;
            p.maskThreshold = 0.5f;
        }
        const char* err = nullptr;
        ps.process(sIn, sOut, p, 0, &err);
        cudaDeviceSynchronize();
        cudaMemcpy2DFromArray(out.data(), W * 4, aOut, 0, 0, W * 4, H, cudaMemcpyDeviceToHost);
        return err == nullptr;
    };

    auto isInput = [&]() { return memcmp(out.data(), in.data(), out.size() * 4) == 0; };

    printf("Confine To Region, 8-bit RGBA, %dx%d, mask = [20,50) [90,120)\n\n", W, H);

    run(1.0f, true, true, Order::Ascending);
    check(isInput(), "Threshold 1, Confine on: raw input");
    run(1.0f, true, false, Order::Ascending);
    check(isInput(), "Threshold 1, Confine off: raw input");
    run(1.0f, false, true, Order::Ascending);
    bool noMaskOn = isInput();
    run(1.0f, false, false, Order::Ascending);
    check(noMaskOn && isInput(), "Threshold 1, no mask: raw input either way");

    run(0.5f, true, true, Order::Ascending);
    const std::vector<uchar4> on = out;
    run(0.5f, true, false, Order::Ascending);
    const std::vector<uchar4> off = out;

    int outsideOn = 0, gapPainted = 0, longestRun = 0, leadPixels = 0, leadInherited = 0;
    for (int y = 0; y < H; ++y)
    {
        int cur = 0;
        for (int x = 0; x < W; ++x)
        {
            const size_t i = (size_t)y * W + x;
            if (inMask(x)) { cur = 0; continue; }
            if (memcmp(&in[i], &on[i], 4) != 0) ++outsideOn;
            if (memcmp(&in[i], &off[i], 4) != 0)
            { ++gapPainted; ++cur; if (cur > longestRun) longestRun = cur; }
            else cur = 0;
        }
        for (int x = 90; x < 120; ++x)
        {
            const size_t i = (size_t)y * W + x;
            if (on[i].w != 0) break;
            ++leadPixels;
            if (off[i].w != 0) ++leadInherited;
        }
    }

    check(outsideOn == 0, "Confine on: outside the mask is always the input");
    printf("       gap pixels painted, Confine off: %d, longest solid run: %d (gap is 40)\n",
           gapPainted, longestRun);
    check(gapPainted > 0, "Confine off: the stretch leaves the mask");
    check(longestRun > 8, "Confine off: the bleed is a solid run, not speckle");
    check(longestRun <= 40, "Confine off: no run is longer than the gap");
    printf("       leading holes of the second section: %d, filled from the first: %d\n",
           leadPixels, leadInherited);
    check(leadPixels > 0 && leadInherited == 0,
          "Confine off: the bleed stops at the next mask section");

    run(0.5f, true, false, Order::Descending);
    int dirDiff = 0;
    for (size_t i = 0; i < out.size(); ++i)
        if (memcmp(&off[i], &out[i], 4) != 0) ++dirDiff;
    printf("       ascending vs descending, Confine off: %d pixels differ\n", dirDiff);
    check(dirDiff > 0, "Confine off: the bleed direction follows Stretch Order");

    printf("\n%s (%d failure%s)\n", failures ? "CONFINE IS BROKEN" : "CONFINE SOUND",
           failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
