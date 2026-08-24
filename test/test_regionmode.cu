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

    auto run = [&](float threshold, bool haveMask, RegionMode mode) {
        Params p;
        p.width = W; p.height = H;
        p.fmt = { pixio::Prec::U8, pixio::Sem::RGBA, 4, 4 };
        p.criterion = Channel::Luminance;
        p.threshold = threshold;
        p.stretchLength = 1.0f;
        p.region = mode;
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

    printf("Region Mode, 8-bit RGBA, %dx%d, mask = two stripes [20,50) [90,120)\n\n", W, H);

    run(1.0f, true, RegionMode::Confine);
    check(isInput(), "Threshold 1, Confine Region: raw input");
    run(1.0f, true, RegionMode::Bleed);
    check(isInput(), "Threshold 1, Bleed Outside Regions: raw input");
    run(1.0f, true, RegionMode::HoldEdge);
    check(!isInput(), "Threshold 1, Hold Mask Edge: holds the edge, as before");

    int bad = 0;
    for (RegionMode m : { RegionMode::Confine, RegionMode::Bleed, RegionMode::HoldEdge })
    { run(1.0f, false, m); if (!isInput()) ++bad; }
    check(bad == 0, "Threshold 1, no mask: raw input in every mode");

    run(0.5f, true, RegionMode::Bleed);
    const std::vector<uchar4> bleed = out;
    run(0.5f, true, RegionMode::HoldEdge);
    const std::vector<uchar4> hold = out;
    run(0.5f, true, RegionMode::Confine);
    const std::vector<uchar4> confine = out;

    int outsideConfine = 0, gapPainted = 0, longestRun = 0;
    int leadInherited = 0, leadPixels = 0;
    for (int y = 0; y < H; ++y)
    {
        int cur = 0;
        for (int x = 0; x < W; ++x)
        {
            const size_t i = (size_t)y * W + x;
            if (inMask(x)) { cur = 0; continue; }
            if (memcmp(&in[i], &confine[i], 4) != 0) ++outsideConfine;
            if (memcmp(&in[i], &bleed[i], 4) != 0)
            { ++gapPainted; ++cur; if (cur > longestRun) longestRun = cur; }
            else cur = 0;
        }
        for (int x = 90; x < 120; ++x)
        {
            const size_t i = (size_t)y * W + x;
            if (confine[i].w != 0) break;
            ++leadPixels;
            if (bleed[i].w != 0) ++leadInherited;
        }
    }

    check(outsideConfine == 0, "Confine Region: outside the mask is always the input");
    printf("       gap pixels Bleed painted: %d, longest solid run: %d (gap is 40)\n",
           gapPainted, longestRun);
    check(gapPainted > 0, "Threshold 0.5, Bleed: the stretch leaves the mask");
    check(longestRun > 8, "Threshold 0.5, Bleed: the bleed is a solid run, not speckle");
    check(longestRun <= 40, "Threshold 0.5, Bleed: no run is longer than the gap");
    printf("       leading holes of the second section: %d, filled from the first: %d\n",
           leadPixels, leadInherited);
    check(leadPixels > 0 && leadInherited == 0,
          "Bleed stops at the next mask section, it does not seed it");

    int holdEdgeGap = 0;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            if (!inMask(x) && memcmp(&in[(size_t)y * W + x],
                                     &hold[(size_t)y * W + x], 4) != 0) ++holdEdgeGap;
    printf("       gap pixels Hold Mask Edge painted: %d\n", holdEdgeGap);

    printf("\n%s (%d failure%s)\n", failures ? "REGION MODE IS BROKEN" : "REGION MODE SOUND",
           failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
