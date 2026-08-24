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

    printf("Region Mode, 8-bit RGBA, %dx%d, mask = two stripes\n\n", W, H);

    for (RegionMode m : { RegionMode::Confine, RegionMode::Bleed, RegionMode::HoldEdge })
    { run(1.0f, false, m); if (!isInput()) failures += 100; }
    check(failures < 100, "Threshold 1, no mask: raw input in every mode");

    run(0.0f, true, RegionMode::Bleed);
    check(isInput(), "Threshold 0, Bleed Outside Regions: raw input");

    bool everClear = false;
    for (float thr : { 0.0f, 0.25f, 0.5f, 0.75f, 1.0f })
    {
        run(thr, true, RegionMode::Bleed);
        for (const uchar4& c : out) if (c.w == 0) { everClear = true; break; }
    }
    check(!everClear, "Bleed Outside Regions never punches a hole in an opaque input");

    int confineOutside = 0, bleedOutside = 0, holdOutside = 0;
    int bleedVsHold = 0, holdClear = 0, filledFromInput = 0;
    for (float thr : { 0.25f, 0.5f, 0.75f })
    {
        run(thr, true, RegionMode::Confine);
        const std::vector<uchar4> confine = out;
        run(thr, true, RegionMode::Bleed);
        const std::vector<uchar4> bleed = out;
        run(thr, true, RegionMode::HoldEdge);
        const std::vector<uchar4> hold = out;

        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
            {
                const size_t i = (size_t)y * W + x;
                if (hold[i].w == 0)
                {
                    ++holdClear;
                    if (memcmp(&in[i], &bleed[i], 4) == 0) ++filledFromInput;
                }
                else if (memcmp(&bleed[i], &hold[i], 4) != 0) ++bleedVsHold;

                if (!inMask(x))
                {
                    if (memcmp(&in[i], &confine[i], 4) != 0) ++confineOutside;
                    if (memcmp(&in[i], &bleed[i], 4) != 0)   ++bleedOutside;
                    if (memcmp(&in[i], &hold[i], 4) != 0)    ++holdOutside;
                }
            }
    }

    check(confineOutside == 0, "Confine Region: outside the mask is always the input");
    check(bleedOutside > 0,    "Bleed Outside Regions: the stretch reaches outside the mask");
    check(holdOutside > 0,     "Hold Mask Edge: the stretch reaches outside the mask");
    check(bleedVsHold == 0,
          "Bleed matches Hold Mask Edge everywhere Hold Mask Edge is opaque");
    printf("       transparent in Hold Mask Edge: %d, of which Bleed shows the input: %d\n",
           holdClear, filledFromInput);
    check(holdClear > 0 && filledFromInput == holdClear,
          "Bleed is Hold Mask Edge with the input showing through its transparency");

    run(0.5f, true, RegionMode::Confine);
    { int clear = 0, outside = 0;
      for (int y = 0; y < H; ++y)
          for (int x = 0; x < W; ++x)
          {
              const uchar4 c = out[(size_t)y * W + x];
              if (c.w == 0) { ++clear; if (!inMask(x)) ++outside; }
          }
      check(clear > 0 && outside == 0,
            "Confine Region: transparency only ever appears inside the mask"); }

    printf("\n%s (%d failure%s)\n", failures ? "REGION MODE IS BROKEN" : "REGION MODE SOUND",
           failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
