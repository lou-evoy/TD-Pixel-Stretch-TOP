#include "PixelStretchCUDA.h"
#include "PixelIO.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <vector>
#include <random>

using namespace pixelstretch;

static const int W = 129, H = 65;
static const int MASK_LO = 40, MASK_HI = 80;
static int failures = 0;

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
        for (int x = 0; x < W; ++x)
            mask[(size_t)y * W + x] = (x >= MASK_LO && x < MASK_HI) ? 1.0f : 0.0f;
    cudaChannelFormatDesc mcd = cudaCreateChannelDesc<float>();
    cudaArray_t aMask;
    cudaMallocArray(&aMask, &mcd, W, H);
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

    auto run = [&](float threshold, bool haveMask, bool confine, bool bleed) {
        Params p;
        p.width = W; p.height = H;
        p.fmt = { pixio::Prec::U8, pixio::Sem::RGBA, 4, 4 };
        p.criterion = Channel::Luminance;
        p.threshold = threshold;
        p.stretchLength = 1.0f;
        p.confine = confine;
        p.bleed = bleed;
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

    printf("Bleed Outside Region, 8-bit RGBA, %dx%d, mask covers x in [%d,%d)\n\n",
           W, H, MASK_LO, MASK_HI);

    run(1.0f, true, true, true);
    check(isInput(), "Threshold 1, Confine on: raw input");

    run(1.0f, true, false, true);
    check(!isInput(), "Threshold 1, Confine off, Bleed on: still stretches (the old look)");

    run(1.0f, true, false, false);
    check(isInput(), "Threshold 1, Confine off, Bleed off: raw input");

    run(1.0f, false, false, true);
    bool noMask = isInput();
    run(1.0f, false, false, false);
    check(noMask && isInput(), "Threshold 1, no mask: raw input either way");

    run(0.5f, true, false, true);
    const std::vector<uchar4> bleedOn = out;
    run(0.5f, true, false, false);

    bool outsideKept = true, insideSame = true, insideMoved = false;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
        {
            const size_t i = (size_t)y * W + x;
            const bool inMask = (x >= MASK_LO && x < MASK_HI);
            if (inMask)
            {
                if (memcmp(&bleedOn[i], &out[i], 4) != 0) insideSame = false;
                if (memcmp(&in[i], &out[i], 4) != 0) insideMoved = true;
            }
            else if (memcmp(&in[i], &out[i], 4) != 0) outsideKept = false;
        }
    check(outsideKept, "Threshold 0.5, Bleed off: every pixel outside the region is the input");
    check(insideSame,  "Threshold 0.5, Bleed off: inside the region is bit-identical to Bleed on");
    check(insideMoved, "Threshold 0.5, Bleed off: the effect still runs inside the region");

    printf("\n%s (%d failure%s)\n", failures ? "BLEED IS BROKEN" : "BLEED SOUND",
           failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
