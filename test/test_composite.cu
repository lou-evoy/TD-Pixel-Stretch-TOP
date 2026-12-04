#include "PixelStretchCUDA.h"
#include "PixelIO.h"
#include "Composite.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <vector>
#include <random>

using namespace pixelstretch;

static const int W = 129, H = 65;
static int failures = 0;

static void check(bool ok, const char* what)
{
    printf("  %-4s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++failures;
}

int main()
{
    std::vector<uchar4> in((size_t)W * H);
    { std::mt19937 rng(91);
      for (auto& c : in) c = make_uchar4(rng() & 255, rng() & 255, rng() & 255, 255); }

    cudaChannelFormatDesc cd = cudaCreateChannelDesc<uchar4>();
    cudaArray_t aIn = nullptr, aOut = nullptr;
    cudaMallocArray(&aIn, &cd, W, H, cudaArraySurfaceLoadStore);
    cudaMallocArray(&aOut, &cd, W, H, cudaArraySurfaceLoadStore);
    cudaMemcpy2DToArray(aIn, 0, 0, in.data(), W * 4, W * 4, H, cudaMemcpyHostToDevice);
    cudaResourceDesc rd; memset(&rd, 0, sizeof(rd));
    rd.resType = cudaResourceTypeArray;
    cudaSurfaceObject_t sIn = 0, sOut = 0;
    rd.res.array.array = aIn;  cudaCreateSurfaceObject(&sIn, &rd);
    rd.res.array.array = aOut; cudaCreateSurfaceObject(&sOut, &rd);

    std::vector<float> depth((size_t)W * H);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) depth[(size_t)y * W + x] = (x < W / 2) ? 0.0f : 1.0f;
    cudaChannelFormatDesc dcd = cudaCreateChannelDesc<float>();
    cudaArray_t aDepth = nullptr;
    cudaMallocArray(&aDepth, &dcd, W, H);
    cudaMemcpy2DToArray(aDepth, 0, 0, depth.data(), W * 4, W * 4, H, cudaMemcpyHostToDevice);
    cudaResourceDesc drd; memset(&drd, 0, sizeof(drd));
    drd.resType = cudaResourceTypeArray; drd.res.array.array = aDepth;
    cudaTextureDesc td; memset(&td, 0, sizeof(td));
    td.addressMode[0] = td.addressMode[1] = cudaAddressModeClamp;
    td.filterMode = cudaFilterModePoint;
    td.readMode = cudaReadModeElementType;
    cudaTextureObject_t tDepth = 0;
    cudaCreateTextureObject(&tDepth, &drd, &td, nullptr);

    PixelStretcher ps;
    std::vector<uchar4> out((size_t)W * H);

    auto run = [&](comp::Op op, float mix, bool gate) {
        Params p;
        p.width = W; p.height = H;
        p.fmt.prec = pixio::Prec::U8; p.fmt.sem = pixio::Sem::RGBA;
        p.fmt.nch = 4; p.fmt.bytes = 4;
        p.criterion = Channel::Luminance; p.threshold = 0.5f;
        p.stretchLength = 1.0f;
        p.compositeOp = op; p.compositeMix = mix;
        if (gate)
        {
            p.depthCompare = DepthCompare::Greater;
            p.depthChannel = Channel::Red;
            p.depthValue   = 0.5f;
            p.depthTex.tex = tDepth; p.depthTex.width = W; p.depthTex.height = H;
            p.depthTex.nch = 1; p.depthTex.sem = auxtex::AuxSemantic::Mono;
        }
        const char* err = nullptr;
        ps.process(sIn, sOut, p, 0, &err);
        cudaDeviceSynchronize();
        cudaMemcpy2DFromArray(out.data(), W * 4, aOut, 0, 0, W * 4, H, cudaMemcpyDeviceToHost);
        return err == nullptr;
    };

    auto eqIn = [&]() { return memcmp(out.data(), in.data(), out.size() * 4) == 0; };

    printf("Composite, 8-bit RGBA, %dx%d\n\n", W, H);

    run(comp::Op::Off, 1.0f, false);
    const std::vector<uchar4> fx = out;

    bool anyTransparent = false, anyOpaque = false;
    for (const uchar4& c : fx) { if (c.w == 0) anyTransparent = true; else anyOpaque = true; }
    check(anyTransparent && anyOpaque, "the effect leaves both transparent and opaque pixels");

    bool allMixZero = true;
    for (int i = 1; i < comp::kNumOps; ++i)
    {
        run((comp::Op)i, 0.0f, false);
        if (!eqIn())
        {
            if (allMixZero) printf("       first op failing Mix=0: %s\n", comp::kLabels[i]);
            allMixZero = false;
        }
    }
    check(allMixZero, "Mix = 0 returns the input exactly, for every operation");

    run(comp::Op::Over, 1.0f, false);
    bool over = true;
    for (size_t i = 0; i < out.size(); ++i)
    {
        const uchar4 want = (fx[i].w == 0) ? in[i] : fx[i];
        if (memcmp(&want, &out[i], 4) != 0) { over = false; break; }
    }
    check(over, "Over fills every transparent pixel with the input and keeps the opaque ones");

    run(comp::Op::Off, 1.0f, true);
    bool gateOff = true;
    for (int y = 0; y < H && gateOff; ++y)
        for (int x = 0; x < W / 2; ++x)
            if (memcmp(&in[(size_t)y * W + x], &out[(size_t)y * W + x], 4) != 0)
            { gateOff = false; break; }
    check(gateOff, "a closed depth gate passes the input through untouched when Composite is Off");

    run(comp::Op::Difference, 1.0f, true);
    bool gateBlended = true;
    for (int y = 0; y < H && gateBlended; ++y)
        for (int x = 0; x < W / 2; ++x)
        {
            const uchar4 c = out[(size_t)y * W + x];
            if (c.x > 1 || c.y > 1 || c.z > 1) { gateBlended = false; break; }
        }
    check(gateBlended, "the blend is the last step: it also applies where the depth gate is closed");

    bool everyOpRuns = true;
    for (int i = 0; i < comp::kNumOps; ++i)
        if (!run((comp::Op)i, 1.0f, false)) { everyOpRuns = false; break; }
    check(everyOpRuns, "all 26 operations run without error");

    printf("\n%s (%d failure%s)\n", failures ? "COMPOSITE IS BROKEN" : "COMPOSITE SOUND",
           failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
