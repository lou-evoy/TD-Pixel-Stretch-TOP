#include "PixelStretchCUDA.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace pixelstretch;
static const int W = 160, H = 4;
static const int MASK_END = 80, BRIGHT_X = 10;

int main()
{
    std::vector<uchar4> in((size_t)W * H);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            in[(size_t)y*W + x] = (x == BRIGHT_X) ? make_uchar4(255,255,255,255)
                                                  : make_uchar4(25,25,25,255);

    cudaChannelFormatDesc cd = cudaCreateChannelDesc<uchar4>();
    cudaArray_t aIn, aOut;
    cudaMallocArray(&aIn, &cd, W, H, cudaArraySurfaceLoadStore);
    cudaMallocArray(&aOut, &cd, W, H, cudaArraySurfaceLoadStore);
    cudaMemcpy2DToArray(aIn, 0, 0, in.data(), W*4, W*4, H, cudaMemcpyHostToDevice);
    cudaResourceDesc rd; memset(&rd,0,sizeof(rd)); rd.resType=cudaResourceTypeArray;
    cudaSurfaceObject_t sIn=0,sOut=0;
    rd.res.array.array=aIn;  cudaCreateSurfaceObject(&sIn,&rd);
    rd.res.array.array=aOut; cudaCreateSurfaceObject(&sOut,&rd);

    std::vector<float> m((size_t)W*H);
    for (int y=0;y<H;++y) for (int x=0;x<W;++x) m[(size_t)y*W+x] = (x < MASK_END) ? 1.f : 0.f;
    cudaChannelFormatDesc mcd = cudaCreateChannelDesc<float>();
    cudaArray_t aM; cudaMallocArray(&aM,&mcd,W,H);
    cudaMemcpy2DToArray(aM,0,0,m.data(),W*4,W*4,H,cudaMemcpyHostToDevice);
    cudaResourceDesc r2; memset(&r2,0,sizeof(r2));
    r2.resType=cudaResourceTypeArray; r2.res.array.array=aM;
    cudaTextureDesc t; memset(&t,0,sizeof(t));
    t.addressMode[0]=t.addressMode[1]=cudaAddressModeClamp;
    t.filterMode=cudaFilterModePoint; t.readMode=cudaReadModeElementType;
    cudaTextureObject_t tM=0; cudaCreateTextureObject(&tM,&r2,&t,nullptr);

    PixelStretcher ps;
    std::vector<uchar4> out((size_t)W*H);
    Params p;
    p.width=W; p.height=H;
    p.fmt={pixio::Prec::U8,pixio::Sem::RGBA,4,4};
    p.criterion=Channel::Luminance; p.threshold=0.6f; p.stretchLength=1.f;
    p.fade=true; p.fadeAmount=1.f;
    p.region=RegionMode::Bleed;
    p.maskTex.tex=tM; p.maskTex.width=W; p.maskTex.height=H;
    p.maskTex.nch=1; p.maskTex.sem=auxtex::AuxSemantic::Mono; p.maskThreshold=0.5f;
    const char* err=nullptr;
    ps.process(sIn,sOut,p,0,&err);
    cudaDeviceSynchronize();
    cudaMemcpy2DFromArray(out.data(),W*4,aOut,0,0,W*4,H,cudaMemcpyDeviceToHost);
    if (err) { printf("ERROR %s\n", err); return 1; }

    printf("One bright column at x=%d, mask ends at x=%d, Bleed, fade on\n\n",
           BRIGHT_X, MASK_END);
    printf("  x:      ");
    for (int x = 70; x <= 90; x += 2) printf("%5d", x);
    printf("\n  value:  ");
    for (int x = 70; x <= 90; x += 2) printf("%5d", out[x].x);
    printf("\n\n");

    int worstJump = 0, atX = -1;
    for (int x = BRIGHT_X + 2; x < W; ++x)
    {
        const int a = out[x-1].x, b = out[x].x;
        if (b > a && (b - a) > worstJump) { worstJump = b - a; atX = x; }
    }
    printf("  largest increase anywhere after the bright column: +%d at x=%d\n",
           worstJump, atX);
    const bool ok = worstJump <= 1;
    printf("\n  %s\n", ok ? "FADE IS MONOTONIC ACROSS THE MASK EDGE"
                          : "FADE RESTARTS - the span jumps at the mask edge");
    return ok ? 0 : 1;
}
