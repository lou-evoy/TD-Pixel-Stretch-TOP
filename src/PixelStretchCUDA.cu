/* Pixel Stretch — CUDA kernels.
 * validated: CUDA 13.3.33, CUB 3.3 (CCCL); fat binary Turing..Blackwell.
 * per line, forward-fill last survivor's color over sub-threshold pixels via a
 * segmented inclusive scan (no sort). line-order k: line=k/L, pos=k%L.
 * pipeline: ingest -> InclusiveScan -> write.
 */

#include "PixelStretchCUDA.h"
#include "CudaCheck.h"

#include "device_launch_parameters.h"
#include <cub/device/device_scan.cuh>
#include <thrust/iterator/reverse_iterator.h>
#include <algorithm>

namespace pixelstretch {

// scan element (uint16): bit15 segHead, bit14 valid, bits0..13 within-line pos (14 bits,
// which covers kMaxDim = 16384).
//
// The survivor's COLOUR is deliberately not carried through the scan. Only its position is,
// and the write kernel fetches the colour from the input surface at that position: one
// texture-cached read (consecutive pixels share a survivor, so it is nearly always a hit)
// instead of pushing 6 extra bytes per pixel through every scan. The scan is the node's
// dominant stage and it is bandwidth-bound, so this is the single biggest win available —
// measured on an RTX 5060 at 4K, cub::DeviceScan::InclusiveScan drops from 0.481 ms with a
// uint64 element to 0.101 ms with a uint16 one, and the scan buffers shrink 4x.
static constexpr uint16_t SEG = (uint16_t)(1u << 15);
static constexpr uint16_t VAL = (uint16_t)(1u << 14);
static constexpr uint16_t POS_MASK = (uint16_t)0x3FFFu;

static __host__ __device__ __forceinline__
uint16_t packElem(bool segHead, bool valid, uint32_t pos)
{
    return (uint16_t)((segHead ? SEG : (uint16_t)0) | (valid ? VAL : (uint16_t)0)
                      | (uint16_t)(pos & POS_MASK));
}

// segmented-scan combine: right survivor wins, else carry left; new segment blocks carry
struct StretchOp
{
    __host__ __device__ __forceinline__
    uint16_t operator()(uint16_t a, uint16_t b) const
    {
        uint16_t seg = (uint16_t)((a | b) & SEG);
        uint16_t vp;
        if (b & SEG)            vp = (uint16_t)(b & (uint16_t)~SEG);  // new segment: ignore left
        else if (b & VAL)       vp = (uint16_t)(b & (uint16_t)~SEG);  // right is a survivor
        else                    vp = (uint16_t)(a & (uint16_t)~SEG);  // carry left
        return (uint16_t)(seg | vp);
    }
};

// Packed RGBA of the survivor at within-line position 'survivorPos' on line 'line'.
static __device__ __forceinline__ uint32_t
survivorColor(cudaSurfaceObject_t inSurf, int line, int survivorPos, Axis axis)
{
    int sx, sy;
    if (axis == Axis::Horizontal) { sx = survivorPos; sy = line; }
    else                          { sx = line;        sy = survivorPos; }
    uchar4 c;
    surf2Dread(&c, inSurf, sx * (int)sizeof(uchar4), sy, cudaBoundaryModeZero);
    return (uint32_t)c.x | ((uint32_t)c.y << 8) | ((uint32_t)c.z << 16) | ((uint32_t)c.w << 24);
}

// backward scan: same format/op, segHead at line end + reverse iterators -> next survivor

static __host__ __device__ __forceinline__ int divUp(int a, int b)
{
    return (a + b - 1) / b;
}

static __device__ __forceinline__ void lineOrderToXY(
    int k, int width, int height, Axis axis, int& x, int& y)
{
    if (axis == Axis::Horizontal) { y = k / width;  x = k - y * width;  }
    else                          { x = k / height; y = k - x * height; }
}

static __device__ __forceinline__ float4 toRGBA(uchar4 c, bool bgra)
{
    float r, g, b, a;
    if (bgra) { b = c.x; g = c.y; r = c.z; a = c.w; }
    else      { r = c.x; g = c.y; b = c.z; a = c.w; }
    const float inv = 1.0f / 255.0f;
    return make_float4(r * inv, g * inv, b * inv, a * inv);
}

// criterion scalar [0,1] (Rec.709 luma, HSV)
static __device__ __forceinline__ float channelValue(float4 c, Channel chan)
{
    switch (chan)
    {
        case Channel::Red:        return c.x;
        case Channel::Green:      return c.y;
        case Channel::Blue:       return c.z;
        case Channel::Alpha:      return c.w;
        case Channel::Value:      return fmaxf(c.x, fmaxf(c.y, c.z));
        case Channel::Saturation:
        {
            float mx = fmaxf(c.x, fmaxf(c.y, c.z));
            float mn = fminf(c.x, fminf(c.y, c.z));
            return (mx <= 0.0f) ? 0.0f : (mx - mn) / mx;
        }
        case Channel::Hue:
        {
            float mx = fmaxf(c.x, fmaxf(c.y, c.z));
            float mn = fminf(c.x, fminf(c.y, c.z));
            float d  = mx - mn;
            if (d < 1e-6f) return 0.0f;
            float h;
            if      (mx == c.x) h = fmodf((c.y - c.z) / d, 6.0f);
            else if (mx == c.y) h = (c.z - c.x) / d + 2.0f;
            else                h = (c.x - c.y) / d + 4.0f;
            h *= (1.0f / 6.0f);
            if (h < 0.0f) h += 1.0f;
            return h;
        }
        case Channel::Luminance:
        default:                  return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
    }
}

// Depth test against the aux depth texture. No texture / Off => everything passes.
static __device__ __forceinline__ bool depthPasses(
    const auxtex::AuxTex& t, DepthCompare cmp, Channel chan,
    float value, float tol, float lo, float hi, int x, int y, int W, int H)
{
    if (t.tex == 0 || cmp == DepthCompare::Off) return true;
    float d = channelValue(auxtex::auxSample(t, x, y, W, H), chan);
    switch (cmp)
    {
        case DepthCompare::Less:    return d <  value;
        case DepthCompare::Greater: return d >  value;
        case DepthCompare::Equal:   return fabsf(d - value) <= tol;
        case DepthCompare::Range:   return (d >= lo) && (d <= hi);
        default:                    return true;
    }
}

// 0. Region membership per pixel: depth comparison AND mask threshold. Only launched when
//    at least one of the two aux inputs is active; otherwise the region is "everywhere"
//    and the pointer passed downstream is null.
__global__ void regionKernel(
    int width, int height, Axis axis,
    auxtex::AuxTex depthTex, DepthCompare depthCmp, Channel depthChan,
    float depthValue, float depthTol, float depthMin, float depthMax,
    auxtex::AuxTex maskTex, float maskThreshold, uint8_t* __restrict__ region)
{
    int N = width * height;
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < N; k += gridDim.x * blockDim.x)
    {
        int x, y;
        lineOrderToXY(k, width, height, axis, x, y);

        bool ok = depthPasses(depthTex, depthCmp, depthChan,
                              depthValue, depthTol, depthMin, depthMax, x, y, width, height);
        if (ok && maskTex.tex != 0)
            ok = auxtex::auxMaskValue(
                     auxtex::auxSample(maskTex, x, y, width, height)) > maskThreshold;

        region[k] = ok ? 1u : 0u;
    }
}

// 1. read pixel, test threshold, emit scan element
//    Only in-region pixels may survive. With 'confine' the scan also gets a segment head
//    at every region edge, so a fill can never cross out of (or into) the region.
__global__ void ingestKernel(
    cudaSurfaceObject_t inSurf, int width, int height, Axis axis, bool bgra,
    Channel criterion, int keptThreshInt, bool wantFwd, bool wantBack,
    const uint8_t* __restrict__ region, bool confine,
    // Bleed mode needs only THIS pixel's region membership, never its neighbours', so it
    // is computed inline here and the separate regionKernel pass is skipped entirely.
    // 'inlineRegion' is false when region[] was precomputed (confine, which needs
    // neighbours) or when no aux input is active at all.
    bool inlineRegion,
    auxtex::AuxTex depthTex, DepthCompare depthCmp, Channel depthChan,
    float depthValue, float depthTol, float depthMin, float depthMax,
    auxtex::AuxTex maskTex, float maskThreshold,
    uint16_t* __restrict__ scan, uint16_t* __restrict__ scanBack)
{
    int N = width * height;
    int L = (axis == Axis::Horizontal) ? width : height;
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < N; k += gridDim.x * blockDim.x)
    {
        int x, y;
        lineOrderToXY(k, width, height, axis, x, y);

        uchar4 c;
        surf2Dread(&c, inSurf, x * (int)sizeof(uchar4), y, cudaBoundaryModeZero);

        // survive when criterion byte > keptThreshInt (host-mapped from threshold)
        float crit = channelValue(toRGBA(c, bgra), criterion);
        int critByte = (int)(fminf(fmaxf(crit, 0.0f), 1.0f) * 255.0f + 0.5f);
        int pos = k - (k / L) * L;

        bool inRegion;
        if (inlineRegion)
        {
            inRegion = depthPasses(depthTex, depthCmp, depthChan,
                                   depthValue, depthTol, depthMin, depthMax,
                                   x, y, width, height);
            if (inRegion && maskTex.tex != 0)
                inRegion = auxtex::auxMaskValue(
                               auxtex::auxSample(maskTex, x, y, width, height)) > maskThreshold;
        }
        else
        {
            inRegion = (region == nullptr) || (region[k] != 0u);
        }
        bool survive  = inRegion && (critByte > keptThreshInt);

        // forward segments start at the line start; backward ones start at the line end
        bool fwdHead  = (pos == 0);
        bool backHead = (pos == (L - 1));
        if (confine && region != nullptr)
        {
            if (pos > 0       && ((region[k - 1] != 0u) != inRegion)) fwdHead  = true;
            if (pos < (L - 1) && ((region[k + 1] != 0u) != inRegion)) backHead = true;
        }

        if (wantFwd)  scan[k]     = packElem(fwdHead,  survive, (uint32_t)pos);
        if (wantBack) scanBack[k] = packElem(backHead, survive, (uint32_t)pos);
    }
}

// 3. write: carried survivor color, else transparent; optional fade to black over the section
__global__ void writeKernel(
    const uint16_t* __restrict__ scanFwd, const uint16_t* __restrict__ scanBack,
    Order order, bool haveSecondary, bool fade, float fadeAmount, float stretchLength,
    int width, int height, Axis axis,
    cudaSurfaceObject_t inSurf, const uint8_t* __restrict__ region, bool confine,
    cudaSurfaceObject_t outSurf)
{
    int N = width * height;
    int L = (axis == Axis::Horizontal) ? width : height;
    const bool asc = (order == Order::Ascending);
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < N; k += gridDim.x * blockDim.x)
    {
        int x, y;
        lineOrderToXY(k, width, height, axis, x, y);

        // confined: everything outside the region is left exactly as it came in
        if (confine && region != nullptr && region[k] == 0u)
        {
            uchar4 c;
            surf2Dread(&c, inSurf, x * (int)sizeof(uchar4), y, cudaBoundaryModeZero);
            surf2Dwrite(c, outSurf, x * (int)sizeof(uchar4), y, cudaBoundaryModeZero);
            continue;
        }

        // primary = fill source; secondary = opposite boundary (sizes stretch/fade)
        const uint16_t prim = asc ? scanFwd[k] : scanBack[k];

        uint32_t out;
        if (!(prim & VAL))
        {
            out = 0u;  // no survivor -> transparent
        }
        else
        {
            const int line  = k / L;
            int pos         = k - line * L;
            int survivorPos = (int)(prim & POS_MASK);
            // fetch the survivor's colour from the input instead of carrying it in the scan
            uint32_t color  = survivorColor(inSurf, line, survivorPos, axis);
            int d           = asc ? (pos - survivorPos) : (survivorPos - pos);  // >= 0

            if (d == 0 || !haveSecondary)
            {
                out = color;  // survivor itself or flat hold
            }
            else
            {
                const uint16_t sec = asc ? scanBack[k] : scanFwd[k];
                int boundary = (sec & VAL) ? (int)(sec & POS_MASK)
                                           : (asc ? L : -1);          // else line edge
                int S = asc ? (boundary - survivorPos) : (survivorPos - boundary); // >= 1
                float stretchSpan = stretchLength * (float)S;

                if ((float)d > stretchSpan)
                {
                    out = 0u;  // beyond stretch -> transparent
                }
                else
                {
                    float bright = 1.0f;
                    if (fade && stretchSpan > 0.0f)
                    {
                        float t = (float)d / stretchSpan;
                        bright = 1.0f - fadeAmount * t;
                        if (bright < 0.0f) bright = 0.0f;
                    }
                    uint32_t r = (uint32_t)((color & 255)        * bright + 0.5f);
                    uint32_t g = (uint32_t)(((color >> 8) & 255) * bright + 0.5f);
                    uint32_t bl= (uint32_t)(((color >> 16) & 255)* bright + 0.5f);
                    uint32_t a = (color >> 24) & 255;      // keep survivor alpha
                    out = r | (g << 8) | (bl << 16) | (a << 24);
                }
            }
        }
        surf2Dwrite(out, outSurf, x * (int)sizeof(uchar4), y, cudaBoundaryModeZero);
    }
}

// no input: clear to transparent black
__global__ void clearKernel(cudaSurfaceObject_t outSurf, int width, int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    surf2Dwrite((uint32_t)0u, outSurf, x * (int)sizeof(uchar4), y, cudaBoundaryModeZero);
}

// bypass: copy input to output
__global__ void passthroughKernel(
    cudaSurfaceObject_t inSurf, cudaSurfaceObject_t outSurf, int width, int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    uchar4 c;
    surf2Dread(&c, inSurf, x * (int)sizeof(uchar4), y, cudaBoundaryModeClamp);
    surf2Dwrite(c, outSurf, x * (int)sizeof(uchar4), y, cudaBoundaryModeZero);
}

PixelStretcher::~PixelStretcher()
{
    freeAll();
}

void PixelStretcher::freeAll()
{
    cudaFree(myScan);     myScan     = nullptr;
    cudaFree(myScanBack); myScanBack = nullptr;
    cudaFree(myRegion);   myRegion   = nullptr;
    cudaFree(myCubTemp);  myCubTemp  = nullptr;
    myCubTempBytes = 0;
    myCapacity = 0;
}

cudaError_t PixelStretcher::ensureCapacity(int width, int height, const char** outError)
{
    int64_t N = (int64_t)width * (int64_t)height;
    if (N <= myCapacity)
        return cudaSuccess;  // reuse

    freeAll();

    PS_CUDA_RETURN(cudaMalloc(&myScan,     N * sizeof(uint16_t)), outError);
    PS_CUDA_RETURN(cudaMalloc(&myScanBack, N * sizeof(uint16_t)), outError);
    PS_CUDA_RETURN(cudaMalloc(&myRegion,   N * sizeof(uint8_t)),            outError);

    // temp storage covers both scans (uint64 + StretchOp); alloc max once
    size_t fwdBytes = 0, backBytes = 0;
    PS_CUDA_RETURN(cub::DeviceScan::InclusiveScan(
        nullptr, fwdBytes, myScan, myScan, StretchOp(), (int)N), outError);
    auto rb = thrust::make_reverse_iterator(myScanBack + N);
    PS_CUDA_RETURN(cub::DeviceScan::InclusiveScan(
        nullptr, backBytes, rb, rb, StretchOp(), (int)N), outError);

    myCubTempBytes = std::max(fwdBytes, backBytes);
    PS_CUDA_RETURN(cudaMalloc(&myCubTemp, myCubTempBytes), outError);

    myCapacity = N;
    return cudaSuccess;
}

cudaError_t PixelStretcher::process(
    cudaSurfaceObject_t inSurf, cudaSurfaceObject_t outSurf,
    const Params& p, cudaStream_t stream, const char** outError)
{
    if (outError) *outError = nullptr;

    const int W = p.width, H = p.height;
    const int N = W * H;

    if (!inSurf)
    {
        dim3 b(16, 16, 1);
        dim3 g(divUp(W, b.x), divUp(H, b.y), 1);
        clearKernel<<<g, b, 0, stream>>>(outSurf, W, H);
        PS_CUDA_CHECK_LAUNCH(outError);
        return cudaSuccess;
    }

    // bypass
    if (p.bypass)
    {
        dim3 b(16, 16, 1);
        dim3 g(divUp(W, b.x), divUp(H, b.y), 1);
        passthroughKernel<<<g, b, 0, stream>>>(inSurf, outSurf, W, H);
        PS_CUDA_CHECK_LAUNCH(outError);
        return cudaSuccess;
    }

    PS_CUDA_RETURN(ensureCapacity(W, H, outError), outError);

    // map threshold -> keptThreshInt: 1 => -1 (identity), 0 => 255 (blank)
    int keptThreshInt = (int)((1.0f - p.threshold) * 256.0f + 0.5f) - 1;

    const int BS = 256;
    int grid = std::min(divUp(N, BS), 65535 * 4);

    // primary scan = fill direction (always runs); secondary sizes stretch/fade (on demand)
    const bool asc           = (p.order == Order::Ascending);
    const bool needSecondary = p.fade || (p.stretchLength < 1.0f);
    const bool runFwd        = asc ? true : needSecondary;
    const bool runBack       = asc ? needSecondary : true;

    // region gating (optional depth / mask inputs); null pointer => region is everywhere
    const bool regionActive =
           (p.depthTex.tex != 0 && p.depthCompare != DepthCompare::Off)
        || (p.maskTex.tex  != 0);

    // Only 'confine' needs a materialised region array: it reads neighbouring pixels to
    // place segment heads at region edges, and the write kernel needs it to pass
    // out-of-region pixels through. Bleed reads only the current pixel, so the region is
    // folded into ingest and this whole pass over the frame disappears.
    const bool inlineRegion = regionActive && !p.confine;
    const bool needRegionPass = regionActive && p.confine;

    const uint8_t* regionPtr = nullptr;
    if (needRegionPass)
    {
        regionKernel<<<grid, BS, 0, stream>>>(
            W, H, p.axis,
            p.depthTex, p.depthCompare, p.depthChannel,
            p.depthValue, p.depthTol, p.depthMin, p.depthMax,
            p.maskTex, p.maskThreshold, myRegion);
        PS_CUDA_CHECK_LAUNCH(outError);
        regionPtr = myRegion;
    }

    ingestKernel<<<grid, BS, 0, stream>>>(
        inSurf, W, H, p.axis, p.bgra, p.criterion, keptThreshInt, runFwd, runBack,
        regionPtr, p.confine, inlineRegion,
        p.depthTex, p.depthCompare, p.depthChannel,
        p.depthValue, p.depthTol, p.depthMin, p.depthMax,
        p.maskTex, p.maskThreshold,
        myScan, myScanBack);
    PS_CUDA_CHECK_LAUNCH(outError);

    // forward scan: last survivor at/before each pixel
    if (runFwd)
        PS_CUDA_RETURN(cub::DeviceScan::InclusiveScan(
            myCubTemp, myCubTempBytes, myScan, myScan, StretchOp(), N, stream), outError);

    // backward scan: next survivor at/after each pixel (reverse iterators -> per-line R-to-L)
    if (runBack)
    {
        auto rb = thrust::make_reverse_iterator(myScanBack + N);
        PS_CUDA_RETURN(cub::DeviceScan::InclusiveScan(
            myCubTemp, myCubTempBytes, rb, rb, StretchOp(), N, stream), outError);
    }

    writeKernel<<<grid, BS, 0, stream>>>(
        myScan, myScanBack, p.order, needSecondary, p.fade, p.fadeAmount, p.stretchLength,
        W, H, p.axis, inSurf, regionPtr, p.confine, outSurf);
    PS_CUDA_CHECK_LAUNCH(outError);

    return cudaSuccess;
}

} // namespace pixelstretch
