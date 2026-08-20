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
// which covers a line length of 16384; see supportedResolution() in this file).
//
// The survivor's COLOUR is deliberately not carried through the scan. Only its position is,
// and the write kernel fetches the colour from the input surface at that position: one
// texture-cached read (consecutive pixels share a survivor, so it is nearly always a hit)
// instead of pushing 6 extra bytes per pixel through every scan. The scan is the node's
// dominant stage and it is bandwidth-bound, so this is the single biggest win available —
// measured on an RTX 5060 at 4K, cub::DeviceScan::InclusiveScan drops from 0.481 ms with a
// uint64 element to 0.101 ms with a uint16 one, and the scan buffers shrink 4x.
// The element WIDTH is chosen per frame from the line length, so there is no resolution
// limit and short lines never pay for long ones:
//   uint16 -- 1 bit segment head, 1 bit valid, 14 bits position => lines up to 16384.
//   uint32 -- same layout widened, 30 bits position => lines up to 2^30, which the pixel
//             count limit reaches first. Costs twice the scan bandwidth, so it is used only
//             when the frame actually needs it.
template <typename E> struct Elem;

template <> struct Elem<uint16_t>
{
    static constexpr uint16_t SEG = (uint16_t)(1u << 15);
    static constexpr uint16_t VAL = (uint16_t)(1u << 14);
    static constexpr uint16_t POS = (uint16_t)0x3FFFu;
    static constexpr int64_t  MAX_LINE = 1ll << 14;
};

template <> struct Elem<uint32_t>
{
    static constexpr uint32_t SEG = 1u << 31;
    static constexpr uint32_t VAL = 1u << 30;
    static constexpr uint32_t POS = 0x3FFFFFFFu;
    static constexpr int64_t  MAX_LINE = 1ll << 30;
};

template <typename E>
static __host__ __device__ __forceinline__
E packElem(bool segHead, bool valid, uint32_t pos)
{
    return (E)((segHead ? Elem<E>::SEG : (E)0) | (valid ? Elem<E>::VAL : (E)0)
               | (E)(pos & Elem<E>::POS));
}

// segmented-scan combine: right survivor wins, else carry left; new segment blocks carry
template <typename E>
struct StretchOp
{
    __host__ __device__ __forceinline__
    E operator()(E a, E b) const
    {
        const E seg = (E)((a | b) & Elem<E>::SEG);
        E vp;
        if (b & Elem<E>::SEG)      vp = (E)(b & (E)~Elem<E>::SEG);  // new segment: ignore left
        else if (b & Elem<E>::VAL) vp = (E)(b & (E)~Elem<E>::SEG);  // right is a survivor
        else                       vp = (E)(a & (E)~Elem<E>::SEG);  // carry left
        return (E)(seg | vp);
    }
};

// The survivor's pixel at within-line position 'survivorPos' on line 'line', as raw bits.
// Nothing here interprets it: a stretch that is not fading just moves the pixel.
template <typename PX> static __device__ __forceinline__ PX
survivorColor(cudaSurfaceObject_t inSurf, int line, int survivorPos, Axis axis)
{
    int sx, sy;
    if (axis == Axis::Horizontal) { sx = survivorPos; sy = line; }
    else                          { sx = line;        sy = survivorPos; }
    return pixio::readPixel<PX>(inSurf, sx, sy);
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

// The two gates are kept SEPARATE, one bit each, because they do not behave alike:
//
//   depth (bit 0) always confines. A pixel the depth comparison rejects is not part of the
//     effect and nothing may spill onto it, ever. The Confine toggle lives on the Mask page
//     and has no say over this — depth selects a slice of the scene, and an effect cannot
//     leak out of a slice and still mean anything.
//   mask  (bit 1) obeys Confine. Off, the effect starts inside the mask and is free to run
//     out of it; on, it is clipped to the mask.
//
// Merging them into one membership bit, as this did before, made Confine silently retarget
// the depth gate too.
static constexpr uint8_t R_DEPTH = 1u;
static constexpr uint8_t R_MASK  = 2u;

static __device__ __forceinline__ uint8_t
regionBits(auxtex::AuxTex depthTex, DepthCompare depthCmp, Channel depthChan,
           float depthValue, float depthTol, float depthMin, float depthMax,
           auxtex::AuxTex maskTex, float maskThreshold,
           int x, int y, int W, int H)
{
    uint8_t r = 0;
    if (depthPasses(depthTex, depthCmp, depthChan,
                    depthValue, depthTol, depthMin, depthMax, x, y, W, H))
        r |= R_DEPTH;
    if (maskTex.tex == 0 ||
        auxtex::auxMaskValue(auxtex::auxSample(maskTex, x, y, W, H)) > maskThreshold)
        r |= R_MASK;
    return r;
}

// 0. Region membership per pixel. Only launched when at least one aux input is active;
//    otherwise the pointer passed downstream is null and both gates are open everywhere.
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
        region[k] = regionBits(depthTex, depthCmp, depthChan,
                               depthValue, depthTol, depthMin, depthMax,
                               maskTex, maskThreshold, x, y, width, height);
    }
}

// 1. read pixel, test threshold, emit scan element
//    A pixel may survive only where BOTH gates are open. Segment heads go on every depth
//    edge always, and on mask edges when confined, so a fill can never cross a boundary it
//    is not allowed to.
template <typename E, pixio::Prec PREC, pixio::Sem SEM, typename PX>
__global__ void ingestKernel(
    cudaSurfaceObject_t inSurf, int width, int height, Axis axis,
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
    // Bleed mode records the membership it worked out inline, so the write kernel can tell
    // an out-of-region pixel from an in-region one without a second pass over the frame.
    // Null in every other mode; never aliases 'region' (only one of the two is ever set).
    uint8_t* __restrict__ regionOut,
    // Confine only. Valid ONLY at segment heads, so the scan that follows carries each head's
    // position to every pixel of its segment — and because confine puts segment heads on the
    // region edges, that position IS the edge of the pixel's region span. 'spanAsc' picks the
    // direction: the backward heads (span end) for ascending, the forward ones (span start)
    // for descending. Null in every other mode.
    E* __restrict__ span, bool spanAsc,
    E* __restrict__ scan, E* __restrict__ scanBack)
{
    int N = width * height;
    int L = (axis == Axis::Horizontal) ? width : height;
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < N; k += gridDim.x * blockDim.x)
    {
        int x, y;
        lineOrderToXY(k, width, height, axis, x, y);

        const PX w = pixio::readPixel<PX>(inSurf, x, y);

        // Survive when the criterion clears the threshold. An 8-bit frame keeps the original
        // integer comparison exactly; a deeper format compares at full precision instead of
        // quantising down to 256 steps and losing the distinctions it paid for.
        float crit = channelValue(pixio::decode<PREC, SEM, PX>(w), criterion);
        int critByte = (int)(fminf(fmaxf(crit, 0.0f), 1.0f) * 255.0f + 0.5f);
        bool clearsThreshold;
        if constexpr (PREC == pixio::Prec::U8)
            clearsThreshold = (critByte > keptThreshInt);
        else
            clearsThreshold = (crit > ((float)keptThreshInt + 0.5f) * (1.0f / 255.0f));
        int pos = k - (k / L) * L;

        uint8_t r;
        if (inlineRegion)
        {
            r = regionBits(depthTex, depthCmp, depthChan,
                           depthValue, depthTol, depthMin, depthMax,
                           maskTex, maskThreshold, x, y, width, height);
            if (regionOut) regionOut[k] = r;
        }
        else
        {
            r = (region == nullptr) ? (uint8_t)(R_DEPTH | R_MASK) : region[k];
        }
        // A pixel may START the effect only where both gates are open.
        const bool survive = ((r & R_DEPTH) != 0) && ((r & R_MASK) != 0) && clearsThreshold;

        // Segment heads stop a fill crossing. Depth edges ALWAYS get one, so an effect can
        // never run out of the depth slice; mask edges get one only when Confine asks.
        // 'confine' therefore never alters where the depth boundaries land.
        bool fwdHead  = (pos == 0);
        bool backHead = (pos == (L - 1));
        if (region != nullptr)
        {
            const uint8_t bar = (uint8_t)(R_DEPTH | (confine ? R_MASK : 0u));
            if (pos > 0       && (((region[k - 1] ^ r) & bar) != 0u)) fwdHead  = true;
            if (pos < (L - 1) && (((region[k + 1] ^ r) & bar) != 0u)) backHead = true;
        }

        if (wantFwd)  scan[k]     = packElem<E>(fwdHead,  survive, (uint32_t)pos);
        if (wantBack) scanBack[k] = packElem<E>(backHead, survive, (uint32_t)pos);
        if (span)
        {
            const bool head = spanAsc ? backHead : fwdHead;
            span[k] = packElem<E>(head, head, (uint32_t)pos);
        }
    }
}

// 3. write: carried survivor color, else transparent; optional fade to black over the section
template <typename E, pixio::Prec PREC, pixio::Sem SEM, typename PX>
__global__ void writeKernel(
    const E* __restrict__ scanFwd, const E* __restrict__ scanBack,
    Order order, bool haveSecondary, bool fade, float fadeAmount, float stretchLength,
    int width, int height, Axis axis,
    cudaSurfaceObject_t inSurf, const uint8_t* __restrict__ region, bool confine,
    const E* __restrict__ span, cudaSurfaceObject_t outSurf)
{
    int N = width * height;
    int L = (axis == Axis::Horizontal) ? width : height;
    const bool asc = (order == Order::Ascending);
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < N; k += gridDim.x * blockDim.x)
    {
        int x, y;
        lineOrderToXY(k, width, height, axis, x, y);

        // A gate says where the effect may ORIGINATE; it never deletes picture.
        //   depth closed              -> outside the slice entirely. Pass through untouched,
        //                                whatever Confine says.
        //   mask closed, Confine on   -> clipped out. Pass through untouched.
        //   mask closed, Confine off  -> a bleed target: the stretch may cover it, and where
        //                                it does not, the original stands.
        //   both open                 -> full effect, and a gap in it is transparent as ever.
        // With no aux input wired region is null, both gates read open, and the plain path is
        // byte-for-byte what it always was.
        const uint8_t r = (region != nullptr) ? region[k] : (uint8_t)(R_DEPTH | R_MASK);
        const bool depthOpen = (r & R_DEPTH) != 0;
        const bool maskOpen  = (r & R_MASK)  != 0;

        if (!depthOpen || (confine && !maskOpen))
        {
            // Straight pass-through: move the bits, never interpret them.
            pixio::writePixel<PX>(outSurf, x, y, pixio::readPixel<PX>(inSurf, x, y));
            continue;
        }
        // Outside the mask in bleed mode the original stands; inside, an uncovered pixel is
        // transparent, which is all-bits-zero in every format (0.0f included).
        const PX untouched = maskOpen ? pixio::zeroWord<PX>() : pixio::readPixel<PX>(inSurf, x, y);

        // primary = fill source; secondary = opposite boundary (sizes stretch/fade)
        const E prim = asc ? scanFwd[k] : scanBack[k];

        PX out;
        if (!(prim & Elem<E>::VAL))
        {
            out = untouched;  // no survivor -> transparent, or the original when out of region
        }
        else
        {
            const int line  = k / L;
            int pos         = k - line * L;
            int survivorPos = (int)(prim & Elem<E>::POS);
            // fetch the survivor's colour from the input instead of carrying it in the scan
            PX color = survivorColor<PX>(inSurf, line, survivorPos, axis);
            int d           = asc ? (pos - survivorPos) : (survivorPos - pos);  // >= 0

            if (d == 0 || !haveSecondary)
            {
                out = color;  // survivor itself or flat hold
            }
            else
            {
                const E sec = asc ? scanBack[k] : scanFwd[k];
                // With no next survivor the stretch runs to a boundary. Confined, that
                // boundary is the end of THIS region span — running it to the image edge
                // instead sizes the stretch and its fade over the whole width or height, so
                // the result looks like the unconfined effect with a hole cut in it rather
                // than an effect that lives inside the region.
                int boundary;
                if (sec & Elem<E>::VAL) boundary = (int)(sec & Elem<E>::POS);
                else if (span)   { int edge = (int)(span[k] & Elem<E>::POS);
                                   boundary = asc ? (edge + 1) : (edge - 1); }
                else             boundary = asc ? L : -1;             // else line edge
                int S = asc ? (boundary - survivorPos) : (survivorPos - boundary); // >= 1
                float stretchSpan = stretchLength * (float)S;

                if ((float)d > stretchSpan)
                {
                    out = untouched;  // beyond the stretch: transparent, or the original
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
                    // Scale the colour, keep the survivor's alpha. For fixed point this is
                    // the stored integer times bright, exactly as the 8-bit path always did.
                    out = pixio::scaleColour<PREC, SEM, PX>(color, bright);
                }
            }
        }
        pixio::writePixel<PX>(outSurf, x, y, out);
    }
}

// no input: clear to transparent black
template <typename PX>
__global__ void clearKernel(cudaSurfaceObject_t outSurf, int width, int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    pixio::writePixel<PX>(outSurf, x, y, pixio::zeroWord<PX>());
}

// bypass: copy input to output
template <typename PX>
__global__ void passthroughKernel(
    cudaSurfaceObject_t inSurf, cudaSurfaceObject_t outSurf, int width, int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    pixio::writePixel<PX>(outSurf, x, y, pixio::readPixel<PX>(inSurf, x, y));
}

// A resolution is stretchable when the pixel count fits CUB's int item count. The scan
// element's position field is no longer a constraint: it widens with the line length.
bool supportedResolution(int width, int height, Axis axis, const char** why)
{
    if (width <= 0 || height <= 0)
    {
        if (why) *why = "Input resolution is empty.";
        return false;
    }
    if ((int64_t)width * (int64_t)height > kMaxPixels)
    {
        if (why) *why = "Too many pixels: Pixel Stretch can handle just under 2.15 billion "
                        "(the scan's item-count limit). Reduce the resolution.";
        return false;
    }
    // The scan element widens to uint32 when the line is longer than 16384, so the position
    // field reaches 2^30 — the pixel-count check above always binds first. Nothing here is
    // axis- or aspect-dependent any more.
    const int64_t line = (axis == Axis::Horizontal) ? width : height;
    if (line > Elem<uint32_t>::MAX_LINE)
    {
        if (why) *why = "The axis being stretched is longer than 2^30 pixels.";
        return false;
    }
    return true;
}

PixelStretcher::~PixelStretcher()
{
    freeAll();
}

void PixelStretcher::freeAll()
{
    cudaFree(myScan);     myScan     = nullptr;
    cudaFree(myScanBack); myScanBack = nullptr;
    cudaFree(mySpan);     mySpan     = nullptr;
    cudaFree(myRegion);   myRegion   = nullptr;
    cudaFree(myCubTemp);  myCubTemp  = nullptr;
    myCubTempBytes = 0;
    myCapacity = 0;
    myElemBytes = 0;
}

cudaError_t PixelStretcher::ensureCapacity(int width, int height, Axis axis,
                                          const char** outError)
{
    const int64_t N = (int64_t)width * (int64_t)height;
    const int64_t line = (axis == Axis::Horizontal) ? width : height;

    // A long line needs the wide element. The width is part of the capacity key, and it only
    // ever grows: a patch that shows one huge frame keeps 4-byte elements afterwards rather
    // than reallocating back and forth.
    const int wantBytes = (line > Elem<uint16_t>::MAX_LINE) ? 4 : 2;
    const int newBytes  = std::max(myElemBytes, wantBytes);

    if (N <= myCapacity && newBytes == myElemBytes)
        return cudaSuccess;  // reuse

    freeAll();
    myElemBytes = newBytes;

    PS_CUDA_RETURN(cudaMalloc(&myScan,     N * myElemBytes),      outError);
    PS_CUDA_RETURN(cudaMalloc(&myScanBack, N * myElemBytes),      outError);
    PS_CUDA_RETURN(cudaMalloc(&mySpan,     N * myElemBytes),      outError);
    PS_CUDA_RETURN(cudaMalloc(&myRegion,   N * sizeof(uint8_t)),  outError);

    // Temp storage covers the forward and backward scans at whichever element width is in
    // play; the wide one needs at least as much, so query that and one allocation serves both.
    // Query BOTH element widths and keep the larger. CUB lays its tile state out per value
    // type -- a 2-byte type can pack status and value into one word where a 4-byte one cannot
    // -- so it is not safe to assume the uint32 requirement dominates. Asking for both removes
    // the assumption for the price of two size queries at allocation time.
    size_t fwdBytes = 0, backBytes = 0;
    {
        size_t a = 0, b = 0;
        uint16_t* p16 = (uint16_t*)myScan;
        PS_CUDA_RETURN(cub::DeviceScan::InclusiveScan(
            nullptr, a, p16, p16, StretchOp<uint16_t>(), (int)N), outError);
        auto rb16 = thrust::make_reverse_iterator(p16 + N);
        PS_CUDA_RETURN(cub::DeviceScan::InclusiveScan(
            nullptr, b, rb16, rb16, StretchOp<uint16_t>(), (int)N), outError);
        fwdBytes = a; backBytes = b;

        uint32_t* p32 = (uint32_t*)myScan;
        PS_CUDA_RETURN(cub::DeviceScan::InclusiveScan(
            nullptr, a, p32, p32, StretchOp<uint32_t>(), (int)N), outError);
        auto rb32 = thrust::make_reverse_iterator(p32 + N);
        PS_CUDA_RETURN(cub::DeviceScan::InclusiveScan(
            nullptr, b, rb32, rb32, StretchOp<uint32_t>(), (int)N), outError);
        fwdBytes = std::max(fwdBytes, a); backBytes = std::max(backBytes, b);
    }

    myCubTempBytes = std::max(fwdBytes, backBytes);
    PS_CUDA_RETURN(cudaMalloc(&myCubTemp, myCubTempBytes), outError);

    myCapacity = N;
    return cudaSuccess;
}


// Ingest, the scans and the write, for one scan-element width. Instantiated for uint16_t and
// uint32_t; process() dispatches on the width ensureCapacity() settled on.
template <typename E, pixio::Prec PREC, pixio::Sem SEM, typename PX>
static cudaError_t runStages(
    cudaSurfaceObject_t inSurf, cudaSurfaceObject_t outSurf, const Params& p,
    cudaStream_t stream, const char** outError, int grid, int BS, int N, int W, int H,
    int keptThreshInt, bool runFwd, bool runBack, bool needSecondary, bool asc,
    const uint8_t* regionPtr, uint8_t* regionOut, bool regionActive, bool needRegionPass,
    bool inlineRegion, E* scan, E* scanBack, E* spanBuf,
    const uint8_t* regionAll, void* cubTemp, size_t cubTempBytes)
{
    // Region-span edges are only needed when confined AND something actually sizes the
    // stretch (fade, or a stretch length below 1). Everything else keeps the plain path.
    E* spanPtr = (needRegionPass && needSecondary) ? spanBuf : nullptr;

    ingestKernel<E, PREC, SEM, PX><<<grid, BS, 0, stream>>>(
        inSurf, W, H, p.axis,
        p.criterion, keptThreshInt, runFwd, runBack,
        regionPtr, p.confine, inlineRegion,
        p.depthTex, p.depthCompare, p.depthChannel,
        p.depthValue, p.depthTol, p.depthMin, p.depthMax,
        p.maskTex, p.maskThreshold,
        regionOut,
        spanPtr, asc,
        scan, scanBack);
    PS_CUDA_CHECK_LAUNCH(outError);

    // forward scan: last survivor at/before each pixel
    if (runFwd)
        PS_CUDA_RETURN(cub::DeviceScan::InclusiveScan(
            cubTemp, cubTempBytes, scan, scan, StretchOp<E>(), N, stream), outError);

    // backward scan: next survivor at/after each pixel (reverse iterators -> per-line R-to-L)
    if (runBack)
    {
        auto rb = thrust::make_reverse_iterator(scanBack + N);
        PS_CUDA_RETURN(cub::DeviceScan::InclusiveScan(
            cubTemp, cubTempBytes, rb, rb, StretchOp<E>(), N, stream), outError);
    }

    // Carry each region span's edge to every pixel inside it. Same op and element format as
    // the survivor scans, run in the same direction as the secondary one; only the heads are
    // marked valid, so what propagates is the head position -- the span edge.
    if (spanPtr)
    {
        if (asc)
        {
            auto rb = thrust::make_reverse_iterator(spanPtr + N);
            PS_CUDA_RETURN(cub::DeviceScan::InclusiveScan(
                cubTemp, cubTempBytes, rb, rb, StretchOp<E>(), N, stream), outError);
        }
        else
        {
            PS_CUDA_RETURN(cub::DeviceScan::InclusiveScan(
                cubTemp, cubTempBytes, spanPtr, spanPtr, StretchOp<E>(), N, stream), outError);
        }
    }

    // The write kernel needs region membership in BOTH modes — confine to pass the outside
    // through, bleed to fall back to the original where the stretch never lands. Still null
    // when no aux input is wired, which keeps the plain path untouched.
    const uint8_t* writeRegion = regionActive ? regionAll : nullptr;

    writeKernel<E, PREC, SEM, PX><<<grid, BS, 0, stream>>>(
        scan, scanBack, p.order, needSecondary, p.fade, p.fadeAmount, p.stretchLength,
        W, H, p.axis,
        inSurf, writeRegion, p.confine, spanPtr, outSurf);
    PS_CUDA_CHECK_LAUNCH(outError);

    return cudaSuccess;
}

cudaError_t PixelStretcher::process(
    cudaSurfaceObject_t inSurf, cudaSurfaceObject_t outSurf,
    const Params& p, cudaStream_t stream, const char** outError)
{
    if (outError) *outError = nullptr;

    const int W = p.width, H = p.height;
    const int N = W * H;

    const int px = p.fmt.bytes;   // surface element size
    if (px != 1 && px != 2 && px != 4 && px != 8 && px != 16)
    {
        if (outError) *outError = "Unsupported pixel format on the input.";
        return cudaErrorInvalidValue;
    }

    // No input clears to transparent black; bypass passes the input through untouched, like a
    // native TOP's Bypass flag. Both only move (or zero) raw bits, so they are format-agnostic
    // beyond the element size.
    if (!inSurf || p.bypass)
    {
        dim3 b(16, 16, 1);
        dim3 g(divUp(W, b.x), divUp(H, b.y), 1);
        const bool clear = !inSurf;
        switch (px)
        {
            case 1:  if (clear) clearKernel<uint8_t> <<<g, b, 0, stream>>>(outSurf, W, H);
                     else passthroughKernel<uint8_t> <<<g, b, 0, stream>>>(inSurf, outSurf, W, H);
                     break;
            case 2:  if (clear) clearKernel<uint16_t><<<g, b, 0, stream>>>(outSurf, W, H);
                     else passthroughKernel<uint16_t><<<g, b, 0, stream>>>(inSurf, outSurf, W, H);
                     break;
            case 4:  if (clear) clearKernel<uint32_t><<<g, b, 0, stream>>>(outSurf, W, H);
                     else passthroughKernel<uint32_t><<<g, b, 0, stream>>>(inSurf, outSurf, W, H);
                     break;
            case 8:  if (clear) clearKernel<uint64_t><<<g, b, 0, stream>>>(outSurf, W, H);
                     else passthroughKernel<uint64_t><<<g, b, 0, stream>>>(inSurf, outSurf, W, H);
                     break;
            default: if (clear) clearKernel<pixio::Word16B><<<g, b, 0, stream>>>(outSurf, W, H);
                     else passthroughKernel<pixio::Word16B><<<g, b, 0, stream>>>(inSurf, outSurf, W, H);
                     break;
        }
        PS_CUDA_CHECK_LAUNCH(outError);
        return cudaSuccess;
    }

    PS_CUDA_RETURN(ensureCapacity(W, H, p.axis, outError), outError);

    // map threshold -> keptThreshInt: 1 => -1 (identity), 0 => 255 (blank)
    int keptThreshInt = (int)((1.0f - p.threshold) * 256.0f + 0.5f) - 1;

    const int BS = 256;
    int grid = std::min(divUp(N, BS), 65535 * 4);

    // primary scan = fill direction (always runs); secondary sizes stretch/fade (on demand)
    const bool asc           = (p.order == Order::Ascending);
    const bool needSecondary = p.fade || (p.stretchLength < 1.0f);
    const bool runFwd        = asc ? true : needSecondary;
    const bool runBack       = asc ? needSecondary : true;

    // region gating (optional depth / mask inputs); null pointer => both gates open everywhere
    const bool depthActive  = (p.depthTex.tex != 0 && p.depthCompare != DepthCompare::Off);
    const bool maskActive   = (p.maskTex.tex  != 0);
    const bool regionActive = depthActive || maskActive;

    // Neighbour reads are needed wherever a gate places segment heads — depth always, mask
    // only when confined — so those cases want the region materialised first. A mask-only
    // bleed still folds the region into ingest and skips this pass over the frame entirely.
    const bool needRegionPass = regionActive && (depthActive || p.confine);
    const bool inlineRegion   = regionActive && !needRegionPass;

    const uint8_t* regionPtr = nullptr;   // ingest READS this (confine only, needs neighbours)
    uint8_t*       regionOut = nullptr;   // ingest WRITES this (bleed, computed inline)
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
    else if (inlineRegion)
    {
        regionOut = myRegion;   // one byte stored per pixel; still no extra pass
    }

    // Everything from here on touches the scan element and the pixel format, so it lives in a
    // template and every shift, mask and channel count inside the kernels is a compile-time
    // constant. One instantiation per (element width, precision, semantic): a 2-byte element
    // covers up to 16384 lines, and the format picks the rest.
    #define PS_RUN(E, PREC, SEM, WORD)                                                  \
        return runStages<E, PREC, SEM, WORD>(                                           \
            inSurf, outSurf, p, stream, outError, grid, BS, N, W, H,                     \
            keptThreshInt, runFwd, runBack, needSecondary, asc,                          \
            regionPtr, regionOut, regionActive, needRegionPass,                          \
            inlineRegion, (E*)myScan, (E*)myScanBack, (E*)mySpan,                        \
            myRegion, myCubTemp, myCubTempBytes);

    if (myElemBytes == 2)
    {
        #define PS_RUN16(PREC, SEM, WORD) PS_RUN(uint16_t, PREC, SEM, WORD)
        PIXIO_DISPATCH_FORMAT(p.fmt, PS_RUN16)
        #undef PS_RUN16
    }
    else
    {
        #define PS_RUN32(PREC, SEM, WORD) PS_RUN(uint32_t, PREC, SEM, WORD)
        PIXIO_DISPATCH_FORMAT(p.fmt, PS_RUN32)
        #undef PS_RUN32
    }
    #undef PS_RUN

    if (outError) *outError = "Unsupported pixel format on the input.";
    return cudaErrorInvalidValue;
}

} // namespace pixelstretch
