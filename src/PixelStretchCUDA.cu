#include "PixelStretchCUDA.h"
#include "CudaCheck.h"
#include "Layout.cuh"

#include "device_launch_parameters.h"
#include <cub/device/device_scan.cuh>
#include <thrust/iterator/reverse_iterator.h>
#include <algorithm>

namespace pixelstretch {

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

template <typename E>
struct StretchOp
{
    __host__ __device__ __forceinline__
    E operator()(E a, E b) const
    {
        const E seg = (E)((a | b) & Elem<E>::SEG);
        E vp;
        if (b & Elem<E>::SEG)      vp = (E)(b & (E)~Elem<E>::SEG);
        else if (b & Elem<E>::VAL) vp = (E)(b & (E)~Elem<E>::SEG);
        else                       vp = (E)(a & (E)~Elem<E>::SEG);
        return (E)(seg | vp);
    }
};

template <typename PX> static __device__ __forceinline__ PX
survivorColor(cudaSurfaceObject_t inSurf, const layout::Slots& sl, int first, int survivorPos)
{
    int sx, sy;
    sl.toXY(first + survivorPos, sx, sy);
    return pixio::readPixel<PX>(inSurf, sx, sy);
}

static __host__ __device__ __forceinline__ int divUp(int a, int b)
{
    return (a + b - 1) / b;
}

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

static __device__ __forceinline__ bool depthPasses(
    const auxtex::AuxTex& t, DepthCompare cmp, Channel chan, const depthmap::DepthMap& dm,
    float value, float tol, float lo, float hi, int x, int y, int W, int H)
{
    if (t.tex == 0 || cmp == DepthCompare::Off) return true;
    float d = depthmap::apply(dm, channelValue(auxtex::auxSample(t, x, y, W, H), chan));
    switch (cmp)
    {
        case DepthCompare::Less:    return d <  value;
        case DepthCompare::Greater: return d >  value;
        case DepthCompare::Equal:   return fabsf(d - value) <= tol;
        case DepthCompare::Range:   return (d >= lo) && (d <= hi);
        default:                    return true;
    }
}

static constexpr uint8_t R_DEPTH = 1u;
static constexpr uint8_t R_MASK  = 2u;

static __device__ __forceinline__ uint8_t
regionBits(auxtex::AuxTex depthTex, DepthCompare depthCmp, Channel depthChan, depthmap::DepthMap depthMap,
           float depthValue, float depthTol, float depthMin, float depthMax,
           auxtex::AuxTex maskTex, float maskThreshold,
           int x, int y, int W, int H)
{
    uint8_t r = 0;
    if (depthPasses(depthTex, depthCmp, depthChan, depthMap,
                    depthValue, depthTol, depthMin, depthMax, x, y, W, H))
        r |= R_DEPTH;
    if (maskTex.tex == 0 ||
        auxtex::auxMaskValue(auxtex::auxSample(maskTex, x, y, W, H)) > maskThreshold)
        r |= R_MASK;
    return r;
}

static __device__ __forceinline__ bool
maskOpenAt(auxtex::AuxTex maskTex, float maskThreshold,
           int k, const layout::Slots& sl)
{
    if (maskTex.tex == 0) return true;
    int nx, ny;
    sl.toXY(k, nx, ny);
    return auxtex::auxMaskValue(auxtex::auxSample(maskTex, nx, ny, sl.W, sl.H))
           > maskThreshold;
}

__global__ void regionKernel(
    layout::Slots sl,
    auxtex::AuxTex depthTex, DepthCompare depthCmp, Channel depthChan, depthmap::DepthMap depthMap,
    float depthValue, float depthTol, float depthMin, float depthMax,
    auxtex::AuxTex maskTex, float maskThreshold, uint8_t* __restrict__ region)
{
    const int N = sl.count, width = sl.W, height = sl.H;
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < N; k += gridDim.x * blockDim.x)
    {
        int x, y;
        sl.toXY(k, x, y);
        region[k] = regionBits(depthTex, depthCmp, depthChan, depthMap,
                               depthValue, depthTol, depthMin, depthMax,
                               maskTex, maskThreshold, x, y, width, height);
    }
}

template <pixio::Prec PREC, pixio::Sem SEM, typename PX>
static __device__ __forceinline__ float
critValue(PX w, Channel criterion)
{
    return channelValue(pixio::decode<PREC, SEM, PX>(w), criterion);
}

template <pixio::Prec PREC>
static __device__ __forceinline__ bool
clearsThresholdValue(float crit, int keptThreshInt)
{
    int critByte = (int)(fminf(fmaxf(crit, 0.0f), 1.0f) * 255.0f + 0.5f);
    if constexpr (PREC == pixio::Prec::U8)
        return (critByte > keptThreshInt);
    else
        return (crit > ((float)keptThreshInt + 0.5f) * (1.0f / 255.0f));
}

template <typename E, pixio::Prec PREC, pixio::Sem SEM, typename PX>
__global__ void ingestKernel(
    cudaSurfaceObject_t inSurf, layout::Slots sl,
    Channel criterion, int keptThreshInt, bool wantFwd, bool wantBack,
    const uint8_t* __restrict__ region, bool confine, bool inlineRegion,
    auxtex::AuxTex depthTex, DepthCompare depthCmp, Channel depthChan, depthmap::DepthMap depthMap,
    float depthValue, float depthTol, float depthMin, float depthMax,
    auxtex::AuxTex maskTex, float maskThreshold,
    auxtex::AuxTex driverTex, float driverMix,
    uint8_t* __restrict__ regionOut,
    E* __restrict__ span, bool spanAsc,
    E* __restrict__ scan, E* __restrict__ scanBack)
{
    const int N = sl.count, width = sl.W, height = sl.H;
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < N; k += gridDim.x * blockDim.x)
    {
        int x, y;
        sl.toXY(k, x, y);
        int line, pos;
        sl.linePos(k, line, pos);
        const int L = sl.lineLen(line);

        const bool driver = (driverTex.tex != 0);
        float crit;
        if (driver && driverMix >= 1.0f)
        {
            crit = fminf(fmaxf(channelValue(
                auxtex::auxSample(driverTex, x, y, width, height), criterion), 0.0f), 1.0f);
        }
        else
        {
            crit = critValue<PREC, SEM, PX>(
                pixio::readPixel<PX>(inSurf, x, y), criterion);
            if (driver)
            {
                const float dv = fminf(fmaxf(channelValue(
                    auxtex::auxSample(driverTex, x, y, width, height), criterion), 0.0f), 1.0f);
                crit = crit + (dv - crit) * driverMix;
            }
        }
        const bool clearsThreshold = clearsThresholdValue<PREC>(crit, keptThreshInt);

        uint8_t r;
        if (inlineRegion)
        {
            r = regionBits(depthTex, depthCmp, depthChan, depthMap,
                           depthValue, depthTol, depthMin, depthMax,
                           maskTex, maskThreshold, x, y, width, height);
            if (regionOut) regionOut[k] = r;
        }
        else
        {
            r = (region == nullptr) ? (uint8_t)(R_DEPTH | R_MASK) : region[k];
        }

        const bool survive = ((r & R_DEPTH) != 0) && ((r & R_MASK) != 0) && clearsThreshold;

        bool fwdHead  = (pos == 0);
        bool backHead = (pos == (L - 1));
        if (region != nullptr)
        {
            const uint8_t bar = (uint8_t)(R_DEPTH | (confine ? R_MASK : 0u));
            if (pos > 0       && (((region[k - 1] ^ r) & bar) != 0u)) fwdHead  = true;
            if (pos < (L - 1) && (((region[k + 1] ^ r) & bar) != 0u)) backHead = true;
        }

        if (span)
        {
            const bool head = spanAsc ? backHead : fwdHead;
            span[k] = packElem<E>(head, head, (uint32_t)pos);
        }

        if (!confine && (r & R_MASK) != 0)
        {
            if (wantFwd && pos > 0 && !(region != nullptr
                    ? (region[k - 1] & R_MASK) != 0
                    : maskOpenAt(maskTex, maskThreshold, k - 1, sl)))
                fwdHead = true;
            if (wantBack && pos < (L - 1) && !(region != nullptr
                    ? (region[k + 1] & R_MASK) != 0
                    : maskOpenAt(maskTex, maskThreshold, k + 1, sl)))
                backHead = true;
        }

        if (wantFwd)  scan[k]     = packElem<E>(fwdHead,  survive, (uint32_t)pos);
        if (wantBack) scanBack[k] = packElem<E>(backHead, survive, (uint32_t)pos);
    }
}

// kind: 0 not part of a streak, 1 the source pixel, 2 a smeared pixel at t (0 near the
// source, 1 at the far end).
static __device__ __forceinline__ float4
streakEffect(Effect fx, float4 a, int kind, float t, float amount, float3 tint)
{
    float4 g;
    switch (fx)
    {
        case Effect::StreaksOnly:
            g = (kind == 2) ? a : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            break;
        case Effect::StreakGlow:
        {
            const float k = (kind == 2) ? 1.0f + 2.0f * (1.0f - t) : 1.0f;
            g = make_float4(a.x * k, a.y * k, a.z * k, a.w);
            break;
        }
        case Effect::StreakTint:
        {
            const float k = (kind == 2) ? t : 0.0f;
            g = make_float4(a.x + (tint.x * a.w - a.x) * k, a.y + (tint.y * a.w - a.y) * k,
                            a.z + (tint.z * a.w - a.z) * k, a.w);
            break;
        }
        case Effect::StreakMap:
        {
            const float v = (kind == 2) ? 1.0f - t : (kind == 1) ? 1.0f : 0.0f;
            g = make_float4(v, v, v, 1.0f);
            break;
        }
        default:
            return a;
    }
    // Weighted sum, not a + (t - a) * amount: at amount 1 this is exactly the effect.
    const float keep = 1.0f - amount;
    return make_float4(a.x * keep + g.x * amount, a.y * keep + g.y * amount,
                       a.z * keep + g.z * amount, a.w * keep + g.w * amount);
}

template <typename E, pixio::Prec PREC, pixio::Sem SEM, typename PX, bool CONFINE>
__global__ void writeKernel(
    const E* __restrict__ scanFwd, const E* __restrict__ scanBack,
    Order order, bool haveSecondary, bool fade, float fadeAmount, float stretchLength,
    layout::Slots sl,
    cudaSurfaceObject_t inSurf, const uint8_t* __restrict__ region,
    const E* __restrict__ span, cudaSurfaceObject_t outSurf,
    comp::Op op, float mix, Effect fxOp, float fxAmount, float3 tint)
{
    const int N = sl.count;
    const bool asc = (order == Order::Ascending);
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < N; k += gridDim.x * blockDim.x)
    {
        int x, y;
        sl.toXY(k, x, y);

        const uint8_t r = (region != nullptr) ? region[k] : (uint8_t)(R_DEPTH | R_MASK);
        const bool depthOpen = (r & R_DEPTH) != 0;
        const bool maskOpen  = (r & R_MASK)  != 0;

        PX out;
        int   kind = 0;
        float tpos = 0.0f;
        if (!depthOpen || (CONFINE && !maskOpen))
        {
            out = pixio::readPixel<PX>(inSurf, x, y);
        }
        else
        {
            const PX untouched = maskOpen ? pixio::zeroWord<PX>()
                                          : pixio::readPixel<PX>(inSurf, x, y);

            E prim = asc ? scanFwd[k] : scanBack[k];

            // A loop (Circular, Dome rings) has no real start. With no region cutting it, a
            // slot before the line's first survivor takes the last one, carried across the
            // seam, so the Start Angle leaves no mark.
            const bool seamless = sl.closed && region == nullptr;
            int line = 0, pos = 0, first = 0, L = 0, wrap = 0;
            bool located = false;
            if (seamless && !(prim & Elem<E>::VAL))
            {
                sl.linePos(k, line, pos);
                first = k - pos;
                L     = sl.lineLen(line);
                located = true;
                prim  = asc ? scanFwd[first + L - 1] : scanBack[first];
                wrap  = asc ? -L : L;
            }

            if (!(prim & Elem<E>::VAL))
            {
                out = untouched;
            }
            else
            {
                if (!located)
                {
                    sl.linePos(k, line, pos);
                    first = k - pos;
                    L     = sl.lineLen(line);
                }
                int survivorPos = (int)(prim & Elem<E>::POS);

                PX color = survivorColor<PX>(inSurf, sl, first, survivorPos);
                survivorPos += wrap;
                int d           = asc ? (pos - survivorPos) : (survivorPos - pos);

                bool edgeHold = false;
                if constexpr (!CONFINE) if (!maskOpen && region != nullptr)
                {
                    const int np = asc ? (survivorPos + 1) : (survivorPos - 1);
                    edgeHold = !(np >= 0 && np < L
                                 && (region[first + np] & R_MASK) != 0);
                }

                if (edgeHold)
                {
                    out = untouched;
                }
                else if (d == 0 || !haveSecondary)
                {
                    out  = color;
                    kind = (d == 0) ? 1 : 2;
                }
                else
                {
                    const E sec = asc ? scanBack[k] : scanFwd[k];

                    int boundary;
                    if (sec & Elem<E>::VAL) boundary = (int)(sec & Elem<E>::POS);
                    else if (span)   { int edge = (int)(span[k] & Elem<E>::POS);
                                       boundary = asc ? (edge + 1) : (edge - 1); }
                    else if (seamless)
                    {
                        // The next survivor round the loop: the line's first (or last), a lap on.
                        const E w = asc ? scanBack[first] : scanFwd[first + L - 1];
                        boundary = (w & Elem<E>::VAL) ? (int)(w & Elem<E>::POS) + (asc ? L : -L)
                                                      : (asc ? L : -1);
                    }
                    else             boundary = asc ? L : -1;
                    int S = asc ? (boundary - survivorPos) : (survivorPos - boundary);
                    float stretchSpan = stretchLength * (float)S;

                    if ((float)d > stretchSpan)
                    {
                        out = untouched;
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

                        out  = pixio::scaleColour<PREC, SEM, PX>(color, bright);
                        kind = 2;
                        tpos = (stretchSpan > 0.0f) ? (float)d / stretchSpan : 0.0f;
                    }
                }
            }
        }
        if (op != comp::Op::Off || fxOp != Effect::Off)
        {
            float4 fxc = pixio::decode<PREC, SEM, PX>(out);
            if (fxOp != Effect::Off) fxc = streakEffect(fxOp, fxc, kind, tpos, fxAmount, tint);
            float4 c = fxc;
            if (op != comp::Op::Off)
            {
                const float4 ogc = pixio::decode<PREC, SEM, PX>(pixio::readPixel<PX>(inSurf, x, y));
                c = comp::blend(op, fxc, ogc);
                c.x = ogc.x + (c.x - ogc.x) * mix;
                c.y = ogc.y + (c.y - ogc.y) * mix;
                c.z = ogc.z + (c.z - ogc.z) * mix;
                c.w = ogc.w + (c.w - ogc.w) * mix;
            }
            out = pixio::encode<PREC, SEM, PX>(c);
        }
        pixio::writePixel<PX>(outSurf, x, y, out);
    }
}

template <typename PX>
__global__ void clearKernel(cudaSurfaceObject_t outSurf, int width, int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    pixio::writePixel<PX>(outSurf, x, y, pixio::zeroWord<PX>());
}

template <typename PX>
__global__ void passthroughKernel(
    cudaSurfaceObject_t inSurf, cudaSurfaceObject_t outSurf, int width, int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    pixio::writePixel<PX>(outSurf, x, y, pixio::readPixel<PX>(inSurf, x, y));
}

bool supportedResolution(int width, int height, const char** why)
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

cudaError_t PixelStretcher::ensureCapacity(int64_t N, int maxLen, const char** outError)
{
    const int wantBytes = (maxLen > Elem<uint16_t>::MAX_LINE) ? 4 : 2;
    const int newBytes  = std::max(myElemBytes, wantBytes);

    if (N <= myCapacity && newBytes == myElemBytes)
        return cudaSuccess;

    freeAll();
    myElemBytes = newBytes;

    PS_CUDA_RETURN(cudaMalloc(&myScan,     N * myElemBytes),      outError);
    PS_CUDA_RETURN(cudaMalloc(&myScanBack, N * myElemBytes),      outError);
    PS_CUDA_RETURN(cudaMalloc(&mySpan,     N * myElemBytes),      outError);
    PS_CUDA_RETURN(cudaMalloc(&myRegion,   N * sizeof(uint8_t)),  outError);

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

template <typename E, pixio::Prec PREC, pixio::Sem SEM, typename PX>
static cudaError_t runStages(
    cudaSurfaceObject_t inSurf, cudaSurfaceObject_t outSurf, const Params& p,
    cudaStream_t stream, const char** outError, int grid, int BS, const layout::Slots& sl,
    int keptThreshInt, bool runFwd, bool runBack, bool needSecondary, bool asc,
    const uint8_t* regionPtr, uint8_t* regionOut, bool regionActive, bool needRegionPass,
    bool inlineRegion, E* scan, E* scanBack, E* spanBuf,
    const uint8_t* regionAll, void* cubTemp, size_t cubTempBytes)
{

    const int N = sl.count;
    E* spanPtr = (needRegionPass && needSecondary) ? spanBuf : nullptr;

    ingestKernel<E, PREC, SEM, PX><<<grid, BS, 0, stream>>>(
        inSurf, sl,
        p.criterion, keptThreshInt, runFwd, runBack,
        regionPtr, p.confine, inlineRegion,
        p.depthTex, p.depthCompare, p.depthChannel, p.depthMap,
        p.depthValue, p.depthTol, p.depthMin, p.depthMax,
        p.maskTex, p.maskThreshold,
        p.driverTex, p.driverMix,
        regionOut,
        spanPtr, asc,
        scan, scanBack);
    PS_CUDA_CHECK_LAUNCH(outError);

    if (runFwd)
        PS_CUDA_RETURN(cub::DeviceScan::InclusiveScan(
            cubTemp, cubTempBytes, scan, scan, StretchOp<E>(), N, stream), outError);

    if (runBack)
    {
        auto rb = thrust::make_reverse_iterator(scanBack + N);
        PS_CUDA_RETURN(cub::DeviceScan::InclusiveScan(
            cubTemp, cubTempBytes, rb, rb, StretchOp<E>(), N, stream), outError);
    }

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

    const uint8_t* writeRegion = regionActive ? regionAll : nullptr;

    #define PS_WRITE(CONF)                                                                   writeKernel<E, PREC, SEM, PX, CONF><<<grid, BS, 0, stream>>>(                             scan, scanBack, p.order, needSecondary, p.fade, p.fadeAmount,                         p.stretchLength, sl,                                                        inSurf, writeRegion, spanPtr, outSurf, p.compositeOp, p.compositeMix, p.effect, p.effectAmount, make_float3(p.tint[0], p.tint[1], p.tint[2]))
    if (p.confine) PS_WRITE(true); else PS_WRITE(false);
    #undef PS_WRITE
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

    const int px = p.fmt.bytes;
    if (px != 1 && px != 2 && px != 4 && px != 8 && px != 16)
    {
        if (outError) *outError = "Unsupported pixel format on the input.";
        return cudaErrorInvalidValue;
    }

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

    layout::Geometry g = p.geom;
    g.width = W; g.height = H;
    layout::Slots sl;
    PS_CUDA_RETURN(myLayout.update(g, stream, sl, outError), outError);

    if (sl.maxLen > Elem<uint32_t>::MAX_LINE)
    {
        if (outError) *outError = "A line is longer than 2^30 pixels.";
        return cudaErrorInvalidValue;
    }

    PS_CUDA_RETURN(ensureCapacity(N, sl.maxLen, outError), outError);

    int keptThreshInt = (int)((1.0f - p.threshold) * 256.0f + 0.5f) - 1;

    const int BS = 256;
    int grid = std::min(divUp(sl.count, BS), 65535 * 4);

    // Pixels outside a dome are not slots: they keep the input.
    if (sl.partial())
    {
        dim3 b(16, 16, 1);
        dim3 g2(divUp(W, b.x), divUp(H, b.y), 1);
        switch (px)
        {
            case 1:  passthroughKernel<uint8_t> <<<g2, b, 0, stream>>>(inSurf, outSurf, W, H); break;
            case 2:  passthroughKernel<uint16_t><<<g2, b, 0, stream>>>(inSurf, outSurf, W, H); break;
            case 4:  passthroughKernel<uint32_t><<<g2, b, 0, stream>>>(inSurf, outSurf, W, H); break;
            case 8:  passthroughKernel<uint64_t><<<g2, b, 0, stream>>>(inSurf, outSurf, W, H); break;
            default: passthroughKernel<pixio::Word16B><<<g2, b, 0, stream>>>(inSurf, outSurf, W, H); break;
        }
        PS_CUDA_CHECK_LAUNCH(outError);
    }

    const bool asc           = (p.order == Order::Ascending);
    // Glow, Tint and Map need each pixel's place along its smear, which takes the second scan.
    const bool effectNeedsSpan = p.effect == Effect::StreakGlow || p.effect == Effect::StreakTint
                              || p.effect == Effect::StreakMap;
    const bool needSecondary = p.fade || (p.stretchLength < 1.0f) || effectNeedsSpan;
    const bool runFwd        = asc ? true : needSecondary;
    const bool runBack       = asc ? needSecondary : true;

    const bool depthActive  = (p.depthTex.tex != 0 && p.depthCompare != DepthCompare::Off);
    const bool maskActive   = (p.maskTex.tex  != 0);
    const bool regionActive = depthActive || maskActive;

    const bool needRegionPass = regionActive && (depthActive || p.confine);
    const bool inlineRegion   = regionActive && !needRegionPass;

    const uint8_t* regionPtr = nullptr;
    uint8_t*       regionOut = nullptr;
    if (needRegionPass)
    {
        regionKernel<<<grid, BS, 0, stream>>>(
            sl,
            p.depthTex, p.depthCompare, p.depthChannel, p.depthMap,
            p.depthValue, p.depthTol, p.depthMin, p.depthMax,
            p.maskTex, p.maskThreshold, myRegion);
        PS_CUDA_CHECK_LAUNCH(outError);
        regionPtr = myRegion;
    }
    else if (inlineRegion)
    {
        regionOut = myRegion;
    }

    #define PS_RUN(E, PREC, SEM, WORD)                                                  \
        return runStages<E, PREC, SEM, WORD>(                                           \
            inSurf, outSurf, p, stream, outError, grid, BS, sl,                          \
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

}
