#ifndef DEPTHMAP_H
#define DEPTHMAP_H

#include <cstdint>
#include <cmath>
#include <cstring>
#include "cuda_runtime.h"

namespace depthmap {

enum class Units : int32_t
{
    Auto       = 0,
    Normalized = 1,
    Raw        = 2,
};

// The depth tests compare raw * scale + offset, so every unit choice costs one FMA.
// measure, when set, points at two ordered-float words (min, max) the kernel folds into.
struct DepthMap
{
    float     scale   = 1.0f;
    float     offset  = 0.0f;
    uint32_t* measure = nullptr;
};

// Floats mapped to uints that sort the same way, so atomicMin/atomicMax work on them.
#if defined(__CUDACC__)
__host__ __device__
#endif
inline uint32_t toOrdered(float f)
{
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

inline float fromOrdered(uint32_t u)
{
    u = (u & 0x80000000u) ? (u & 0x7fffffffu) : ~u;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

#if defined(__CUDACC__)

// One atomic pair per warp, not per pixel. Zero and non-finite samples are skipped: depth
// sensors write 0 where they have no reading.
__device__ __forceinline__ void accumulate(uint32_t* measure, float d)
{
    const bool ok = isfinite(d) && d != 0.0f;
    uint32_t lo = ok ? toOrdered(d) : 0xffffffffu;
    uint32_t hi = ok ? toOrdered(d) : 0u;

    const unsigned active = __activemask();
    for (int o = 16; o > 0; o >>= 1)
    {
        const uint32_t olo = __shfl_down_sync(active, lo, o);
        const uint32_t ohi = __shfl_down_sync(active, hi, o);
        const int      src = (int)(threadIdx.x & 31u) + o;
        if (src < 32 && (active >> src) & 1u)
        {
            lo = min(lo, olo);
            hi = max(hi, ohi);
        }
    }
    const int leader = __ffs((int)active) - 1;
    if ((int)(threadIdx.x & 31u) == leader && lo <= hi)
    {
        atomicMin(&measure[0], lo);
        atomicMax(&measure[1], hi);
    }
}

__device__ __forceinline__ float apply(const DepthMap& m, float raw)
{
    if (m.measure) accumulate(m.measure, raw);
    return fmaf(raw, m.scale, m.offset);
}

#endif

// Host side: measures a float depth source's range on the GPU and reads it back a frame
// later, never waiting on the stream.
class RangeProbe
{
public:
    RangeProbe() = default;
    ~RangeProbe()
    {
        if (myEvent)  cudaEventDestroy(myEvent);
        if (myHost)   cudaFreeHost(myHost);
        if (myDevice) cudaFree(myDevice);
    }
    RangeProbe(const RangeProbe&) = delete;
    RangeProbe& operator=(const RangeProbe&) = delete;

    uint32_t* begin(cudaStream_t stream)
    {
        if (!myDevice)
        {
            if (cudaMalloc(&myDevice, 2 * sizeof(uint32_t)) != cudaSuccess) { myDevice = nullptr; return nullptr; }
            if (cudaMallocHost(&myHost, 2 * sizeof(uint32_t)) != cudaSuccess) { myHost = nullptr; return nullptr; }
            if (cudaEventCreateWithFlags(&myEvent, cudaEventDisableTiming) != cudaSuccess) { myEvent = nullptr; return nullptr; }
        }
        if (myPending) return nullptr;
        cudaMemsetAsync(myDevice,     0xff, sizeof(uint32_t), stream);
        cudaMemsetAsync(myDevice + 1, 0x00, sizeof(uint32_t), stream);
        return myDevice;
    }

    void end(cudaStream_t stream)
    {
        cudaMemcpyAsync(myHost, myDevice, 2 * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
        cudaEventRecord(myEvent, stream);
        myPending = true;
    }

    // True once with a fresh range when the last measurement has landed.
    bool poll(float& lo, float& hi)
    {
        if (!myPending || cudaEventQuery(myEvent) != cudaSuccess) return false;
        myPending = false;
        if (myHost[0] > myHost[1]) return false;
        lo = fromOrdered(myHost[0]);
        hi = fromOrdered(myHost[1]);
        return true;
    }

private:
    uint32_t*   myDevice  = nullptr;
    uint32_t*   myHost    = nullptr;
    cudaEvent_t myEvent   = nullptr;
    bool        myPending = false;
};

// Turns the Depth page into the scale and offset the kernels apply. Holds the smoothed
// measured range for Auto on float sources.
class Mapper
{
public:
    void reset() { myHave = false; }

    void feed(float lo, float hi)
    {
        if (!myHave) { myLo = lo; myHi = hi; myHave = true; return; }
        const float k = 0.2f;
        myLo += (lo - myLo) * k;
        myHi += (hi - myHi) * k;
    }

    DepthMap map(Units units, bool isFloat, float rawNear, float rawFar, bool invert) const
    {
        float n = 0.0f, f = 1.0f;
        if (units == Units::Raw)                  { n = rawNear; f = rawFar; }
        else if (units == Units::Auto && isFloat && myHave) { n = myLo; f = myHi; }

        float span = f - n;
        if (fabsf(span) < 1e-12f) span = (span < 0.0f) ? -1e-12f : 1e-12f;

        DepthMap m;
        m.scale  = 1.0f / span;
        m.offset = -n * m.scale;
        if (invert) { m.scale = -m.scale; m.offset = 1.0f - m.offset; }
        return m;
    }

    bool  measured() const { return myHave; }
    float lo()       const { return myLo; }
    float hi()       const { return myHi; }

private:
    bool  myHave = false;
    float myLo   = 0.0f;
    float myHi   = 1.0f;
};

inline const char* kUnitNames[3]  = { "Auto", "Normalized", "Raw" };
inline const char* kUnitLabels[3] = { "Auto", "Already 0-1", "Raw (Near / Far)" };

} // namespace depthmap

#endif
