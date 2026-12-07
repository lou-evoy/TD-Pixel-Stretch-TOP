#ifndef LAYOUT_CUH
#define LAYOUT_CUH

// The table builder. Include from exactly one .cu file per project.

#include "Layout.h"

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

#include <algorithm>
#include <cmath>

namespace layout {

static constexpr float kPi  = 3.14159265358979f;
static constexpr float k2Pi = 6.28318530717959f;

// The geometry turned into numbers the build kernel uses directly.
struct Prepared
{
    Direction dir;
    float cx, cy;              // pixels
    float dx, dy;              // Angle: direction along the line
    float invSpacing;
    float start;               // radians
    float lineOffset;          // keeps Angle line ids positive
    int   rays;                // Radial
    float invRadius;           // Dome, 1 / fisheye radius in pixels
    float halfFov;             // Dome, radians from the centre to the rim
    float step;                // Dome, radians per line
    int   meridians;           // Dome
    int   domeLines;
    float P[3], E1[3], E2[3];  // Dome pole and the frame around it

    // Build key: line in the high bits, position below. A narrow key quantises the position
    // into posBits so the whole key fits 32 bits and the sort takes half the passes.
    uint32_t maxLines;         // line ids stay below this
    float    posMin, posScale; // position -> 0 .. 2^posBits - 1
    int      posBits;          // 32 on the wide (64-bit) key
    int      lineBits;
};

static __device__ __forceinline__ float wrap2Pi(float a)
{
    a = fmodf(a, k2Pi);
    return (a < 0.0f) ? a + k2Pi : a;
}

// Order-preserving float -> uint, so the position sorts as a plain key.
static __device__ __forceinline__ uint32_t orderedPos(float f)
{
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

static __device__ __forceinline__ bool classify(const Prepared& g, int x, int y,
                                                uint32_t& line, float& pos)
{
    const float px = (float)x + 0.5f - g.cx;
    const float py = (float)y + 0.5f - g.cy;

    switch (g.dir)
    {
        case Direction::Angle:
        {
            // From the image corner, not the centre: at 0 and 90 degrees pixel centres then
            // sit half way between line boundaries, so rows and columns come out exact.
            const float ax = (float)x + 0.5f, ay = (float)y + 0.5f;
            const float across = -ax * g.dy + ay * g.dx;
            line = (uint32_t)floorf(across * g.invSpacing + g.lineOffset);
            pos  = ax * g.dx + ay * g.dy;
            return true;
        }
        case Direction::Radial:
        {
            const float a = wrap2Pi(atan2f(py, px) - g.start);
            line = min((uint32_t)(a * (1.0f / k2Pi) * (float)g.rays), (uint32_t)(g.rays - 1));
            pos  = sqrtf(px * px + py * py);
            return true;
        }
        case Direction::Circular:
        {
            line = (uint32_t)(sqrtf(px * px + py * py) * g.invSpacing);
            pos  = wrap2Pi(atan2f(py, px) - g.start);
            return true;
        }
        case Direction::Dome:
        default:
        {
            const float dxn = px * g.invRadius, dyn = py * g.invRadius;
            const float rho = sqrtf(dxn * dxn + dyn * dyn);
            if (rho > 1.0f) return false;
            const float phi = rho * g.halfFov;
            float sp, cp; sincosf(phi, &sp, &cp);
            const float inv = (rho > 0.0f) ? 1.0f / rho : 0.0f;
            const float v0 = sp * dxn * inv, v1 = sp * dyn * inv, v2 = cp;

            const float c   = fminf(fmaxf(v0 * g.P[0] + v1 * g.P[1] + v2 * g.P[2], -1.0f), 1.0f);
            const float col = acosf(c);
            const float lon = wrap2Pi(atan2f(v0 * g.E2[0] + v1 * g.E2[1] + v2 * g.E2[2],
                                             v0 * g.E1[0] + v1 * g.E1[1] + v2 * g.E1[2])
                                      - g.start);
            if (g.domeLines == (int)DomeLines::Rings)
            {
                line = (uint32_t)(col / g.step);
                pos  = lon;
            }
            else
            {
                line = min((uint32_t)(lon * (1.0f / k2Pi) * (float)g.meridians),
                           (uint32_t)(g.meridians - 1));
                pos  = col;
            }
            return true;
        }
    }
}

template <typename K>
__global__ void layoutKeysKernel(Prepared g, int W, int H,
                                 K* __restrict__ keys, uint32_t* __restrict__ vals)
{
    const int N = W * H;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += gridDim.x * blockDim.x)
    {
        const int y = i / W, x = i - y * W;
        uint32_t line; float pos;
        K key = ~(K)0;
        if (classify(g, x, y, line, pos))
        {
            uint32_t q;
            if constexpr (sizeof(K) == 8) q = orderedPos(pos);
            else q = (uint32_t)fminf(fmaxf((pos - g.posMin) * g.posScale, 0.0f),
                                     (float)((1u << g.posBits) - 1u));
            key = ((K)line << g.posBits) | (K)q;
        }
        keys[i] = key;
        vals[i] = (uint32_t)x | ((uint32_t)y << 16);
    }
}

template <typename K>
static __device__ __forceinline__ bool isHead(const K* keys, int k, int shift)
{
    if (keys[k] == ~(K)0) return false;
    return k == 0 || (keys[k] >> shift) != (keys[k - 1] >> shift);
}

// 1 where a line starts: fed straight into the scan, so no flag array is written.
template <typename K>
struct HeadFlag
{
    const K* keys;
    int      shift;
    __host__ __device__ uint32_t operator()(int k) const
    {
        if (keys[k] == ~(K)0) return 0u;
        return (k == 0 || (keys[k] >> shift) != (keys[k - 1] >> shift)) ? 1u : 0u;
    }
};

template <typename K>
using HeadIter = thrust::transform_iterator<HeadFlag<K>, thrust::counting_iterator<int>>;

template <typename K>
static HeadIter<K> headIter(const K* keys, int shift)
{
    return thrust::make_transform_iterator(thrust::counting_iterator<int>(0), HeadFlag<K>{ keys, shift });
}

// After the scan, line[k] holds the 1-based line number of slot k.
template <typename K>
__global__ void layoutStartKernel(const K* __restrict__ keys, int N, int shift,
                                  uint32_t* __restrict__ line, uint32_t* __restrict__ start,
                                  uint32_t* __restrict__ counts)
{
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < N; k += gridDim.x * blockDim.x)
    {
        if (keys[k] == ~(K)0) continue;
        const uint32_t ln = line[k] - 1u;
        line[k] = ln;
        if (isHead(keys, k, shift)) start[ln] = (uint32_t)k;
        if (k == N - 1 || keys[k + 1] == ~(K)0)   // the last slot
        {
            counts[0] = (uint32_t)k + 1u;   // slots
            counts[1] = ln + 1u;            // lines
        }
    }
}

struct LengthClasses
{
    int32_t cap[Table::kMaxClasses];
    int32_t n;
};

// Over lines, not slots: each line's length from its start and the next, the longest into
// counts[2], start[lines] = slots to close the last line, and the length classes into
// counts[3 ..].
__global__ void layoutLenKernel(uint32_t* __restrict__ start, uint32_t* __restrict__ counts,
                                LengthClasses lc)
{
    __shared__ uint32_t cls[Table::kMaxClasses + 1];
    if (threadIdx.x <= Table::kMaxClasses) cls[threadIdx.x] = 0;
    __syncthreads();
    const uint32_t slots = counts[0], lines = counts[1];
    uint32_t longest = 0;
    for (uint32_t ln = blockIdx.x * blockDim.x + threadIdx.x; ln < lines; ln += gridDim.x * blockDim.x)
    {
        const uint32_t end = (ln + 1 < lines) ? start[ln + 1] : slots;
        const uint32_t len = end - start[ln];
        longest = max(longest, len);
        if (lc.n > 0)
        {
            int c = 0;
            while (c < lc.n && len > (uint32_t)lc.cap[c]) ++c;
            atomicAdd(&cls[c], 1u);
        }
    }
    __syncthreads();
    if (lc.n > 0 && threadIdx.x <= (unsigned)lc.n && cls[threadIdx.x])
        atomicAdd(&counts[3 + threadIdx.x], cls[threadIdx.x]);
    for (int o = 16; o > 0; o >>= 1) longest = max(longest, __shfl_down_sync(0xffffffffu, longest, o));
    if ((threadIdx.x & 31) == 0 && longest) atomicMax(&counts[2], longest);
    if (blockIdx.x == 0 && threadIdx.x == 0) start[lines] = slots;
}

static int bitsFor(uint32_t n)
{
    int b = 1;
    while (b < 32 && (1u << b) < n) ++b;
    return b;
}

// Every build kernel and sort for one key width.
template <typename K>
static cudaError_t buildPasses(const Prepared& pr, int W, int H, int grid, int BS,
                               void* keys, void* keysAlt, uint32_t* vals, uint32_t* xy,
                               uint32_t* line, uint32_t* start, uint32_t* counts,
                               const LengthClasses& lc, void* temp, size_t tempBytes,
                               cudaStream_t stream)
{
    const int N = W * H;
    const int shift = pr.posBits;
    const int endBit = pr.lineBits + pr.posBits;
    K* k0 = (K*)keys; K* k1 = (K*)keysAlt;
    cudaError_t e;

    layoutKeysKernel<K><<<grid, BS, 0, stream>>>(pr, W, H, k0, vals);
    if ((e = cudaGetLastError()) != cudaSuccess) return e;
    size_t bytes = tempBytes;
    // endBit + 1: the all-ones "outside" key must still sort last.
    const int sortEnd = (endBit + 1 > (int)(8 * sizeof(K))) ? (int)(8 * sizeof(K)) : endBit + 1;
    if ((e = cub::DeviceRadixSort::SortPairs(temp, bytes, k0, k1, vals, xy, N, 0, sortEnd,
                                             stream)) != cudaSuccess) return e;
    bytes = tempBytes;
    if ((e = cub::DeviceScan::InclusiveSum(temp, bytes, headIter<K>(k1, shift), line, N,
                                           stream)) != cudaSuccess)
        return e;
    if ((e = cudaMemsetAsync(counts, 0, (4 + Table::kMaxClasses) * sizeof(uint32_t), stream))
        != cudaSuccess) return e;
    layoutStartKernel<K><<<grid, BS, 0, stream>>>(k1, N, shift, line, start, counts);
    if ((e = cudaGetLastError()) != cudaSuccess) return e;
    const int lineGrid = (int)std::min<uint32_t>((pr.maxLines + 255u) / 256u + 1u, 1024u);
    layoutLenKernel<<<lineGrid, 256, 0, stream>>>(start, counts, lc);
    return cudaGetLastError();
}

static Prepared prepare(const Geometry& g)
{
    const float deg = kPi / 180.0f;
    Prepared p{};
    p.dir        = g.dir;
    p.cx         = g.cx * (float)g.width;
    p.cy         = g.cy * (float)g.height;
    p.invSpacing = 1.0f / fmaxf(g.spacing, 0.01f);
    p.start      = g.start * deg;

    p.dx = cosf(g.angle * deg);
    p.dy = sinf(g.angle * deg);

    // Farthest corner from the centre: the longest any line can reach.
    const float fx = fmaxf(p.cx, (float)g.width  - p.cx);
    const float fy = fmaxf(p.cy, (float)g.height - p.cy);
    const float reach = sqrtf(fx * fx + fy * fy);
    const float diag  = sqrtf((float)g.width * g.width + (float)g.height * g.height);
    p.lineOffset = ceilf(diag * p.invSpacing) + 1.0f;

    p.rays  = (int)fmaxf(1.0f, roundf(k2Pi * reach * p.invSpacing));

    const float rPx = fmaxf(g.radius, 0.01f) * 0.5f * (float)(g.width < g.height ? g.width : g.height);
    p.invRadius = 1.0f / rPx;
    p.halfFov   = fminf(fmaxf(g.fov, 1.0f), 360.0f) * 0.5f * deg;
    p.step      = p.halfFov / rPx * fmaxf(g.spacing, 0.01f);
    p.meridians = (int)fmaxf(1.0f, roundf(k2Pi / p.step));
    p.domeLines = (int)g.domeLines;

    // Upper bounds on line ids and the span of positions, per direction.
    float lo = 0.0f, hi = k2Pi;
    double lines = 1.0;
    switch (g.dir)
    {
        case Direction::Angle:
            lines = 2.0 * (double)p.lineOffset + 2.0;
            hi = (float)(g.width + g.height); lo = -hi;
            break;
        case Direction::Radial:   lines = p.rays; lo = 0.0f; hi = reach; break;
        case Direction::Circular: lines = ceil(reach * p.invSpacing) + 2.0; break;
        case Direction::Dome:
        default:
            if (g.domeLines == DomeLines::Rings) lines = ceil(kPi / p.step) + 2.0;
            else { lines = p.meridians; hi = kPi; }
            break;
    }
    p.maxLines = (uint32_t)std::min(lines, 4.0e9);
    p.lineBits = bitsFor(p.maxLines + 1u);   // + 1: keep the all-ones "outside" key free
    p.posBits  = (p.lineBits <= 15) ? 32 - p.lineBits : 32;
    p.posMin   = lo;
    p.posScale = (p.posBits >= 32) ? 0.0f
               : (float)((1u << p.posBits) - 1u) / fmaxf(hi - lo, 1e-6f);

    const float t = g.tilt * deg, d = g.tiltDir * deg;
    const float st = sinf(t), ct = cosf(t), sd = sinf(d), cd = cosf(d);
    p.P[0]  = st * cd; p.P[1]  = st * sd; p.P[2]  = ct;
    p.E1[0] = ct * cd; p.E1[1] = ct * sd; p.E1[2] = -st;
    p.E2[0] = -sd;     p.E2[1] = cd;      p.E2[2] = 0.0f;
    return p;
}

#define LAYOUT_TRY(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { status = e_; goto done; } } while (0)

Table::~Table()
{
    release();
}

void Table::releaseScratch()
{
    cudaFree(myKeys);    myKeys    = nullptr;
    cudaFree(myKeysAlt); myKeysAlt = nullptr;
    cudaFree(myVals);    myVals    = nullptr;
    cudaFree(myCounts);  myCounts  = nullptr;
    cudaFree(myTemp);    myTemp    = nullptr;
    myTempBytes  = 0;
    myScratchCap = 0;
}

void Table::release()
{
    releaseScratch();
    cudaFree(myXY);    myXY    = nullptr;
    cudaFree(myLine);  myLine  = nullptr;
    cudaFree(myStart); myStart = nullptr;
    myCap   = 0;
    myValid = false;
}

void Table::setLengthClasses(const int32_t* caps, int n)
{
    n = n < 0 ? 0 : (n > kMaxClasses ? kMaxClasses : n);
    bool same = (n == myClasses);
    for (int c = 0; c < n && same; ++c) same = (myClassCaps[c] == caps[c]);
    if (same) return;
    myClasses = n;
    for (int c = 0; c < n; ++c) myClassCaps[c] = caps[c];
    myValid = false;   // recount on the next update()
}

cudaError_t Table::update(const Geometry& g, cudaStream_t stream, Slots& out, const char** err)
{
    if (!g.tabled())
    {
        if (myXY || myKeys) release();
        out = analyticSlots(g.width, g.height, g.dir == Direction::Vertical);
        return cudaSuccess;
    }
    if (myValid && myGeom.same(g))
    {
        if (myKeys) releaseScratch();   // held still for a frame: hand the memory back
        out = mySlots;
        return cudaSuccess;
    }

    const int N = g.width * g.height;
    const int BS = 256;
    const int grid = (int)std::min<int64_t>(((int64_t)N + BS - 1) / BS, 65535 * 4);

    cudaError_t status = cudaSuccess;
    size_t sortBytes = 0, scanBytes = 0;
    uint32_t host[4 + kMaxClasses] = {};

    myValid = false;
    if (N > myCap)
    {
        cudaFree(myXY);    myXY    = nullptr;
        cudaFree(myLine);  myLine  = nullptr;
        cudaFree(myStart); myStart = nullptr;
        myCap = 0;
        LAYOUT_TRY(cudaMalloc(&myXY,    (size_t)N * sizeof(uint32_t)));
        LAYOUT_TRY(cudaMalloc(&myLine,  (size_t)N * sizeof(uint32_t)));
        LAYOUT_TRY(cudaMalloc(&myStart, ((size_t)N + 1) * sizeof(uint32_t)));
        myCap = N;
    }
    if (N > myScratchCap)
    {
        releaseScratch();
        LAYOUT_TRY(cudaMalloc(&myKeys,    (size_t)N * sizeof(unsigned long long)));
        LAYOUT_TRY(cudaMalloc(&myKeysAlt, (size_t)N * sizeof(unsigned long long)));
        LAYOUT_TRY(cudaMalloc(&myVals,    (size_t)N * sizeof(uint32_t)));
        LAYOUT_TRY(cudaMalloc(&myCounts,  (4 + kMaxClasses) * sizeof(uint32_t)));
        LAYOUT_TRY(cub::DeviceRadixSort::SortPairs(nullptr, sortBytes, myKeys, myKeysAlt,
                                                   myVals, myXY, N));
        {
            size_t narrow = 0;
            LAYOUT_TRY(cub::DeviceRadixSort::SortPairs(nullptr, narrow, (uint32_t*)myKeys,
                                                       (uint32_t*)myKeysAlt, myVals, myXY, N));
            if (narrow > sortBytes) sortBytes = narrow;
        }
        {
            size_t s32 = 0, s64 = 0;
            LAYOUT_TRY(cub::DeviceScan::InclusiveSum(nullptr, s32,
                headIter<uint32_t>((const uint32_t*)myKeysAlt, 0), myLine, N));
            LAYOUT_TRY(cub::DeviceScan::InclusiveSum(nullptr, s64,
                headIter<unsigned long long>(myKeysAlt, 0), myLine, N));
            scanBytes = s32 > s64 ? s32 : s64;
        }
        myTempBytes = sortBytes > scanBytes ? sortBytes : scanBytes;
        LAYOUT_TRY(cudaMalloc(&myTemp, myTempBytes));
        myScratchCap = N;
    }

    {
        const Prepared pr = prepare(g);
        LengthClasses lc{};
        lc.n = myClasses;
        for (int c = 0; c < myClasses; ++c) lc.cap[c] = myClassCaps[c];
        if (pr.posBits < 32)
            LAYOUT_TRY((buildPasses<uint32_t>(pr, g.width, g.height, grid, BS, myKeys, myKeysAlt,
                myVals, myXY, myLine, myStart, myCounts, lc, myTemp, myTempBytes, stream)));
        else
            LAYOUT_TRY((buildPasses<unsigned long long>(pr, g.width, g.height, grid, BS, myKeys,
                myKeysAlt, myVals, myXY, myLine, myStart, myCounts, lc, myTemp, myTempBytes,
                stream)));
    }
    LAYOUT_TRY(cudaMemcpyAsync(host, myCounts, sizeof(host), cudaMemcpyDeviceToHost, stream));
    LAYOUT_TRY(cudaStreamSynchronize(stream));

    if (host[0] == 0)
    {
        if (err) *err = "No pixels fall inside the dome circle: check Dome Radius and Center.";
        status = cudaErrorInvalidValue;
        goto done;
    }

    // layoutLenKernel closed the last line: start[lines] == count.

    mySlots = Slots{};
    mySlots.xy     = myXY;
    mySlots.line   = myLine;
    mySlots.start  = myStart;
    mySlots.W      = g.width;
    mySlots.H      = g.height;
    mySlots.count  = (int32_t)host[0];
    mySlots.lines  = (int32_t)host[1];
    mySlots.maxLen = (int32_t)host[2];
    mySlots.L      = mySlots.maxLen;
    mySlots.closed = g.loops() ? 1 : 0;
    for (int c = 0; c <= kMaxClasses; ++c) myClassCount[c] = (c <= myClasses) ? host[3 + c] : 0u;
    myGeom  = g;
    myValid = true;
    ++myVersion;
    out = mySlots;

done:
    if (status != cudaSuccess)
    {
        if (err && !*err) *err = "Could not build the line layout (out of GPU memory?).";
        release();
    }
    return status;
}

#undef LAYOUT_TRY

} // namespace layout

#endif
