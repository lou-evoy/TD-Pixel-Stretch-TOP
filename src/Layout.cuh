#ifndef LAYOUT_CUH
#define LAYOUT_CUH

// The table builder. Include from exactly one .cu file per project.

#include "Layout.h"

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/block/block_radix_sort.cuh>
#include <cooperative_groups.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

#include <algorithm>
#include <cmath>

namespace layout {

namespace cg = cooperative_groups;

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
    float domeCx, domeCy;      // Dome, fisheye circle centre: the middle of the image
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
            const float dxn = ((float)x + 0.5f - g.domeCx) * g.invRadius;
            const float dyn = ((float)y + 0.5f - g.domeCy) * g.invRadius;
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

// Adds this lane to counter[id] and returns its slot: the counter's old value plus its rank
// among the lanes with the same id. One atomic per distinct id in the warp, since rows and
// rings put most of a warp on one line.
static __device__ __forceinline__ uint32_t claim(uint32_t* counter, uint32_t id)
{
    const cg::coalesced_group active = cg::coalesced_threads();
    const cg::coalesced_group peers  = cg::labeled_partition(active, id);
    uint32_t base = 0;
    if (peers.thread_rank() == 0) base = atomicAdd(&counter[id], (uint32_t)peers.size());
    return peers.shfl(base, 0) + (uint32_t)peers.thread_rank();
}

// Every pixel's key: line in the high bits, position below; ~0 outside a dome. With hist, also
// counts the pixels of every line. vals (reference build only) gets the pixel.
template <typename K>
__global__ void layoutKeysKernel(Prepared g, int W, int H,
                                 K* __restrict__ keys, uint32_t* __restrict__ vals,
                                 uint32_t* __restrict__ hist)
{
    const int N = W * H;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += gridDim.x * blockDim.x)
    {
        const int y = i / W, x = i - y * W;
        uint32_t line; float pos;
        K key = ~(K)0;
        if (classify(g, x, y, line, pos))
        {
            line = min(line, g.maxLines - 1u);
            uint32_t q;
            if constexpr (sizeof(K) == 8) q = orderedPos(pos);
            else
            {
                // Clamp as an integer: from 25 bits up, (float)(2^b - 1) rounds to 2^b, which
                // would carry into the line bits and put the pixel on the next line.
                const uint32_t top = (1u << g.posBits) - 1u;
                q = min((uint32_t)fminf(fmaxf((pos - g.posMin) * g.posScale, 0.0f),
                                        (float)(1u << g.posBits)), top);
            }
            key = ((K)line << g.posBits) | (K)q;
            if (hist) claim(hist, line);
        }
        keys[i] = key;
        if (vals) vals[i] = (uint32_t)x | ((uint32_t)y << 16);
    }
}

// ---- The bucket build: count every line, give each its slots, drop every pixel into its
// line, then sort each line in one block's shared memory. Same table as one sort over all
// pixels by (line, position, pixel), at a fraction of the memory traffic.

// A raw line's pixel count, with a 1 in the high half if it has any: one scan then gives both
// its first slot (low half) and its table line, empty lines skipped (high half).
struct PackLine
{
    const uint32_t* hist;
    __host__ __device__ unsigned long long operator()(int r) const
    {
        const uint32_t n = hist[r];
        return (unsigned long long)n | ((unsigned long long)(n != 0u) << 32);
    }
};

using ScanIn = thrust::transform_iterator<PackLine, thrust::counting_iterator<int>>;

static ScanIn scanIn(const uint32_t* hist)
{
    return thrust::make_transform_iterator(thrust::counting_iterator<int>(0), PackLine{ hist });
}

// Lines are sorted in tiers by length, one block shape per tier. A line longer than the last
// tier the GPU can run sends the whole build to the reference sort.
static constexpr int kTiers = 7;

static __host__ __device__ __forceinline__ int32_t tierCap(int t)
{
    return t == 0 ? 256 : t == 1 ? 512 : t == 2 ? 1024 : t == 3 ? 2048
         : t == 4 ? 4096 : t == 5 ? 8192 : 16384;
}

// Every tier's lines in one array; tier t's list starts at off[t].
struct TierLists
{
    uint32_t* list;
    uint32_t  off[kTiers + 1];
};

// The counts the host reads: [0] slots, [1] lines, [2] longest, [3 ..] length classes,
// [kCountTier ..] lines per tier, the last one lines too long for any tier.
static constexpr int kCountTier  = 4 + Table::kMaxClasses;
static constexpr int kCountWords = kCountTier + kTiers + 1;

// Each pixel to the next free slot of its line: position in the high half, pixel below.
template <typename K>
__global__ void layoutScatterKernel(const K* __restrict__ keys, int W, int N, int shift,
                                    uint32_t* __restrict__ cursor,
                                    unsigned long long* __restrict__ bucket)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += gridDim.x * blockDim.x)
    {
        const K key = keys[i];
        if (key == ~(K)0) continue;
        const uint32_t raw  = (uint32_t)(key >> shift);
        const uint32_t slot = claim(cursor, raw);
        const int y = i / W, x = i - y * W;
        const uint32_t q = (uint32_t)(key & (((K)1 << shift) - 1u));
        bucket[slot] = ((unsigned long long)q << 32) | ((uint32_t)x | ((uint32_t)y << 16));
    }
}

template <int THREADS, int ITEMS>
union TierSmem
{
    typename cub::BlockRadixSort<uint32_t, THREADS, ITEMS, uint32_t>::TempStorage sort;
    uint32_t q[THREADS * ITEMS];
};

// One line per block: its pixels sorted by position, equal positions in pixel order, written
// as the line's slots.
template <int THREADS, int ITEMS>
__global__ void __launch_bounds__(THREADS)
layoutTierKernel(const uint32_t* __restrict__ list, const uint32_t* __restrict__ hist,
                 const unsigned long long* __restrict__ scan,
                 const unsigned long long* __restrict__ bucket, int endBit,
                 uint32_t* __restrict__ xy, uint32_t* __restrict__ line)
{
    extern __shared__ __align__(16) unsigned char tierSmemRaw[];
    TierSmem<THREADS, ITEMS>& sm = *reinterpret_cast<TierSmem<THREADS, ITEMS>*>(tierSmemRaw);
    const uint32_t raw = list[blockIdx.x];
    const unsigned long long s = scan[raw];
    const uint32_t first = (uint32_t)s, id = (uint32_t)(s >> 32);
    const int n = (int)hist[raw];

    // Striped loads coalesce; the bucket's order is arbitrary anyway. Padding has the bit above
    // every position set, so it sorts after the line.
    uint32_t key[ITEMS], val[ITEMS];
#pragma unroll
    for (int i = 0; i < ITEMS; ++i)
    {
        const int r = i * THREADS + (int)threadIdx.x;
        if (r < n)
        {
            const unsigned long long b = bucket[first + r];
            key[i] = (uint32_t)(b >> 32);
            val[i] = (uint32_t)b;
        }
        else { key[i] = 0xffffffffu; val[i] = 0xffffffffu; }
    }
    cub::BlockRadixSort<uint32_t, THREADS, ITEMS, uint32_t>(sm.sort)
        .SortBlockedToStriped(key, val, 0, endBit);
    __syncthreads();

    uint32_t* out = xy + first;
#pragma unroll
    for (int i = 0; i < ITEMS; ++i)
    {
        const int r = i * THREADS + (int)threadIdx.x;
        if (r < n) { sm.q[r] = key[i]; out[r] = val[i]; line[first + r] = id; }
    }
    __syncthreads();

    // Equal positions go in pixel order, as the stable reference sort leaves them. Such runs
    // are rare and short; the thread at a run's first slot sorts it.
    for (int i = 0; i < ITEMS; ++i)
    {
        const int r = i * THREADS + (int)threadIdx.x;
        if (r >= n) break;
        const uint32_t qr = sm.q[r];
        if (r > 0 && sm.q[r - 1] == qr) continue;
        if (r + 1 >= n || sm.q[r + 1] != qr) continue;
        int end = r + 2;
        while (end < n && sm.q[end] == qr) ++end;
        for (int a = r + 1; a < end; ++a)
        {
            const uint32_t v = out[a];
            int b = a;
            for (; b > r && out[b - 1] > v; --b) out[b] = out[b - 1];
            out[b] = v;
        }
    }
}

template <int THREADS, int ITEMS>
static cudaError_t launchTier(uint32_t lines, const uint32_t* list, const uint32_t* hist,
                              const unsigned long long* scan, const unsigned long long* bucket,
                              int endBit, uint32_t* xy, uint32_t* line, cudaStream_t stream)
{
    if (lines == 0) return cudaSuccess;
    const size_t smem = sizeof(TierSmem<THREADS, ITEMS>);
    if (smem > 48 * 1024)
    {
        const cudaError_t e = cudaFuncSetAttribute(layoutTierKernel<THREADS, ITEMS>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        if (e != cudaSuccess) return e;
    }
    layoutTierKernel<THREADS, ITEMS><<<lines, THREADS, smem, stream>>>(list, hist, scan, bucket,
                                                                       endBit, xy, line);
    return cudaGetLastError();
}

// Tiers this GPU can run: the last needs 64+ KB of shared memory per block.
static int tiersAvailable()
{
    int dev = 0, optin = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return kTiers - 1;
    if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess)
        return kTiers - 1;
    return (size_t)optin >= sizeof(TierSmem<1024, 16>) ? kTiers : kTiers - 1;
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

// Over raw lines after the scan: each line's start, the scatter cursors, the tier lists, and
// the counts the host reads (slots, lines, longest, length classes, as layoutStartKernel +
// layoutLenKernel give them on the reference build; lines per tier).
__global__ void layoutLinesKernel(uint32_t rawLines, const uint32_t* __restrict__ hist,
                                  const unsigned long long* __restrict__ scan,
                                  uint32_t* __restrict__ cursor, uint32_t* __restrict__ start,
                                  uint32_t* __restrict__ counts, LengthClasses lc, TierLists tl)
{
    __shared__ uint32_t cls[Table::kMaxClasses + 1];
    if (threadIdx.x <= Table::kMaxClasses) cls[threadIdx.x] = 0;
    __syncthreads();
    uint32_t longest = 0;
    for (uint32_t r = blockIdx.x * blockDim.x + threadIdx.x; r <= rawLines; r += gridDim.x * blockDim.x)
    {
        const unsigned long long s = scan[r];
        const uint32_t slot = (uint32_t)s, id = (uint32_t)(s >> 32);
        if (r == rawLines)
        {
            counts[0] = slot;      // slots
            counts[1] = id;        // lines
            start[id] = slot;      // closes the last line
            continue;
        }
        cursor[r] = slot;
        const uint32_t len = hist[r];
        if (!len) continue;
        start[id] = slot;
        longest = max(longest, len);
        int t = 0;
        while (t < kTiers && len > (uint32_t)tierCap(t)) ++t;
        const uint32_t at = claim(counts + kCountTier, (uint32_t)t);
        if (t < kTiers) tl.list[tl.off[t] + at] = r;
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

    layoutKeysKernel<K><<<grid, BS, 0, stream>>>(pr, W, H, k0, vals, nullptr);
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
    if ((e = cudaMemsetAsync(counts, 0, kCountWords * sizeof(uint32_t), stream)) != cudaSuccess)
        return e;
    layoutStartKernel<K><<<grid, BS, 0, stream>>>(k1, N, shift, line, start, counts);
    if ((e = cudaGetLastError()) != cudaSuccess) return e;
    const int lineGrid = (int)std::min<uint32_t>((pr.maxLines + 255u) / 256u + 1u, 1024u);
    layoutLenKernel<<<lineGrid, 256, 0, stream>>>(start, counts, lc);
    return cudaGetLastError();
}

// The bucket build, first half: keys, line counts, line starts, tier lists, counts.
template <typename K>
static cudaError_t countLines(const Prepared& pr, int W, int H, int grid, int BS, void* keys,
                              uint32_t* start, uint32_t* counts, uint32_t* hist,
                              uint32_t* cursor, unsigned long long* scan, const LengthClasses& lc,
                              const TierLists& tl, void* temp, size_t tempBytes,
                              cudaStream_t stream)
{
    const uint32_t raw = pr.maxLines;
    cudaError_t e;
    if ((e = cudaMemsetAsync(hist, 0, ((size_t)raw + 1) * sizeof(uint32_t), stream)) != cudaSuccess)
        return e;
    if ((e = cudaMemsetAsync(counts, 0, kCountWords * sizeof(uint32_t), stream)) != cudaSuccess)
        return e;
    layoutKeysKernel<K><<<grid, BS, 0, stream>>>(pr, W, H, (K*)keys, nullptr, hist);
    if ((e = cudaGetLastError()) != cudaSuccess) return e;
    size_t bytes = tempBytes;
    if ((e = cub::DeviceScan::ExclusiveSum(temp, bytes, scanIn(hist), scan, (int)raw + 1, stream))
        != cudaSuccess) return e;
    const int lineGrid = (int)std::min<uint32_t>((raw + 256u) / 256u, 1024u);
    layoutLinesKernel<<<lineGrid, 256, 0, stream>>>(raw, hist, scan, cursor, start, counts, lc, tl);
    return cudaGetLastError();
}

// Second half, once the host knows how many lines each tier has: scatter, then sort every line.
template <typename K>
static cudaError_t sortLines(const Prepared& pr, int W, int H, int grid, int BS, const void* keys,
                             unsigned long long* bucket, uint32_t* xy, uint32_t* line,
                             const uint32_t* hist, uint32_t* cursor,
                             const unsigned long long* scan, const TierLists& tl,
                             const uint32_t* tierLines, cudaStream_t stream)
{
    cudaError_t e;
    layoutScatterKernel<K><<<grid, BS, 0, stream>>>((const K*)keys, W, W * H, pr.posBits, cursor,
                                                    bucket);
    if ((e = cudaGetLastError()) != cudaSuccess) return e;
    // Narrow positions use posBits; the padding's bit just above sorts it last.
    const int endBit = pr.posBits < 32 ? pr.posBits + 1 : 32;
    const uint32_t* L = tl.list;
#define LAYOUT_TIER(t, T, I) \
    if ((e = launchTier<T, I>(tierLines[t], L + tl.off[t], hist, scan, bucket, endBit, xy, line, \
                              stream)) != cudaSuccess) return e;
    LAYOUT_TIER(0, 128, 2)
    LAYOUT_TIER(1, 128, 4)
    LAYOUT_TIER(2, 128, 8)
    LAYOUT_TIER(3, 128, 16)
    LAYOUT_TIER(4, 256, 16)
    LAYOUT_TIER(5, 512, 16)
    LAYOUT_TIER(6, 1024, 16)
#undef LAYOUT_TIER
    return cudaSuccess;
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

    // Dome: the fisheye circle is centred and touches the shorter edge, like a dome master.
    const float rPx = 0.5f * (float)(g.width < g.height ? g.width : g.height);
    p.domeCx    = 0.5f * (float)g.width;
    p.domeCy    = 0.5f * (float)g.height;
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

    // Dome pole: Center is the point on the fisheye where it sits. Its distance from the
    // middle, in fisheye radii, is its angle from the zenith (equidistant fisheye, as in
    // classify), so the pole lands exactly under Center; past the rim it goes below the view.
    const float ox = (p.cx - p.domeCx) * p.invRadius, oy = (p.cy - p.domeCy) * p.invRadius;
    const float t  = sqrtf(ox * ox + oy * oy) * p.halfFov;
    const float d  = atan2f(oy, ox);
    const float st = sinf(t), ct = cosf(t), sd = sinf(d), cd = cosf(d), k = 1.0f - ct;
    p.P[0]  = st * cd; p.P[1]  = st * sd; p.P[2]  = ct;
    // The zenith's frame carried along the great circle to the pole, so the rings' start
    // turns smoothly as Center crosses the middle.
    p.E1[0] = ct + sd * sd * k; p.E1[1] = -sd * cd * k;     p.E1[2] = -cd * st;
    p.E2[0] = -sd * cd * k;     p.E2[1] = ct + cd * cd * k; p.E2[2] = -sd * st;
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
    cudaFree(myHist);    myHist    = nullptr;
    cudaFree(myCursor);  myCursor  = nullptr;
    cudaFree(myScan);    myScan    = nullptr;
    cudaFree(myTierList); myTierList = nullptr;
    myTierCap    = 0;
    myTempBytes  = 0;
    myScratchCap = 0;
    myRawCap     = 0;
}

cudaError_t Table::ensureTemp(size_t bytes)
{
    if (bytes <= myTempBytes) return cudaSuccess;
    cudaFree(myTemp); myTemp = nullptr; myTempBytes = 0;
    const cudaError_t e = cudaMalloc(&myTemp, bytes);
    if (e == cudaSuccess) myTempBytes = bytes;
    return e;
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
        // Held still for a while: hand the build memory back. Not on the first still frame,
        // so geometry that changes in steps (every other frame, say) doesn't reallocate.
        if (myKeys && ++myStill >= kKeepScratchFrames) releaseScratch();
        out = mySlots;
        return cudaSuccess;
    }
    myStill = 0;

    const int N = g.width * g.height;
    const int BS = 256;
    const int grid = (int)std::min<int64_t>(((int64_t)N + BS - 1) / BS, 65535 * 4);

    cudaError_t status = cudaSuccess;
    uint32_t host[kCountWords] = {};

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
        LAYOUT_TRY(cudaMalloc(&myCounts,  kCountWords * sizeof(uint32_t)));
        myScratchCap = N;
    }

    {
        const Prepared pr = prepare(g);
        LengthClasses lc{};
        lc.n = myClasses;
        for (int c = 0; c < myClasses; ++c) lc.cap[c] = myClassCaps[c];
        const bool narrow = pr.posBits < 32;

        // The reference build: one radix sort over every pixel by (line, position).
        auto reference = [&]() -> cudaError_t {
            cudaError_t e;
            size_t sortBytes = 0, scanBytes = 0;
            if (narrow)
            {
                if ((e = cub::DeviceRadixSort::SortPairs(nullptr, sortBytes, (uint32_t*)myKeys,
                        (uint32_t*)myKeysAlt, myVals, myXY, N)) != cudaSuccess) return e;
                if ((e = cub::DeviceScan::InclusiveSum(nullptr, scanBytes,
                        headIter<uint32_t>((const uint32_t*)myKeysAlt, 0), myLine, N)) != cudaSuccess)
                    return e;
            }
            else
            {
                if ((e = cub::DeviceRadixSort::SortPairs(nullptr, sortBytes, myKeys, myKeysAlt,
                        myVals, myXY, N)) != cudaSuccess) return e;
                if ((e = cub::DeviceScan::InclusiveSum(nullptr, scanBytes,
                        headIter<unsigned long long>(myKeysAlt, 0), myLine, N)) != cudaSuccess)
                    return e;
            }
            if ((e = ensureTemp(sortBytes > scanBytes ? sortBytes : scanBytes)) != cudaSuccess)
                return e;
            return narrow
                ? buildPasses<uint32_t>(pr, g.width, g.height, grid, BS, myKeys, myKeysAlt, myVals,
                      myXY, myLine, myStart, myCounts, lc, myTemp, myTempBytes, stream)
                : buildPasses<unsigned long long>(pr, g.width, g.height, grid, BS, myKeys,
                      myKeysAlt, myVals, myXY, myLine, myStart, myCounts, lc, myTemp, myTempBytes,
                      stream);
        };

        if (myReference)
        {
            LAYOUT_TRY(reference());
            LAYOUT_TRY(cudaMemcpyAsync(host, myCounts, sizeof(host), cudaMemcpyDeviceToHost, stream));
            LAYOUT_TRY(cudaStreamSynchronize(stream));
        }
        else
        {
            const uint32_t raw = pr.maxLines;
            if ((int64_t)raw + 1 > myRawCap)
            {
                cudaFree(myHist);   myHist   = nullptr;
                cudaFree(myCursor); myCursor = nullptr;
                cudaFree(myScan);   myScan   = nullptr;
                myRawCap = 0;
                const size_t n = (size_t)raw + 1;
                LAYOUT_TRY(cudaMalloc(&myHist,   n * sizeof(uint32_t)));
                LAYOUT_TRY(cudaMalloc(&myCursor, n * sizeof(uint32_t)));
                LAYOUT_TRY(cudaMalloc(&myScan,   n * sizeof(unsigned long long)));
                myRawCap = (int64_t)n;
            }
            // A tier can't hold more lines than there are, nor more than its shortest line fits.
            TierLists tl{};
            uint32_t total = 0;
            for (int t = 0; t < kTiers; ++t)
            {
                tl.off[t] = total;
                total += (t == 0) ? raw
                       : (uint32_t)std::min<int64_t>(raw, (int64_t)N / (tierCap(t - 1) + 1));
            }
            tl.off[kTiers] = total;
            if ((int64_t)total > myTierCap)
            {
                cudaFree(myTierList); myTierList = nullptr; myTierCap = 0;
                LAYOUT_TRY(cudaMalloc(&myTierList, ((size_t)total + 1) * sizeof(uint32_t)));
                myTierCap = total;
            }
            tl.list = myTierList;
            size_t scanBytes = 0;
            LAYOUT_TRY(cub::DeviceScan::ExclusiveSum(nullptr, scanBytes, scanIn(nullptr),
                                                     (unsigned long long*)nullptr, (int)raw + 1));
            LAYOUT_TRY(ensureTemp(scanBytes));
            if (narrow)
                LAYOUT_TRY((countLines<uint32_t>(pr, g.width, g.height, grid, BS, myKeys, myStart,
                    myCounts, myHist, myCursor, myScan, lc, tl, myTemp, myTempBytes, stream)));
            else
                LAYOUT_TRY((countLines<unsigned long long>(pr, g.width, g.height, grid, BS, myKeys,
                    myStart, myCounts, myHist, myCursor, myScan, lc, tl, myTemp, myTempBytes,
                    stream)));
            // The one wait: the host needs the counts, for its launches and its users'.
            LAYOUT_TRY(cudaMemcpyAsync(host, myCounts, sizeof(host), cudaMemcpyDeviceToHost, stream));
            LAYOUT_TRY(cudaStreamSynchronize(stream));
            if (host[0] != 0)
            {
                if (host[2] > (uint32_t)tierCap(tiersAvailable() - 1))
                    LAYOUT_TRY(reference());   // same table, same counts: nothing more to read
                else if (narrow)
                    LAYOUT_TRY((sortLines<uint32_t>(pr, g.width, g.height, grid, BS, myKeys,
                        myKeysAlt, myXY, myLine, myHist, myCursor, myScan, tl, host + kCountTier,
                        stream)));
                else
                    LAYOUT_TRY((sortLines<unsigned long long>(pr, g.width, g.height, grid, BS,
                        myKeys, myKeysAlt, myXY, myLine, myHist, myCursor, myScan, tl,
                        host + kCountTier, stream)));
            }
        }
    }

    if (host[0] == 0)
    {
        if (err) *err = "No pixels fall inside the dome circle.";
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
