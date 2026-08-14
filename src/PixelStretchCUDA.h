/* Pixel Stretch — CUDA algorithm interface.
 * plain C++17 (no kernel syntax) so it builds under MSVC and nvcc.
 * effect: per-line, surviving pixels render as-is; others smear the last survivor's color.
 * segmented inclusive scan, no sort. pipeline: ingest -> scan -> write.
 */
#ifndef PIXELSTRETCH_CUDA_H
#define PIXELSTRETCH_CUDA_H

#include "cuda_runtime.h"
#include "AuxInput.h"
#include <cstdint>

namespace pixelstretch {

// max image dimension
static constexpr int kMaxDim = 16384;

enum class Axis : int32_t
{
    Horizontal = 0,   // along rows; line length = width
    Vertical   = 1,   // along columns; line length = height
};

// fill direction: Ascending = survivor before (forward), Descending = survivor after (backward)
enum class Order : int32_t
{
    Ascending  = 0,
    Descending = 1,
};

// thresholding scalar. values MUST match the Threshold Criterion menu order in setupParameters()
enum class Channel : int32_t
{
    Luminance = 0, Hue = 1, Saturation = 2, Value = 3,
    Red = 4, Green = 5, Blue = 6, Alpha = 7,
};

// how the depth input (input 2) gates the effect; values MUST match the menu order
enum class DepthCompare : int32_t
{
    Off      = 0,
    Less     = 1,   // depth <  value
    Greater  = 2,   // depth >  value
    Equal    = 3,   // |depth - value| <= tolerance
    Range    = 4,   // rangeMin <= depth <= rangeMax
};

struct Params
{
    int32_t  width     = 0;
    int32_t  height    = 0;
    Axis     axis      = Axis::Horizontal;
    Order    order     = Order::Ascending;

    // 1 => identity, 0 => blank
    Channel  criterion = Channel::Luminance;
    float    threshold = 1.0f;   // host-clamped [0,1]

    // smear length as fraction of section; beyond it = transparent
    float    stretchLength = 1.0f;  // host-clamped [0,1]

    // 0 = flat hold, 1 = black at section end
    bool     fade       = false;
    float    fadeAmount = 1.0f;  // host-clamped [0,1]

    // --- region gating: depth (input 2) AND mask (input 3) ---
    // Only pixels inside the region can be survivors. Both inputs are optional and an
    // unconnected one passes everything, so the node matches v1 when nothing is wired in.
    DepthCompare depthCompare = DepthCompare::Off;
    Channel      depthChannel = Channel::Red;   // depth maps usually carry depth in R
    float        depthValue   = 0.5f;           // Less / Greater / Equal
    float        depthTol     = 0.05f;          // Equal
    float        depthMin     = 0.4f;           // Range
    float        depthMax     = 0.6f;           // Range
    float        maskThreshold = 0.5f;

    // false (default): the smear escapes the region and keeps filling to the end of the
    //   line, so region colour bleeds across the rest of the image.
    // true: the effect is clipped to the region — fills stop at its edges and every pixel
    //   outside passes through untouched.
    bool         confine      = false;

    auxtex::AuxTex depthTex;   // surf == 0 => not connected
    auxtex::AuxTex maskTex;

    // BGRA8 (TD default) vs RGBA8; only affects R/G/B mapping for criterion
    bool     bgra      = true;

    // pass-through; API doesn't expose native Bypass to plugin
    bool     bypass    = false;
};

// owns device scan buffers + CUB temp; one per node. lazy realloc only when N grows
class PixelStretcher
{
public:
    PixelStretcher() = default;
    ~PixelStretcher();

    PixelStretcher(const PixelStretcher&) = delete;
    PixelStretcher& operator=(const PixelStretcher&) = delete;

    // inSurf 0 => output cleared. call between begin/endCUDAOperations(). does NOT sync stream
    cudaError_t process(cudaSurfaceObject_t inSurf,
                        cudaSurfaceObject_t outSurf,
                        const Params& p,
                        cudaStream_t stream,
                        const char** outError);

private:
    cudaError_t ensureCapacity(int width, int height, const char** outError);
    void        freeAll();

    int64_t              myCapacity     = 0;
    // forward: position of the last survivor at/before each pixel (see PixelStretchCUDA.cu
    // for why the colour is not carried through the scan)
    uint16_t*            myScan         = nullptr;   // [N]
    // backward: position of the next survivor at/after each pixel
    uint16_t*            myScanBack     = nullptr;   // [N]
    // [N] 1 where the pixel passes depth + mask; nullptr-equivalent when neither is wired
    uint8_t*             myRegion       = nullptr;
    void*                myCubTemp      = nullptr;
    size_t               myCubTempBytes = 0;
};

} // namespace pixelstretch

#endif // PIXELSTRETCH_CUDA_H
