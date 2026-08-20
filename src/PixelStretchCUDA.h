/* Pixel Stretch — CUDA algorithm interface.
 * plain C++17 (no kernel syntax) so it builds under MSVC and nvcc.
 * effect: per-line, surviving pixels render as-is; others smear the last survivor's color.
 * segmented inclusive scan, no sort. pipeline: ingest -> scan -> write.
 */
#ifndef PIXELSTRETCH_CUDA_H
#define PIXELSTRETCH_CUDA_H

#include "cuda_runtime.h"
#include "AuxInput.h"
#include "PixelIO.h"
#include <cstdint>

namespace pixelstretch {

// No dimension or aspect limit. The scan element carries a within-line position, and its
// width is chosen per frame from the line length: 2 bytes up to 16384, 4 bytes beyond, which
// reaches 2^30. So a short line never pays for a long one and a long one still works. The only
// bound is the total pixel count, because the scan takes an int item count. Memory is the real
// practical ceiling well before that.
static constexpr int64_t kMaxPixels = 2147483391ll;   // CUB's int item-count limit


enum class Axis : int32_t
{
    Horizontal = 0,   // along rows; line length = width
    Vertical   = 1,   // along columns; line length = height
};

// True when this resolution can be stretched along 'axis'. On false, *why gets a message.
bool supportedResolution(int width, int height, Axis axis, const char** why);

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
    float        depthMin     = 0.25f;          // Range
    float        depthMax     = 0.75f;          // Range
    float        maskThreshold = 0.5f;

    // Governs the MASK gate only; the depth gate always confines.
    // true (default): the effect is clipped to the mask — fills stop at its edges, the
    //   stretch and its fade are sized to the span, and every pixel outside passes through.
    // false: the smear escapes the mask and keeps filling across the image; wherever it
    //   does not reach, the original pixel stands.
    bool         confine      = true;

    auxtex::AuxTex depthTex;   // surf == 0 => not connected
    auxtex::AuxTex maskTex;

    // The input's pixel format. It decides how the criterion channel decodes, how many bytes
    // each pixel move costs, and how the fade scales colour -- fixed point scales the stored
    // integer, float scales the value. Set from OP_TextureDesc::pixelFormat by the caller; the
    // output uses the same format.
    pixio::Format fmt;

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
    cudaError_t ensureCapacity(int width, int height, Axis axis, const char** outError);
    void        freeAll();

    int64_t              myCapacity     = 0;
    // forward: position of the last survivor at/before each pixel (see PixelStretchCUDA.cu
    // for why the colour is not carried through the scan)
    // Untyped because the element is 2 or 4 bytes depending on the line length; see
    // myElemBytes and the Elem<> traits in PixelStretchCUDA.cu.
    void*                myScan         = nullptr;   // [N]
    // backward: position of the next survivor at/after each pixel
    void*                myScanBack     = nullptr;   // [N]
    // [N] confine only: carries each pixel the position of its region span's far edge, so
    // a stretch with no next survivor is sized to the region rather than to the image edge
    void*                mySpan         = nullptr;
    // [N] bit0 = passes depth, bit1 = passes mask; null when neither input is wired
    uint8_t*             myRegion       = nullptr;
    int                  myElemBytes    = 0;   // 2 => lines <= 16384, 4 => beyond
    void*                myCubTemp      = nullptr;
    size_t               myCubTempBytes = 0;
};

} // namespace pixelstretch

#endif // PIXELSTRETCH_CUDA_H
