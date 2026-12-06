#ifndef PIXELSTRETCH_CUDA_H
#define PIXELSTRETCH_CUDA_H

#include "cuda_runtime.h"
#include "AuxInput.h"
#include "PixelIO.h"
#include "Composite.h"
#include "DepthMap.h"
#include "Layout.h"
#include <cstdint>

namespace pixelstretch {

static constexpr int64_t kMaxPixels = 2147483391ll;

bool supportedResolution(int width, int height, const char** why);

enum class Order : int32_t
{
    Ascending  = 0,
    Descending = 1,
};

enum class Channel : int32_t
{
    Luminance = 0, Hue = 1, Saturation = 2, Value = 3,
    Red = 4, Green = 5, Blue = 6, Alpha = 7,
};

enum class DepthCompare : int32_t
{
    Off      = 0,
    Less     = 1,
    Greater  = 2,
    Equal    = 3,
    Range    = 4,
};

// The Effect page. Applied to the stretched pixel before the Composite page.
enum class Effect : int32_t
{
    Off         = 0,
    StreaksOnly = 1,   // only smeared pixels show, the rest turn transparent
    StreakGlow  = 2,   // smears brighten toward the pixel they come from
    StreakTint  = 3,   // smears shift toward the tint along their length
    StreakMap   = 4,   // greyscale matte: 1 at a smear's source, falling to 0 at its end
};
inline constexpr int kNumEffects = 5;
inline const char* kEffectNames[kNumEffects]  = { "Off", "Streaksonly", "Streakglow", "Streaktint", "Streakmap" };
inline const char* kEffectLabels[kNumEffects] = { "Off", "Streaks Only", "Streak Glow", "Streak Tint", "Streak Map" };

struct Params
{
    int32_t  width     = 0;
    int32_t  height    = 0;
    layout::Geometry geom;   // direction and the line shape; width/height filled in by process()
    Order    order     = Order::Ascending;

    Channel  criterion = Channel::Luminance;
    float    threshold = 1.0f;

    float    stretchLength = 1.0f;

    bool     fade       = false;
    float    fadeAmount = 1.0f;

    DepthCompare depthCompare = DepthCompare::Off;
    Channel      depthChannel = Channel::Red;
    float        depthValue   = 0.5f;
    float        depthTol     = 0.05f;
    float        depthMin     = 0.25f;
    float        depthMax     = 0.75f;
    depthmap::DepthMap depthMap;
    float        maskThreshold = 0.5f;

    bool         confine      = true;

    auxtex::AuxTex depthTex;
    auxtex::AuxTex maskTex;
    auxtex::AuxTex driverTex;
    float          driverMix = 1.0f;

    pixio::Format fmt;

    bool     bypass    = false;

    comp::Op compositeOp  = comp::Op::Off;
    float    compositeMix = 1.0f;

    Effect   effect       = Effect::Off;
    float    effectAmount = 1.0f;
    float    tint[3]      = { 1.0f, 1.0f, 1.0f };
};

class PixelStretcher
{
public:
    PixelStretcher() = default;
    ~PixelStretcher();

    PixelStretcher(const PixelStretcher&) = delete;
    PixelStretcher& operator=(const PixelStretcher&) = delete;

    cudaError_t process(cudaSurfaceObject_t inSurf,
                        cudaSurfaceObject_t outSurf,
                        const Params& p,
                        cudaStream_t stream,
                        const char** outError);

private:
    cudaError_t ensureCapacity(int64_t N, int maxLen, const char** outError);
    void        freeAll();

    int64_t              myCapacity     = 0;

    void*                myScan         = nullptr;

    void*                myScanBack     = nullptr;

    void*                mySpan         = nullptr;

    uint8_t*             myRegion       = nullptr;
    int                  myElemBytes    = 0;
    void*                myCubTemp      = nullptr;
    size_t               myCubTempBytes = 0;

    layout::Table        myLayout;
};

}

#endif
