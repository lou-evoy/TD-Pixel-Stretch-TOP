/* Host-side acquisition of the optional aux inputs (depth map / mask).
 *
 * TouchDesigner 2025.32050 does not reliably map a custom TOP's second and third input
 * into CUDA: getCUDAArray() returns an unmapped array for those slots on most cooks, and
 * only intermittently a valid one. So two paths are kept live:
 *
 *  1. Zero-copy: OP_TOPInput::getCUDAArray(). Free when it works. Because it can fail on
 *     any individual cook, success is only trusted for the *next* cook — never latched
 *     permanently, which would leave nothing to fall back to the moment it flickers.
 *
 *  2. Download: OP_TOPInput::downloadTexture(), the documented way to reach an input's
 *     pixels, in the input's native GPU format (no conversion, least bandwidth), uploaded
 *     into an owned cudaArray. Requests are double-buffered — each cook consumes the one
 *     issued on the previous cook — so getData() never stalls and the aux input lags one
 *     frame.
 *
 * If both paths come up empty on a cook, the last successfully staged frame is reused
 * rather than raising an error: a stale mask beats a node that drops out. Only a slot that
 * has never produced a single frame reports failure.
 */
#ifndef AUX_SOURCE_H
#define AUX_SOURCE_H

#include "CPlusPlus_Common.h"
#include "AuxInput.h"
#include "cuda_runtime.h"

#include <cstring>

namespace auxsrc {

enum class AuxStatus { NotConnected, Ok, BadFormat, Failed };

// Which acquisition path produced the last frame. Surfaced on the node's Info CHOP so the
// route is visible without a debugger.
enum class AuxPath : int32_t
{
    None = 0, ZeroCopy = 1, Download = 2, Reused = 3, Failed = 4,
    Cached = 5,   // input has not recooked; the staged copy is still current
};

// Everything needed to allocate a matching cudaArray, upload into it, and sample it.
struct FormatInfo
{
    int                     nch        = 0;
    int                     bits       = 0;
    cudaChannelFormatKind   kind       = cudaChannelFormatKindUnsigned;
    bool                    fixedPoint = true;   // hardware normalizes to [0,1] on read
    auxtex::AuxSemantic     sem        = auxtex::AuxSemantic::Mono;
    int32_t                 bgra       = 0;
    int                     bytes      = 0;      // per pixel
};

inline bool
describeFormat(TD::OP_PixelFormat pf, FormatInfo& f)
{
    using PF = TD::OP_PixelFormat;
    using AS = auxtex::AuxSemantic;
    const auto U = cudaChannelFormatKindUnsigned;
    const auto F = cudaChannelFormatKindFloat;
    f = FormatInfo();
    switch (pf)
    {
        case PF::BGRA8Fixed:   f = {4,  8, U, true,  AS::Mono,      1,  4}; return true;
        case PF::RGBA8Fixed:   f = {4,  8, U, true,  AS::Mono,      0,  4}; return true;
        case PF::RGBA16Fixed:  f = {4, 16, U, true,  AS::Mono,      0,  8}; return true;
        case PF::RGBA16Float:  f = {4, 16, F, false, AS::Mono,      0,  8}; return true;
        case PF::RGBA32Float:  f = {4, 32, F, false, AS::Mono,      0, 16}; return true;

        case PF::Mono8Fixed:   f = {1,  8, U, true,  AS::Mono,      0,  1}; return true;
        case PF::Mono16Fixed:  f = {1, 16, U, true,  AS::Mono,      0,  2}; return true;
        case PF::Mono16Float:  f = {1, 16, F, false, AS::Mono,      0,  2}; return true;
        case PF::Mono32Float:  f = {1, 32, F, false, AS::Mono,      0,  4}; return true;

        case PF::A8Fixed:      f = {1,  8, U, true,  AS::Alpha,     0,  1}; return true;
        case PF::A16Fixed:     f = {1, 16, U, true,  AS::Alpha,     0,  2}; return true;
        case PF::A16Float:     f = {1, 16, F, false, AS::Alpha,     0,  2}; return true;
        case PF::A32Float:     f = {1, 32, F, false, AS::Alpha,     0,  4}; return true;

        case PF::MonoA8Fixed:  f = {2,  8, U, true,  AS::MonoAlpha, 0,  2}; return true;
        case PF::MonoA16Fixed: f = {2, 16, U, true,  AS::MonoAlpha, 0,  4}; return true;
        case PF::MonoA16Float: f = {2, 16, F, false, AS::MonoAlpha, 0,  4}; return true;
        case PF::MonoA32Float: f = {2, 32, F, false, AS::MonoAlpha, 0,  8}; return true;

        case PF::RG8Fixed:     f = {2,  8, U, true,  AS::RedGreen,  0,  2}; return true;
        case PF::RG16Fixed:    f = {2, 16, U, true,  AS::RedGreen,  0,  4}; return true;
        case PF::RG16Float:    f = {2, 16, F, false, AS::RedGreen,  0,  4}; return true;
        case PF::RG32Float:    f = {2, 32, F, false, AS::RedGreen,  0,  8}; return true;

        default: return false;   // RGB10A2Fixed / RGB11Float / Invalid
    }
}

// Point-sampled, clamped, unnormalized-coordinate texture view. Fixed-point formats are
// normalized to [0,1] by the texture hardware; float formats pass through.
inline cudaTextureObject_t
makeAuxTex(cudaArray_t arr, bool fixedPoint)
{
    cudaResourceDesc rd;
    memset(&rd, 0, sizeof(rd));
    rd.resType = cudaResourceTypeArray;
    rd.res.array.array = arr;

    cudaTextureDesc td;
    memset(&td, 0, sizeof(td));
    td.addressMode[0] = cudaAddressModeClamp;
    td.addressMode[1] = cudaAddressModeClamp;
    td.filterMode = cudaFilterModePoint;
    td.readMode = fixedPoint ? cudaReadModeNormalizedFloat : cudaReadModeElementType;
    td.normalizedCoords = 0;

    cudaTextureObject_t tex = 0;
    if (cudaCreateTextureObject(&tex, &rd, &td, nullptr) != cudaSuccess)
    {
        cudaGetLastError();   // never leave a sticky error behind
        return 0;
    }
    return tex;
}

class AuxSource
{
public:
    AuxSource() = default;
    ~AuxSource() { releaseStage(); releaseZero(); }

    AuxSource(const AuxSource&) = delete;
    AuxSource& operator=(const AuxSource&) = delete;

    AuxPath path() const { return myPath; }

    // Call BEFORE beginCUDAOperations(): probe the input, ask for the zero-copy array, and
    // start a download unless zero-copy delivered on the previous cook.
    void request(const TD::OP_Inputs* inputs, int slot, cudaStream_t stream)
    {
        myArrayInfo = nullptr;
        myInput = inputs->getInputTOP(slot);   // null when the slot is unconnected
        if (myInput && myInput->textureDesc.texDim != TD::OP_TexDim::e2D)
            myInput = nullptr;                 // 3D / cube / array textures are ignored

        if (!myInput)
        {
            myNewDL.release();
            myPrevDL.release();
            myUsedDL.release();
            releaseStage();                    // drop the stale frame with the input
            myZeroCopyLastCook = false;
            myLastCooks = -1;
            myUnchanged = false;
            return;
        }

        TD::OP_CUDAAcquireInfo acquire;
        acquire.stream = stream;
        myArrayInfo = myInput->getCUDAArray(acquire, nullptr);

        // A still mask or a frozen depth map does not recook, so its staged copy is still
        // current: skip both the download and the upload entirely. This is the difference
        // between paying the fallback's transfer every frame and paying it once.
        const int64_t cooks = myInput->totalCooks;
        myUnchanged = (cooks == myLastCooks) && myStageReady;
        myLastCooks = cooks;

        // Native format: no conversion, least bandwidth, full precision.
        if (!myZeroCopyLastCook && !myUnchanged)
        {
            TD::OP_TOPInputDownloadOptions opts;   // pixelFormat stays Invalid => native
            myNewDL = myInput->downloadTexture(opts, nullptr);
        }
    }

    // Call AFTER beginCUDAOperations(). Produces the AuxTex the kernels sample.
    AuxStatus resolve(auxtex::AuxTex& t, cudaStream_t stream)
    {
        t = auxtex::AuxTex();
        releaseZero();                 // TD's arrays are pooled; never cache a view of one

        if (!myInput)
        {
            myPath = AuxPath::None;
            return AuxStatus::NotConnected;
        }

        bool badFormat = false;

        // ---- path 1: zero-copy ----
        if (myArrayInfo && myArrayInfo->cudaArray)
        {
            FormatInfo f;
            if (describeFormat(myArrayInfo->textureDesc.pixelFormat, f))
            {
                myZeroTex = makeAuxTex(myArrayInfo->cudaArray, f.fixedPoint);
                if (myZeroTex)
                {
                    t.tex    = myZeroTex;
                    t.width  = (int)myArrayInfo->textureDesc.width;
                    t.height = (int)myArrayInfo->textureDesc.height;
                    t.nch    = f.nch;
                    t.sem    = f.sem;
                    t.bgra   = f.bgra;
                    myZeroCopyLastCook = true;   // trusted for the next cook only

                    // Mirror it into the staged array with a device-to-device copy: it
                    // never leaves the GPU, so it is nearly free, and it means a later
                    // zero-copy failure falls back to a one-frame-old frame instead of
                    // having to stall on a fresh readback.
                    const int w = (int)myArrayInfo->textureDesc.width;
                    const int h = (int)myArrayInfo->textureDesc.height;
                    if (ensureStage(w, h, f))
                    {
                        if (cudaMemcpy2DArrayToArray(
                                myStage, 0, 0, myArrayInfo->cudaArray, 0, 0,
                                (size_t)w * (size_t)f.bytes, (size_t)h,
                                cudaMemcpyDeviceToDevice) == cudaSuccess)
                            myStageReady = true;
                        else
                            cudaGetLastError();
                    }
                    // the staged copy now carries the pixels; nothing in flight is needed
                    myPrevDL.release();
                    myUsedDL.release();

                    myPath = AuxPath::ZeroCopy;
                    return AuxStatus::Ok;
                }
            }
            else
            {
                badFormat = true;
            }
        }
        myZeroCopyLastCook = false;   // re-enables the download on the next cook

        // ---- path 1b: input has not recooked, the staged copy is still valid ----
        if (myUnchanged && myStageReady && myStageTex)
        {
            // nothing in flight is needed any more; the staged array holds the pixels
            myPrevDL.release();
            myUsedDL.release();
            t = myStageTexDesc;
            myPath = AuxPath::Cached;
            return AuxStatus::Ok;
        }

        // ---- path 2: consume a download issued on an EARLIER cook ----
        // getData() blocks until the readback has landed. A download issued on THIS cook
        // has not landed yet, so consuming it stalls the cook for the full GPU->CPU
        // transfer — the thing that made depth/mask feel expensive. Only ever do that to
        // bootstrap the very first frame, when there is nothing staged to show instead.
        if (myPrevDL)
        {
            myUsedDL = myPrevDL;
            myPrevDL = myNewDL;          // this cook's request becomes next cook's ready one
        }
        else if (!myStageReady && myNewDL)
        {
            myUsedDL = myNewDL;          // one-time bootstrap; accepts a single stall
            myPrevDL.release();
        }
        else
        {
            myUsedDL.release();
            myPrevDL = myNewDL;          // prime the pipeline, show the staged frame below
        }
        myNewDL.release();

        if (myUsedDL)
        {
            FormatInfo f;
            if (!describeFormat(myUsedDL->textureDesc.pixelFormat, f))
            {
                badFormat = true;
            }
            else
            {
                const int w = (int)myUsedDL->textureDesc.width;
                const int h = (int)myUsedDL->textureDesc.height;
                void*     d = myUsedDL->getData();
                if (d && w > 0 && h > 0 && f.bytes > 0 && ensureStage(w, h, f))
                {
                    const size_t rowBytes = (size_t)w * (size_t)f.bytes;
                    size_t pitch = (h > 0) ? (size_t)(myUsedDL->size / (uint64_t)h) : 0;
                    if (pitch < rowBytes)
                        pitch = rowBytes;      // tightly packed
                    if (cudaMemcpy2DToArrayAsync(myStage, 0, 0, d, pitch, rowBytes,
                                                 (size_t)h, cudaMemcpyHostToDevice,
                                                 stream) == cudaSuccess)
                    {
                        myStageReady = true;
                        t = myStageTexDesc;
                        myPath = AuxPath::Download;
                        return AuxStatus::Ok;
                    }
                    cudaGetLastError();
                }
            }
        }

        // ---- path 3: reuse the last frame we did manage to stage ----
        if (myStageReady && myStageTex)
        {
            t = myStageTexDesc;
            myPath = AuxPath::Reused;
            return AuxStatus::Ok;
        }

        myPath = AuxPath::Failed;
        return badFormat ? AuxStatus::BadFormat : AuxStatus::Failed;
    }

private:
    void releaseZero()
    {
        if (myZeroTex)
        {
            cudaDestroyTextureObject(myZeroTex);
            myZeroTex = 0;
        }
    }

    void releaseStage()
    {
        if (myStageTex) { cudaDestroyTextureObject(myStageTex); myStageTex = 0; }
        if (myStage)    { cudaFreeArray(myStage);               myStage = nullptr; }
        myStageW = myStageH = 0;
        myStageReady = false;
        myStageTexDesc = auxtex::AuxTex();
    }

    // Owned upload target + its persistent texture view (safe to keep: the array is ours).
    bool ensureStage(int w, int h, const FormatInfo& f)
    {
        if (myStage && myStageW == w && myStageH == h &&
            myStageBits == f.bits && myStageNch == f.nch && myStageKind == f.kind)
            return true;

        releaseStage();

        const int b = f.bits;
        cudaChannelFormatDesc cd = cudaCreateChannelDesc(
            b,
            f.nch >= 2 ? b : 0,
            f.nch >= 3 ? b : 0,
            f.nch >= 4 ? b : 0,
            f.kind);

        if (cudaMallocArray(&myStage, &cd, w, h, cudaArrayDefault) != cudaSuccess)
        {
            cudaGetLastError();
            myStage = nullptr;
            return false;
        }
        myStageTex = makeAuxTex(myStage, f.fixedPoint);
        if (!myStageTex)
        {
            cudaFreeArray(myStage);
            myStage = nullptr;
            return false;
        }

        myStageW = w; myStageH = h;
        myStageBits = f.bits; myStageNch = f.nch; myStageKind = f.kind;

        myStageTexDesc.tex    = myStageTex;
        myStageTexDesc.width  = w;
        myStageTexDesc.height = h;
        myStageTexDesc.nch    = f.nch;
        myStageTexDesc.sem    = f.sem;
        myStageTexDesc.bgra   = f.bgra;
        return true;
    }

    const TD::OP_TOPInput*      myInput     = nullptr;   // valid within one cook
    const TD::OP_CUDAArrayInfo* myArrayInfo = nullptr;   // valid within one cook

    // Zero-copy success is trusted for exactly one cook, never latched permanently.
    bool                        myZeroCopyLastCook = false;
    int64_t                     myLastCooks = -1;      // input's totalCooks last frame
    bool                        myUnchanged = false;   // input did not recook this frame
    AuxPath                     myPath = AuxPath::None;

    TD::OP_SmartRef<TD::OP_TOPDownloadResult> myNewDL;   // issued this cook
    TD::OP_SmartRef<TD::OP_TOPDownloadResult> myPrevDL;  // ready for the next cook
    TD::OP_SmartRef<TD::OP_TOPDownloadResult> myUsedDL;  // keeps the upload source alive

    cudaTextureObject_t myZeroTex = 0;          // view of TD's array, per cook

    cudaArray_t         myStage   = nullptr;    // owned upload target
    cudaTextureObject_t myStageTex = 0;         // persistent view of myStage
    auxtex::AuxTex      myStageTexDesc;         // what the kernels get for the staged path
    bool                myStageReady = false;   // holds at least one uploaded frame
    int                 myStageW = 0, myStageH = 0;
    int                 myStageBits = 0, myStageNch = 0;
    cudaChannelFormatKind myStageKind = cudaChannelFormatKindUnsigned;
};

} // namespace auxsrc

#endif // AUX_SOURCE_H
