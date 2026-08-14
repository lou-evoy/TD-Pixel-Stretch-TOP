/* Host-side acquisition of the optional aux inputs (depth map / mask).
 *
 * Two paths, tried in order every cook:
 *
 *  1. Zero-copy: OP_TOPInput::getCUDAArray(). TouchDesigner 2025.32050 only fills the
 *     cudaArray for the FIRST input — aux inputs come back unmapped — but the request
 *     costs nothing and newer builds may fix it, in which case this path re-engages
 *     automatically and the fallback shuts off.
 *
 *  2. Download fallback: OP_TOPInput::downloadTexture(), TD's documented input-pixel
 *     path, with TD converting to a fixed format (depth -> RGBA32Float so the Depth
 *     Channel parameter keeps meaning at full precision, mask -> BGRA8). The CPU pixels
 *     are uploaded into an owned cudaArray and sampled from there. Downloads are
 *     double-buffered: each cook consumes the download started on the previous cook, so
 *     nothing stalls and the aux input lags exactly one frame.
 *
 * All of this is host-only glue; the kernels see the same auxtex::AuxTex either way.
 */
#ifndef AUX_SOURCE_H
#define AUX_SOURCE_H

#include "CPlusPlus_Common.h"
#include "AuxInput.h"
#include "cuda_runtime.h"

#include <cstring>

namespace auxsrc {

enum class AuxStatus { NotConnected, Ok, BadFormat, Failed };

// Which acquisition path produced the last frame's data. Surfaced on the node's Info CHOP
// so the route is visible without a debugger.
enum class AuxPath : int32_t { None = 0, ZeroCopy = 1, Download = 2, Failed = 3 };

// Channel count / normalization / meaning for a TD pixel format (zero-copy path only;
// the fallback downloads in a fixed format). The texture hardware normalizes fixed-point
// formats to [0,1] on read and passes float formats through.
inline bool
auxFormatFromTD(TD::OP_PixelFormat pf, int& nch, bool& fixedPoint,
                auxtex::AuxSemantic& sem, int32_t& bgra)
{
    using PF = TD::OP_PixelFormat;
    using AS = auxtex::AuxSemantic;
    nch = 0; fixedPoint = true; sem = AS::Mono; bgra = 0;
    switch (pf)
    {
        case PF::BGRA8Fixed:   nch = 4; bgra = 1;                            break;
        case PF::RGBA8Fixed:   nch = 4;                                      break;
        case PF::RGBA16Fixed:  nch = 4;                                      break;
        case PF::RGBA16Float:  nch = 4; fixedPoint = false;                  break;
        case PF::RGBA32Float:  nch = 4; fixedPoint = false;                  break;
        case PF::Mono8Fixed:   nch = 1;                                      break;
        case PF::Mono16Fixed:  nch = 1;                                      break;
        case PF::Mono16Float:  nch = 1; fixedPoint = false;                  break;
        case PF::Mono32Float:  nch = 1; fixedPoint = false;                  break;
        case PF::A8Fixed:      nch = 1; sem = AS::Alpha;                     break;
        case PF::A16Fixed:     nch = 1; sem = AS::Alpha;                     break;
        case PF::A16Float:     nch = 1; sem = AS::Alpha; fixedPoint = false; break;
        case PF::A32Float:     nch = 1; sem = AS::Alpha; fixedPoint = false; break;
        case PF::MonoA8Fixed:  nch = 2; sem = AS::MonoAlpha;                 break;
        case PF::MonoA16Fixed: nch = 2; sem = AS::MonoAlpha;                 break;
        case PF::MonoA16Float: nch = 2; sem = AS::MonoAlpha; fixedPoint = false; break;
        case PF::MonoA32Float: nch = 2; sem = AS::MonoAlpha; fixedPoint = false; break;
        case PF::RG8Fixed:     nch = 2; sem = AS::RedGreen;                  break;
        case PF::RG16Fixed:    nch = 2; sem = AS::RedGreen;                  break;
        case PF::RG16Float:    nch = 2; sem = AS::RedGreen; fixedPoint = false; break;
        case PF::RG32Float:    nch = 2; sem = AS::RedGreen; fixedPoint = false; break;
        default: return false;   // RGB10A2Fixed / RGB11Float / Invalid
    }
    return true;
}

// Texture view of an arbitrary cudaArray: point filtering, clamped, unnormalized
// coordinates, fixed-point formats normalized to [0,1] by the hardware.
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
        cudaGetLastError();   // do not leave a sticky error behind
        return 0;
    }
    return tex;
}

class AuxSource
{
public:
    AuxSource() = default;
    ~AuxSource()
    {
        if (myTex)   cudaDestroyTextureObject(myTex);
        if (myStage) cudaFreeArray(myStage);
    }

    AuxSource(const AuxSource&) = delete;
    AuxSource& operator=(const AuxSource&) = delete;

    // Call BEFORE beginCUDAOperations(). Probes the input, requests the zero-copy CUDA
    // array, and (until zero-copy has ever worked) starts the fallback download.
    // floatData: true = download as RGBA32Float (depth), false = BGRA8 (mask).
    void request(const TD::OP_Inputs* inputs, int slot, bool floatData, cudaStream_t stream)
    {
        myFloatData = floatData;
        myArrayInfo = nullptr;
        myInput = inputs->getInputTOP(slot);   // null when the slot is unconnected
        if (myInput && myInput->textureDesc.texDim != TD::OP_TexDim::e2D)
            myInput = nullptr;                 // 3D / cube / array textures are ignored

        if (!myInput)
        {
            // free the CPU-side download buffers as soon as the input goes away
            myNewDL.release();
            myPrevDL.release();
            myUsedDL.release();
            return;
        }

        TD::OP_CUDAAcquireInfo acquire;
        acquire.stream = stream;
        myArrayInfo = myInput->getCUDAArray(acquire, nullptr);

        if (!myDirectOk)
        {
            TD::OP_TOPInputDownloadOptions opts;
            opts.pixelFormat = floatData ? TD::OP_PixelFormat::RGBA32Float
                                         : TD::OP_PixelFormat::BGRA8Fixed;
            myNewDL = myInput->downloadTexture(opts, nullptr);
        }
    }

    // Which path the last resolve() used.
    AuxPath path() const { return myPath; }

    // Call AFTER beginCUDAOperations(). Produces the AuxTex the kernels sample.
    AuxStatus resolve(auxtex::AuxTex& t, cudaStream_t stream)
    {
        t = auxtex::AuxTex();
        myPath = AuxPath::Failed;   // set to the real path on each success below

        // per-cook rebuild, same policy as the main surfaces (pooled textures can go stale)
        if (myTex)
        {
            cudaDestroyTextureObject(myTex);
            myTex = 0;
        }

        if (!myInput)
        {
            myPath = AuxPath::None;
            return AuxStatus::NotConnected;
        }

        // ---- path 1: zero-copy (TD mapped the array) ----
        if (myArrayInfo && myArrayInfo->cudaArray)
        {
            myDirectOk = true;   // stop downloading from the next cook on
            myNewDL.release();
            myPrevDL.release();
            myUsedDL.release();

            int nch; bool fixedPoint; auxtex::AuxSemantic sem; int32_t bgra;
            if (!auxFormatFromTD(myArrayInfo->textureDesc.pixelFormat, nch, fixedPoint, sem, bgra))
                return AuxStatus::BadFormat;

            myTex = makeAuxTex(myArrayInfo->cudaArray, fixedPoint);
            if (!myTex)
                return AuxStatus::Failed;

            t.tex    = myTex;
            t.width  = (int)myArrayInfo->textureDesc.width;
            t.height = (int)myArrayInfo->textureDesc.height;
            t.nch    = nch;
            t.sem    = sem;
            t.bgra   = bgra;
            myPath   = AuxPath::ZeroCopy;
            return AuxStatus::Ok;
        }

        // ---- path 2: download fallback ----
        // Consume last cook's download when there is one (ready, no stall); only the very
        // first cook after connecting falls through to this cook's own request.
        // The consumed result must outlive this frame's async upload (myUsedDL), and the
        // fresh request becomes next cook's ready result.
        myUsedDL = myPrevDL ? myPrevDL : myNewDL;
        if (myNewDL)
            myPrevDL = myNewDL;
        myNewDL.release();

        if (!myUsedDL)
            return AuxStatus::Failed;

        void* data = myUsedDL->getData();
        const int w = (int)myUsedDL->textureDesc.width;
        const int h = (int)myUsedDL->textureDesc.height;
        if (!data || w <= 0 || h <= 0)
            return AuxStatus::Failed;

        if (!ensureStage(w, h))
            return AuxStatus::Failed;

        const size_t rowBytes = (size_t)w * (myFloatData ? 16u : 4u);
        const size_t pitch    = (size_t)(myUsedDL->size / (uint64_t)h);
        if (cudaMemcpy2DToArrayAsync(myStage, 0, 0, data, pitch, rowBytes, (size_t)h,
                                     cudaMemcpyHostToDevice, stream) != cudaSuccess)
        {
            cudaGetLastError();
            return AuxStatus::Failed;
        }

        myTex = makeAuxTex(myStage, !myFloatData);   // BGRA8 normalizes, float passes through
        if (!myTex)
            return AuxStatus::Failed;

        t.tex    = myTex;
        t.width  = w;
        t.height = h;
        t.nch    = 4;
        t.sem    = auxtex::AuxSemantic::Mono;   // unused for 4-channel data
        t.bgra   = myFloatData ? 0 : 1;         // RGBA32Float is RGBA-ordered, BGRA8 is not
        myPath   = AuxPath::Download;
        return AuxStatus::Ok;
    }

private:
    bool ensureStage(int w, int h)
    {
        if (myStage && myStageW == w && myStageH == h && myStageFloat == myFloatData)
            return true;

        if (myStage)
        {
            cudaFreeArray(myStage);
            myStage = nullptr;
        }

        cudaChannelFormatDesc cd = myFloatData
            ? cudaCreateChannelDesc(32, 32, 32, 32, cudaChannelFormatKindFloat)
            : cudaCreateChannelDesc(8, 8, 8, 8, cudaChannelFormatKindUnsigned);
        if (cudaMallocArray(&myStage, &cd, w, h, cudaArrayDefault) != cudaSuccess)
        {
            cudaGetLastError();
            myStage = nullptr;
            return false;
        }
        myStageW = w;
        myStageH = h;
        myStageFloat = myFloatData;
        return true;
    }

    const TD::OP_TOPInput*      myInput     = nullptr;   // valid within one cook
    const TD::OP_CUDAArrayInfo* myArrayInfo = nullptr;   // valid within one cook
    bool                        myFloatData = false;
    bool                        myDirectOk  = false;     // zero-copy has worked; skip downloads
    AuxPath                     myPath      = AuxPath::None;

    TD::OP_SmartRef<TD::OP_TOPDownloadResult> myNewDL;   // started this cook
    TD::OP_SmartRef<TD::OP_TOPDownloadResult> myPrevDL;  // ready for next cook
    TD::OP_SmartRef<TD::OP_TOPDownloadResult> myUsedDL;  // keeps upload source alive

    cudaArray_t         myStage      = nullptr;          // owned upload target
    int                 myStageW     = 0;
    int                 myStageH     = 0;
    bool                myStageFloat = false;
    cudaTextureObject_t myTex        = 0;
};

} // namespace auxsrc

#endif // AUX_SOURCE_H
