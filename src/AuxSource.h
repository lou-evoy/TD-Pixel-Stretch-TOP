/* Host-side acquisition of the optional aux inputs (depth map / mask).
 *
 * GPU ONLY, and deliberately minimal: ask TD for the input's cudaArray, wrap it in a
 * texture object, sample it. No host memory, no copies, no allocations, no extra passes.
 * Connecting a mask or a depth map costs exactly one texture read per pixel inside the
 * kernel that was already running.
 *
 * What must never come back here:
 *   - downloadTexture()/getData(). That is a GPU->CPU readback: it blocks the cook until
 *     the GPU has finished producing that texture, which turned steady 60 fps cooks into
 *     an alternation between a few milliseconds and tens of milliseconds.
 *   - A device-to-device "mirror" of the aux texture. It hid the above at the cost of an
 *     extra full-frame copy and an extra allocation on every cook.
 * If TD does not hand over the array, the node says so rather than quietly paying for a
 * workaround.
 */
#ifndef AUX_SOURCE_H
#define AUX_SOURCE_H

#include "CPlusPlus_Common.h"
#include "AuxInput.h"
#include "cuda_runtime.h"

#include <cstring>
#include <utility>

namespace auxsrc {

enum class AuxStatus { NotConnected, Ok, BadFormat, NotMapped };

// Reported on the node's Info CHOP so the acquisition route is visible without a debugger.
enum class AuxPath : int32_t { None = 0, ZeroCopy = 1, NotMapped = 2 };

// Channel count / normalization / meaning for a TD pixel format.
inline bool
describeFormat(TD::OP_PixelFormat pf, int& nch, bool& fixedPoint,
               auxtex::AuxSemantic& sem, int32_t& bgra)
{
    using PF = TD::OP_PixelFormat;
    using AS = auxtex::AuxSemantic;
    nch = 0; fixedPoint = true; sem = AS::Mono; bgra = 0;
    switch (pf)
    {
        case PF::BGRA8Fixed:   nch = 4; bgra = 1;                                break;
        case PF::RGBA8Fixed:   nch = 4;                                          break;
        case PF::RGBA16Fixed:  nch = 4;                                          break;
        case PF::RGBA16Float:  nch = 4; fixedPoint = false;                      break;
        case PF::RGBA32Float:  nch = 4; fixedPoint = false;                      break;
        case PF::Mono8Fixed:   nch = 1;                                          break;
        case PF::Mono16Fixed:  nch = 1;                                          break;
        case PF::Mono16Float:  nch = 1; fixedPoint = false;                      break;
        case PF::Mono32Float:  nch = 1; fixedPoint = false;                      break;
        case PF::A8Fixed:      nch = 1; sem = AS::Alpha;                         break;
        case PF::A16Fixed:     nch = 1; sem = AS::Alpha;                         break;
        case PF::A16Float:     nch = 1; sem = AS::Alpha; fixedPoint = false;     break;
        case PF::A32Float:     nch = 1; sem = AS::Alpha; fixedPoint = false;     break;
        case PF::MonoA8Fixed:  nch = 2; sem = AS::MonoAlpha;                     break;
        case PF::MonoA16Fixed: nch = 2; sem = AS::MonoAlpha;                     break;
        case PF::MonoA16Float: nch = 2; sem = AS::MonoAlpha; fixedPoint = false; break;
        case PF::MonoA32Float: nch = 2; sem = AS::MonoAlpha; fixedPoint = false; break;
        case PF::RG8Fixed:     nch = 2; sem = AS::RedGreen;                      break;
        case PF::RG16Fixed:    nch = 2; sem = AS::RedGreen;                      break;
        case PF::RG16Float:    nch = 2; sem = AS::RedGreen; fixedPoint = false;  break;
        case PF::RG32Float:    nch = 2; sem = AS::RedGreen; fixedPoint = false;  break;
        default: return false;   // RGB10A2Fixed / RGB11Float / Invalid
    }
    return true;
}



class AuxSource
{
public:
    AuxSource() = default;
    ~AuxSource() { release(); }

    AuxSource(const AuxSource&) = delete;
    AuxSource& operator=(const AuxSource&) = delete;

    AuxPath path() const { return myPath; }

    // DO NOT USE on TouchDesigner 2025.33070. Kept only so the connector route can be
    // restored in one line if Derivative fixes the underlying bug.
    //
    // Asking TouchDesigner for a SECOND input in a cook -- even just getInputTOP(), without
    // any CUDA acquisition -- makes its own beginCUDAOperations() never return. Established by
    // step-tracing the live node: the trace reaches "before beginCUDAOperations" and stops,
    // both with the aux acquired zero-copy AND with a variant that only called getInputTOP()
    // and read the texture back through downloadTexture(). See forum topic 966070, which
    // Derivative acknowledged and said was fixed in 2025.32401. It is not fixed here.
    //
    // Use requestPar() instead: a TOP-reference parameter is not one of the node's inputs, so
    // TouchDesigner never builds the second-input state it then hangs on.
    //
    // Call BEFORE beginCUDAOperations(). Pure bookkeeping: no copies, no synchronization.
    void request(const TD::OP_Inputs* inputs, int slot, cudaStream_t stream)
    {
        myArrayInfo = nullptr;
        myInput = inputs->getInputTOP(slot);   // null when the slot is unconnected
        if (myInput && myInput->textureDesc.texDim != TD::OP_TexDim::e2D)
            myInput = nullptr;                 // 3D / cube / array textures are ignored
        if (!myInput)
            return;

        TD::OP_CUDAAcquireInfo acquire;
        acquire.stream = stream;
        myArrayInfo = myInput->getCUDAArray(acquire, nullptr);
    }

    // Acquire from a TOP-REFERENCE PARAMETER instead of a wired connector.
    //
    // getParTOP() is a different entry point in TouchDesigner from getInputTOP(), and the
    // wired-input route is what hangs inside beginCUDAOperations() once a second input is
    // acquired. A referenced TOP is not one of the node's inputs at all, so TD has no second
    // input acquisition to mismanage. That makes this worth having even though it is a less
    // tidy way to wire a patch.
    //
    // Returns true when a TOP was actually referenced, so the caller can fall back to the
    // connector when the parameter is empty.
    bool requestPar(const TD::OP_Inputs* inputs, const char* parName, cudaStream_t stream)
    {
        myArrayInfo = nullptr;
        myViaPar = false;
        myInput = inputs->getParTOP(parName);
        if (myInput && myInput->textureDesc.texDim != TD::OP_TexDim::e2D)
            myInput = nullptr;
        if (!myInput)
            return false;

        TD::OP_CUDAAcquireInfo acquire;
        acquire.stream = stream;
        myArrayInfo = myInput->getCUDAArray(acquire, nullptr);
        myViaPar = true;
        return true;
    }

    // True when this cook acquired through the parameter rather than the connector.
    bool viaPar() const { return myViaPar; }

    // Stand in for request() on a cook that will not sample this input at all. Leaves the
    // input untouched -- notably it does NOT call getInputTOP() -- and makes the following
    // resolve() report NotConnected, so the kernels see a null texture and skip it.
    void forget()
    {
        myInput = nullptr;
        myArrayInfo = nullptr;
        myViaPar = false;   // or viaPar() would still describe the source we just dropped
    }


    // Call AFTER beginCUDAOperations(), when the cudaArray pointer has been filled in.
    AuxStatus resolve(auxtex::AuxTex& t)
    {
        t = auxtex::AuxTex();

        // TD pools its textures, so a texture object is never cached across cooks: a
        // recycled array address can otherwise refer to a resource that is already gone.
        release();

        if (!myInput)
        {
            myPath = AuxPath::None;
            return AuxStatus::NotConnected;
        }
        if (!myArrayInfo || !myArrayInfo->cudaArray)
        {
            myPath = AuxPath::NotMapped;
            return AuxStatus::NotMapped;
        }

        int nch; bool fixedPoint; auxtex::AuxSemantic sem; int32_t bgra;
        if (!describeFormat(myArrayInfo->textureDesc.pixelFormat, nch, fixedPoint, sem, bgra))
        {
            myPath = AuxPath::NotMapped;
            return AuxStatus::BadFormat;
        }

        cudaResourceDesc rd;
        memset(&rd, 0, sizeof(rd));
        rd.resType = cudaResourceTypeArray;
        rd.res.array.array = myArrayInfo->cudaArray;

        cudaTextureDesc td;
        memset(&td, 0, sizeof(td));
        td.addressMode[0] = cudaAddressModeClamp;
        td.addressMode[1] = cudaAddressModeClamp;
        td.filterMode = cudaFilterModePoint;
        // fixed-point formats are normalized to [0,1] by the texture unit; floats pass through
        td.readMode = fixedPoint ? cudaReadModeNormalizedFloat : cudaReadModeElementType;
        td.normalizedCoords = 0;

        if (cudaCreateTextureObject(&myTex, &rd, &td, nullptr) != cudaSuccess || myTex == 0)
        {
            cudaGetLastError();   // never leave a sticky error behind
            myTex = 0;
            myPath = AuxPath::NotMapped;
            return AuxStatus::NotMapped;
        }

        t.tex    = myTex;
        t.width  = (int)myArrayInfo->textureDesc.width;
        t.height = (int)myArrayInfo->textureDesc.height;
        t.nch    = nch;
        t.sem    = sem;
        t.bgra   = bgra;
        myPath = AuxPath::ZeroCopy;
        return AuxStatus::Ok;
    }

private:
    void release()
    {
        if (myTex) { cudaDestroyTextureObject(myTex); myTex = 0; }
    }


    const TD::OP_TOPInput*      myInput     = nullptr;   // valid within one cook
    const TD::OP_CUDAArrayInfo* myArrayInfo = nullptr;   // valid within one cook
    cudaTextureObject_t         myTex       = 0;
    AuxPath                     myPath      = AuxPath::None;
    bool                        myViaPar    = false;

};

} // namespace auxsrc

#endif // AUX_SOURCE_H
