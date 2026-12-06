#ifndef AUX_SOURCE_H
#define AUX_SOURCE_H

#include "CPlusPlus_Common.h"
#include "AuxInput.h"
#include "cuda_runtime.h"

#include <cstring>
#include <utility>

namespace auxsrc {

enum class AuxStatus { NotConnected, Ok, BadFormat, NotMapped };

enum class AuxPath : int32_t { None = 0, ZeroCopy = 1, NotMapped = 2 };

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
        default: return false;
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

    void request(const TD::OP_Inputs* inputs, int slot, cudaStream_t stream)
    {
        myArrayInfo = nullptr;
        myInput = inputs->getInputTOP(slot);
        if (myInput && myInput->textureDesc.texDim != TD::OP_TexDim::e2D)
            myInput = nullptr;
        if (!myInput)
            return;

        TD::OP_CUDAAcquireInfo acquire;
        acquire.stream = stream;
        myArrayInfo = myInput->getCUDAArray(acquire, nullptr);
    }

    // Aux textures come from TOP-reference parameters: no wiring, any source, any resolution.

    bool requestPar(const TD::OP_Inputs* inputs, const char* parName, cudaStream_t stream)
    {
        return requestTop(inputs->getParTOP(parName), stream);
    }

    // Same, for a TOP the caller already looked up (to read the parameter once per cook).
    bool requestTop(const TD::OP_TOPInput* top, cudaStream_t stream)
    {
        myArrayInfo = nullptr;
        myViaPar = false;
        myInput = top;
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

    bool viaPar() const { return myViaPar; }

    void forget()
    {
        myInput = nullptr;
        myArrayInfo = nullptr;
        myViaPar = false;
    }

    AuxStatus resolve(auxtex::AuxTex& t)
    {
        t = auxtex::AuxTex();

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

        td.readMode = fixedPoint ? cudaReadModeNormalizedFloat : cudaReadModeElementType;
        td.normalizedCoords = 0;

        if (cudaCreateTextureObject(&myTex, &rd, &td, nullptr) != cudaSuccess || myTex == 0)
        {
            cudaGetLastError();
            myTex = 0;
            myPath = AuxPath::NotMapped;
            return AuxStatus::NotMapped;
        }

        t.tex    = myTex;
        t.width  = (int)myArrayInfo->textureDesc.width;
        t.height = (int)myArrayInfo->textureDesc.height;
        t.nch    = nch;
        t.isFloat = fixedPoint ? 0 : 1;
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

    const TD::OP_TOPInput*      myInput     = nullptr;
    const TD::OP_CUDAArrayInfo* myArrayInfo = nullptr;
    cudaTextureObject_t         myTex       = 0;
    AuxPath                     myPath      = AuxPath::None;
    bool                        myViaPar    = false;

};

}

#endif
