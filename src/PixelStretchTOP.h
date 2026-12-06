#ifndef PIXELSTRETCH_TOP_H
#define PIXELSTRETCH_TOP_H

#include "TOP_CPlusPlusBase.h"
#include "cuda_runtime.h"
#include <string>
#include "AuxSource.h"
#include "PixelStretchCUDA.h"

using namespace TD;

class PixelStretchTOP : public TOP_CPlusPlusBase
{
public:
    PixelStretchTOP(const OP_NodeInfo* info, TOP_Context* context);
    virtual ~PixelStretchTOP();

    virtual void    getGeneralInfo(TOP_GeneralInfo*, const OP_Inputs*, void* reserved1) override;
    virtual void    execute(TOP_Output*, const OP_Inputs*, void* reserved1) override;

    virtual void    getErrorString(OP_String* error, void* reserved1) override;
    virtual int32_t getNumInfoCHOPChans(void* reserved1) override;
    virtual void    getInfoCHOPChan(int32_t index, OP_InfoCHOPChan* chan,
                                    void* reserved1) override;
    virtual void    getInfoPopupString(OP_String* info, void* reserved1) override;
    virtual void    inputConnectorLabel(int index, OP_InputLabel* inputLabel,
                                       void* reserved1) override;

    virtual void    setupParameters(OP_ParameterManager* manager, void* reserved1) override;

private:
    void                    applyEnables(const OP_Inputs* inputs, bool haveMask);
    uint64_t                myEnableMask    = 0;
    bool                    myEnableApplied = false;
    const OP_NodeInfo*  myNodeInfo;
    TOP_Context*        myContext;
    cudaStream_t        myStream;

    cudaSurfaceObject_t myInputSurface;
    cudaSurfaceObject_t myOutputSurface;
    auxsrc::AuxSource   myDepthSrc;
    auxsrc::AuxSource   myMaskSrc;
    auxsrc::AuxSource   myDriverSrc;

    pixelstretch::PixelStretcher  myStretcher;

    depthmap::RangeProbe    myDepthProbe;
    depthmap::Mapper        myDepthMapper;
    int64_t                 myDepthSig = -1;
    int32_t                 myDepthUnits = -1;
    float                   myDepthNear  = 0.0f;
    float                   myDepthFar   = 1.0f;

    const char*         myError;
};

#endif
