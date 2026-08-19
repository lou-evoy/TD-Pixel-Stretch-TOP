/* Pixel Stretch TOP — TD SDK glue.
 * Validated: TouchDesigner 2025.33070, TOP C++ API v12.
 */
#ifndef PIXELSTRETCH_TOP_H
#define PIXELSTRETCH_TOP_H

#include "TOP_CPlusPlusBase.h"
#include "cuda_runtime.h"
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
    virtual void    getWarningString(OP_String* warning, void* reserved1) override;
    virtual int32_t getNumInfoCHOPChans(void* reserved1) override;
    virtual void    getInfoCHOPChan(int32_t index, OP_InfoCHOPChan* chan,
                                    void* reserved1) override;
    virtual void    getInfoPopupString(OP_String* info, void* reserved1) override;
    virtual void    inputConnectorLabel(int index, OP_InputLabel* inputLabel,
                                       void* reserved1) override;

    virtual void    setupParameters(OP_ParameterManager* manager, void* reserved1) override;

private:
    const OP_NodeInfo*  myNodeInfo;
    TOP_Context*        myContext;
    cudaStream_t        myStream;


    cudaSurfaceObject_t myInputSurface;
    cudaSurfaceObject_t myOutputSurface;
    auxsrc::AuxSource   myDepthSrc;   // "Depth TOP" parameter, acquired zero-copy
    auxsrc::AuxSource   myMaskSrc;    // "Mask TOP" parameter, acquired zero-copy

    pixelstretch::PixelStretcher  myStretcher;


    const char*         myError;
    const char*         myWarning = nullptr;
};

#endif // PIXELSTRETCH_TOP_H
