#include "PixelStretchTOP.h"

#include <cassert>
#include <cstdio>
#include <algorithm>
#include <cmath>

static const char* kVersion = "2.1.0";

extern "C"
{

DLLEXPORT void
FillTOPPluginInfo(TOP_PluginInfo* info)
{
    if (!info->setAPIVersion(TOPCPlusPlusAPIVersion))
        return;

    info->executeMode = TOP_ExecuteMode::CUDA;
    info->customOPInfo.supportedOS = OP_OperatingSystemFlagBits::Windows;

    info->customOPInfo.opType->setString("Pixelstretch");
    info->customOPInfo.opLabel->setString("Pixel Stretch");
    info->customOPInfo.opIcon->setString("PXT");
    info->customOPInfo.authorName->setString("SAT");
    info->customOPInfo.authorEmail->setString("levoy@sat.qc.ca");

    // One wired input; the aux textures are TOP-reference parameters (see AuxSource.h).

    info->customOPInfo.minInputs = 1;
    info->customOPInfo.maxInputs = 1;

    info->customOPInfo.majorVersion = 2;
    info->customOPInfo.minorVersion = 1;
}

DLLEXPORT TOP_CPlusPlusBase*
CreateTOPInstance(const OP_NodeInfo* info, TOP_Context* context)
{
    return new PixelStretchTOP(info, context);
}

DLLEXPORT void
DestroyTOPInstance(TOP_CPlusPlusBase* instance, TOP_Context* context)
{
    delete (PixelStretchTOP*)instance;
}

}

static void
setupCudaSurface(cudaSurfaceObject_t* surface, cudaArray_t array)
{
    if (*surface)
    {
        cudaDestroySurfaceObject(*surface);
        *surface = 0;
    }
    cudaResourceDesc desc;
    memset(&desc, 0, sizeof(desc));
    desc.resType = cudaResourceTypeArray;
    desc.res.array.array = array;
    cudaCreateSurfaceObject(surface, &desc);
}

PixelStretchTOP::PixelStretchTOP(const OP_NodeInfo* info, TOP_Context* context) :
    myNodeInfo(info), myContext(context), myStream(0),
    myInputSurface(0), myOutputSurface(0), myError(nullptr)
{
    cudaStreamCreate(&myStream);
}

PixelStretchTOP::~PixelStretchTOP()
{
    if (myInputSurface)  cudaDestroySurfaceObject(myInputSurface);
    if (myOutputSurface) cudaDestroySurfaceObject(myOutputSurface);
    if (myStream)        cudaStreamDestroy(myStream);

}

void
PixelStretchTOP::getGeneralInfo(TOP_GeneralInfo* ginfo, const OP_Inputs*, void*)
{
    ginfo->cookEveryFrame = false;
    ginfo->cookEveryFrameIfAsked = false;
    // Never call enablePar(): it deadlocks TouchDesigner when a full parameter reset is undone.

}

void
PixelStretchTOP::getInfoPopupString(OP_String* info, void*)
{
    char buf[192];
    snprintf(buf, sizeof(buf),
             "Pixel Stretch v%s\n"
             "Input 1: image. Depth and mask are set by the Depth TOP / Mask TOP parameters.",
             kVersion);
    info->setString(buf);
}

void
PixelStretchTOP::execute(TOP_Output* output, const OP_Inputs* inputs, void*)
{
    myError = nullptr;

    if (inputs->getNumInputs() < 1)
    {
        myError = "Connect a TOP to the input.";
        return;
    }

    const OP_TOPInput* topInput = inputs->getInputTOP(0);
    if (!topInput)
    {
        myError = "Input TOP is invalid.";
        return;
    }

    const OP_TextureDesc& inDesc = topInput->textureDesc;

    if (inDesc.texDim != OP_TexDim::e2D)
    {
        myError = "Only 2D textures are supported (no 3D / cube / 2D-array).";
        return;
    }
    pixio::Format inFmt;
    if (!pixio::describe(inDesc.pixelFormat, inFmt))
    {
        myError = pixio::unsupportedReason(inDesc.pixelFormat);
        return;
    }

    const pixelstretch::Axis axisPar =
        (pixelstretch::Axis)std::clamp(inputs->getParInt("Axis"), 0, 1);
    {
        const char* why = nullptr;
        if (!pixelstretch::supportedResolution((int)inDesc.width, (int)inDesc.height,
                                               axisPar, &why))
        {
            myError = why;
            return;
        }
    }

    TOP_CUDAOutputInfo info;
    info.textureDesc = inDesc;
    info.stream      = myStream;

    OP_CUDAAcquireInfo acquireInfo;
    acquireInfo.stream = myStream;
    const OP_CUDAArrayInfo* inputArrayInfo = topInput->getCUDAArray(acquireInfo, nullptr);

    const pixelstretch::DepthCompare depthCmp =
        (pixelstretch::DepthCompare)std::clamp(inputs->getParInt("Depthcompare"), 0, 4);
    const bool depthWanted = (depthCmp != pixelstretch::DepthCompare::Off);

    if (depthWanted) myDepthSrc.requestPar(inputs, "Depthtop", myStream);
    else             myDepthSrc.forget();
    myMaskSrc.requestPar(inputs, "Masktop", myStream);
    myDriverSrc.requestPar(inputs, "Drivertop", myStream);

    const OP_CUDAArrayInfo* outputArrayInfo = output->createCUDAArray(info, nullptr);
    if (!outputArrayInfo)
    {
        myError = "Failed to create output CUDA array.";
        return;
    }

    pixelstretch::Params p;
    p.width     = (int)inDesc.width;
    p.height    = (int)inDesc.height;
    p.fmt       = inFmt;
    p.axis      = axisPar;
    p.order     = (pixelstretch::Order)  std::clamp(inputs->getParInt("Order"), 0, 1);
    p.criterion = (pixelstretch::Channel)std::clamp(inputs->getParInt("Threshcrit"), 0, 7);
    p.threshold = (float)std::clamp(inputs->getParDouble("Threshold"), 0.0, 1.0);
    p.stretchLength = (float)std::clamp(inputs->getParDouble("Stretchlength"), 0.0, 1.0);
    p.fade       = inputs->getParInt("Fade") != 0;
    p.fadeAmount = (float)std::clamp(inputs->getParDouble("Fadeamount"), 0.0, 1.0);
    p.bypass     = inputs->getParInt("Bypass") != 0;

    p.compositeOp  = (comp::Op)std::clamp(inputs->getParInt("Compop"), 0, (int)comp::Op::Checker);
    p.compositeMix = (float)std::clamp(inputs->getParDouble("Compmix"), 0.0, 1.0);

    p.depthCompare = depthCmp;
    p.depthChannel = (pixelstretch::Channel)     std::clamp(inputs->getParInt("Depthchannel"), 0, 7);
    // Not clamped to 0..1: a float depth map may carry metres or disparity.

    p.depthValue   = (float)inputs->getParDouble("Depthvalue");
    p.depthTol     = fabsf((float)inputs->getParDouble("Depthtolerance"));
    {
        const float lo = (float)inputs->getParDouble("Depthrange", 0);
        const float hi = (float)inputs->getParDouble("Depthrange", 1);
        p.depthMin = std::min(lo, hi);
        p.depthMax = std::max(lo, hi);
    }
    p.maskThreshold = (float)std::clamp(inputs->getParDouble("Maskthreshold"), 0.0, 1.0);
    p.driverMix     = (float)std::clamp(inputs->getParDouble("Drivermix"), 0.0, 1.0);
    p.confine       = inputs->getParInt("Confine") != 0;

    if (!myContext->beginCUDAOperations(nullptr))
    {
        myError = "beginCUDAOperations() failed.";
        return;
    }

    setupCudaSurface(&myOutputSurface, outputArrayInfo->cudaArray);
    if (inputArrayInfo && inputArrayInfo->cudaArray)
    {
        setupCudaSurface(&myInputSurface, inputArrayInfo->cudaArray);
    }
    else if (myInputSurface)
    {
        cudaDestroySurfaceObject(myInputSurface);
        myInputSurface = 0;
    }

    const auxsrc::AuxStatus depthSt = myDepthSrc.resolve(p.depthTex);
    const auxsrc::AuxStatus maskSt  = myMaskSrc.resolve(p.maskTex);
    const auxsrc::AuxStatus drvSt   = myDriverSrc.resolve(p.driverTex);
    if      (depthSt == auxsrc::AuxStatus::BadFormat)
        myError = "Depth TOP: unsupported pixel format (RGB10A2 / RGB11Float). "
                  "Any Mono/RG/RGBA TOP in 8-bit, 16-bit or float works.";
    else if (depthSt == auxsrc::AuxStatus::NotMapped)
        myError = "Depth TOP: TouchDesigner did not map this texture into CUDA. "
                  "Put a Null TOP between it and this node.";
    else if (maskSt == auxsrc::AuxStatus::BadFormat)
        myError = "Mask TOP: unsupported pixel format (RGB10A2 / RGB11Float). "
                  "Any Mono/RG/RGBA TOP in 8-bit, 16-bit or float works.";
    else if (maskSt == auxsrc::AuxStatus::NotMapped)
        myError = "Mask TOP: TouchDesigner did not map this texture into CUDA. "
                  "Put a Null TOP between it and this node.";
    else if (drvSt == auxsrc::AuxStatus::BadFormat)
        myError = "Driver TOP: unsupported pixel format (RGB10A2 / RGB11Float). "
                  "Any Mono/RG/RGBA TOP in 8-bit, 16-bit or float works.";
    else if (drvSt == auxsrc::AuxStatus::NotMapped)
        myError = "Driver TOP: TouchDesigner did not map this texture into CUDA. "
                  "Put a Null TOP between it and this node.";

    cudaGetLastError();

    const char* algoError = nullptr;
    myStretcher.process(myInputSurface, myOutputSurface, p, myStream, &algoError);

    if (algoError && !myError)
        myError = algoError;

    myContext->endCUDAOperations(nullptr);
}

void
PixelStretchTOP::getErrorString(OP_String* error, void*)
{
    error->setString(myError);
}

void
PixelStretchTOP::inputConnectorLabel(int index, OP_InputLabel* inputLabel, void*)
{

    if (!inputLabel || !inputLabel->label)
        return;

    if (index == 0)
        inputLabel->label->setString("Image");
}

int32_t
PixelStretchTOP::getNumInfoCHOPChans(void*)
{
    return 3;
}

void
PixelStretchTOP::getInfoCHOPChan(int32_t index, OP_InfoCHOPChan* chan, void*)
{
    if (index == 0)
    {
        chan->name->setString("depth_top_path");
        chan->value = (float)(int32_t)myDepthSrc.path();
    }
    else if (index == 1)
    {
        chan->name->setString("mask_top_path");
        chan->value = (float)(int32_t)myMaskSrc.path();
    }
    else
    {
        chan->name->setString("driver_top_path");
        chan->value = (float)(int32_t)myDriverSrc.path();
    }
}

void
PixelStretchTOP::setupParameters(OP_ParameterManager* manager, void*)
{
    const char* page = "Stretch";

    {
        OP_NumericParameter np("Bypass");
        np.label = "Bypass";
        np.page  = page;
        np.defaultValues[0] = 0.0;
        OP_ParAppendResult res = manager->appendToggle(np);
        assert(res == OP_ParAppendResult::Success);
    }
    {
        OP_StringParameter sp("Axis");
        sp.label = "Stretch Axis";
        sp.page  = page;
        sp.defaultValue = "Horizontal";
        const char* names[]  = { "Horizontal", "Vertical" };
        const char* labels[] = { "Horizontal", "Vertical" };
        OP_ParAppendResult res = manager->appendMenu(sp, 2, names, labels);
        assert(res == OP_ParAppendResult::Success);
    }

    {
        OP_StringParameter sp("Order");
        sp.label = "Stretch Order";
        sp.page  = page;
        sp.defaultValue = "Ascending";
        const char* names[]  = { "Ascending", "Descending" };
        const char* labels[] = { "Ascending", "Descending" };
        OP_ParAppendResult res = manager->appendMenu(sp, 2, names, labels);
        assert(res == OP_ParAppendResult::Success);
    }

    {
        OP_StringParameter sp("Threshcrit");
        sp.label = "Threshold Criterion";
        sp.page  = page;
        sp.defaultValue = "Luminance";
        const char* names[]  = { "Luminance", "Hue", "Saturation", "Value",
                                 "Red", "Green", "Blue", "Alpha" };
        OP_ParAppendResult res = manager->appendMenu(sp, 8, names, names);
        assert(res == OP_ParAppendResult::Success);
    }

    {
        OP_NumericParameter np("Threshold");
        np.label = "Threshold";
        np.page  = page;
        np.defaultValues[0] = 0.5;
        np.minValues[0] = 0.0;  np.maxValues[0] = 1.0;
        np.minSliders[0] = 0.0; np.maxSliders[0] = 1.0;
        np.clampMins[0] = true; np.clampMaxes[0] = true;
        OP_ParAppendResult res = manager->appendFloat(np);
        assert(res == OP_ParAppendResult::Success);
    }

    {
        OP_NumericParameter np("Stretchlength");
        np.label = "Stretch Length";
        np.page  = page;
        np.defaultValues[0] = 1.0;
        np.minValues[0] = 0.0;  np.maxValues[0] = 1.0;
        np.minSliders[0] = 0.0; np.maxSliders[0] = 1.0;
        np.clampMins[0] = true; np.clampMaxes[0] = true;
        OP_ParAppendResult res = manager->appendFloat(np);
        assert(res == OP_ParAppendResult::Success);
    }

    {
        OP_NumericParameter np("Fade");
        np.label = "Fade To Black";
        np.page  = page;
        np.defaultValues[0] = 1.0;
        OP_ParAppendResult res = manager->appendToggle(np);
        assert(res == OP_ParAppendResult::Success);
    }

    {
        OP_NumericParameter np("Fadeamount");
        np.label = "Fade Amount";
        np.page  = page;
        np.defaultValues[0] = 1.0;
        np.minValues[0] = 0.0;  np.maxValues[0] = 1.0;
        np.minSliders[0] = 0.0; np.maxSliders[0] = 1.0;
        np.clampMins[0] = true; np.clampMaxes[0] = true;
        OP_ParAppendResult res = manager->appendFloat(np);
        assert(res == OP_ParAppendResult::Success);
    }

    const char* chanNames[] = { "Luminance", "Hue", "Saturation", "Value",
                                "Red", "Green", "Blue", "Alpha" };
    const char* depthPage = "Depth";
    {
        OP_StringParameter sp("Depthtop");
        sp.label = "Depth TOP";
        sp.page  = depthPage;
        OP_ParAppendResult r2 = manager->appendTOP(sp);
        assert(r2 == OP_ParAppendResult::Success);
    }
    {
        OP_StringParameter sp("Depthcompare");
        sp.label = "Depth Compare";
        sp.page  = depthPage;
        sp.defaultValue = "Less";
        const char* names[]  = { "Off", "Less", "Greater", "Equal", "Range" };
        const char* labels[] = { "Off", "Less Than", "Greater Than", "Equal To", "In Range" };
        OP_ParAppendResult res = manager->appendMenu(sp, 5, names, labels);
        assert(res == OP_ParAppendResult::Success);
    }
    {
        OP_StringParameter sp("Depthchannel");
        sp.label = "Depth Channel";
        sp.page  = depthPage;
        sp.defaultValue = "Red";
        OP_ParAppendResult res = manager->appendMenu(sp, 8, chanNames, chanNames);
        assert(res == OP_ParAppendResult::Success);
    }
    {
        OP_NumericParameter np("Depthvalue");
        np.label = "Depth Value";
        np.page  = depthPage;
        np.defaultValues[0] = 0.5;

        np.minSliders[0] = 0.0; np.maxSliders[0] = 1.0;
        np.clampMins[0] = false; np.clampMaxes[0] = false;
        OP_ParAppendResult res = manager->appendFloat(np);
        assert(res == OP_ParAppendResult::Success);
    }
    {
        OP_NumericParameter np("Depthtolerance");
        np.label = "Depth Tolerance";
        np.page  = depthPage;
        np.defaultValues[0] = 0.05;
        np.minSliders[0] = 0.0; np.maxSliders[0] = 0.5;
        np.clampMins[0] = false; np.clampMaxes[0] = false;
        OP_ParAppendResult res = manager->appendFloat(np);
        assert(res == OP_ParAppendResult::Success);
    }
    {
        OP_NumericParameter np("Depthrange");
        np.label = "Depth Range";
        np.page  = depthPage;
        np.defaultValues[0] = 0.25;  np.defaultValues[1] = 0.75;
        for (int i = 0; i < 2; ++i)
        {
            np.minSliders[i] = 0.0; np.maxSliders[i] = 1.0;
            np.clampMins[i] = false; np.clampMaxes[i] = false;
        }
        OP_ParAppendResult res = manager->appendFloat(np, 2);
        assert(res == OP_ParAppendResult::Success);
    }

    const char* maskPage = "Mask";
    {
        OP_StringParameter sp("Masktop");
        sp.label = "Mask TOP";
        sp.page  = maskPage;
        OP_ParAppendResult r2 = manager->appendTOP(sp);
        assert(r2 == OP_ParAppendResult::Success);
    }
    {
        OP_NumericParameter np("Maskthreshold");
        np.label = "Mask Threshold";
        np.page  = maskPage;
        np.defaultValues[0] = 0.5;
        np.minValues[0] = 0.0;  np.maxValues[0] = 1.0;
        np.minSliders[0] = 0.0; np.maxSliders[0] = 1.0;
        np.clampMins[0] = true; np.clampMaxes[0] = true;
        OP_ParAppendResult res = manager->appendFloat(np);
        assert(res == OP_ParAppendResult::Success);
    }

    {
        OP_NumericParameter np("Confine");
        np.label = "Confine To Region";
        np.page  = maskPage;
        np.defaultValues[0] = 1.0;
        OP_ParAppendResult res = manager->appendToggle(np);
        assert(res == OP_ParAppendResult::Success);
    }

    {
    const char* driverPage = "Driver";
    {
        OP_StringParameter sp("Drivertop");
        sp.label = "Driver TOP";
        sp.page  = driverPage;
        OP_ParAppendResult r3 = manager->appendTOP(sp);
        assert(r3 == OP_ParAppendResult::Success);
    }
    {
        OP_NumericParameter np("Drivermix");
        np.label = "Driver Mix";
        np.page  = driverPage;
        np.defaultValues[0] = 1.0;
        np.minValues[0] = 0.0;  np.maxValues[0] = 1.0;
        np.minSliders[0] = 0.0; np.maxSliders[0] = 1.0;
        np.clampMins[0] = true; np.clampMaxes[0] = true;
        OP_ParAppendResult res = manager->appendFloat(np);
        assert(res == OP_ParAppendResult::Success);
    }

    const char* compPage = "Composite";
    {
        OP_StringParameter sp("Compop");
        sp.label = "Operation";
        sp.page  = compPage;
        sp.defaultValue = "Over";
        OP_ParAppendResult res = manager->appendMenu(sp, comp::kNumOps, comp::kNames, comp::kLabels);
        assert(res == OP_ParAppendResult::Success);
    }
    {
        OP_NumericParameter np("Compmix");
        np.label = "Mix";
        np.page  = compPage;
        np.defaultValues[0] = 1.0;
        np.minSliders[0] = 0.0; np.maxSliders[0] = 1.0;
        np.clampMins[0] = true; np.clampMaxes[0] = true;
        OP_ParAppendResult res = manager->appendFloat(np);
        assert(res == OP_ParAppendResult::Success);
    }

        OP_StringParameter sp("Version");
        sp.label = "Version";
        sp.page  = "Version";
        sp.defaultValue = kVersion;
        OP_ParAppendResult res = manager->appendString(sp);
        assert(res == OP_ParAppendResult::Success);
    }
}
