#include "PixelStretchTOP.h"
#include "LayoutParams.h"

#include <cassert>
#include <cstdio>
#include <algorithm>
#include <cmath>

static const char* kVersion = "2.2.0";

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
    info->customOPInfo.minorVersion = 2;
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
    // Never call enablePar() here: it deadlocked TouchDesigner when a full parameter reset
    // was undone. Greying out happens in execute(), see applyEnables().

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
    const OP_TOPInput* maskTop = inputs->getParTOP("Masktop");
    applyEnables(inputs, maskTop != nullptr);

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

    {
        const char* why = nullptr;
        if (!pixelstretch::supportedResolution((int)inDesc.width, (int)inDesc.height, &why))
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
    myMaskSrc.requestTop(maskTop, myStream);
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
    p.geom      = layout::readGeometry(inputs);
    p.order     = (pixelstretch::Order)  std::clamp(inputs->getParInt("Order"), 0, 1);
    p.criterion = (pixelstretch::Channel)std::clamp(inputs->getParInt("Threshcrit"), 0, 7);
    p.threshold = (float)std::clamp(inputs->getParDouble("Threshold"), 0.0, 1.0);
    p.stretchLength = (float)std::clamp(inputs->getParDouble("Stretchlength"), 0.0, 1.0);
    p.fade       = inputs->getParInt("Fade") != 0;
    p.fadeAmount = (float)std::clamp(inputs->getParDouble("Fadeamount"), 0.0, 1.0);
    p.bypass     = inputs->getParInt("Bypass") != 0;

    p.compositeOp  = (comp::Op)std::clamp(inputs->getParInt("Compop"), 0, comp::kNumOps - 1);
    p.compositeMix = (float)std::clamp(inputs->getParDouble("Compmix"), 0.0, 1.0);
    p.effect       = (pixelstretch::Effect)std::clamp(inputs->getParInt("Effectop"), 0, pixelstretch::kNumEffects - 1);
    p.effectAmount = (float)std::clamp(inputs->getParDouble("Effectamount"), 0.0, 1.0);
    for (int i = 0; i < 3; ++i)
        p.tint[i] = (float)inputs->getParDouble("Effecttint", i);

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

    // Every parameter read happens before beginCUDAOperations(): TouchDesigner refuses them after.
    const auto  depthUnits   = (depthmap::Units)std::clamp(inputs->getParInt("Depthunits"), 0, 2);
    const bool  depthInvert  = inputs->getParInt("Depthinvert") != 0;
    const float depthRawNear = (float)inputs->getParDouble("Depthrawrange", 0);
    const float depthRawFar  = (float)inputs->getParDouble("Depthrawrange", 1);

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
    {
        const auto  units   = depthUnits;
        const bool  invert  = depthInvert;
        const float rawNear = depthRawNear;
        const float rawFar  = depthRawFar;
        const bool isFloat  = p.depthTex.tex != 0 && p.depthTex.isFloat != 0;
        // A different depth source shows up as a different size or format. No per-cook string
        // read: getParString() costs around 0.7 ms.
        const int64_t sig = p.depthTex.tex
            ? (((int64_t)p.depthTex.width << 34) | ((int64_t)p.depthTex.height << 4)
               | ((int64_t)p.depthTex.nch << 1) | (int64_t)p.depthTex.isFloat)
            : 0;

        float lo, hi;
        const bool fresh = myDepthProbe.poll(lo, hi);
        if (sig != myDepthSig || (int32_t)units != myDepthUnits)
        {
            myDepthMapper.reset();
            myDepthSig   = sig;
            myDepthUnits = (int32_t)units;
        }
        else if (fresh)
        {
            myDepthMapper.feed(lo, hi);
        }

        p.depthMap = myDepthMapper.map(units, isFloat, rawNear, rawFar, invert);
        myDepthNear = -p.depthMap.offset / p.depthMap.scale;
        myDepthFar  = (1.0f - p.depthMap.offset) / p.depthMap.scale;
        if (invert) std::swap(myDepthNear, myDepthFar);

        if (depthCmp != pixelstretch::DepthCompare::Off && isFloat
            && units == depthmap::Units::Auto)
            p.depthMap.measure = myDepthProbe.begin(myStream);
    }

    myStretcher.process(myInputSurface, myOutputSurface, p, myStream, &algoError);
    if (p.depthMap.measure)
        myDepthProbe.end(myStream);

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
    return 5;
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
    else if (index == 2)
    {
        chan->name->setString("driver_top_path");
        chan->value = (float)(int32_t)myDriverSrc.path();
    }
    else if (index == 3)
    {
        chan->name->setString("depth_near");
        chan->value = myDepthNear;
    }
    else
    {
        chan->name->setString("depth_far");
        chan->value = myDepthFar;
    }
}

void
PixelStretchTOP::applyEnables(const OP_Inputs* inputs, bool haveMask)
{
    layout::EnableList e;
    // Loops are seamless unless a depth or mask region cuts them (see writeKernel).
    const bool regionCuts = haveMask || inputs->getParInt("Depthcompare") != 0;
    layout::lineEnables(inputs, e, regionCuts);
    layout::depthEnables(inputs, e);
    const int fx = inputs->getParInt("Effectop");
    e.add("Effectamount", fx != 0);
    e.add("Effecttint",   fx == (int)pixelstretch::Effect::StreakTint);
    e.add("Fadeamount", inputs->getParInt("Fade") != 0);
    layout::applyIfChanged(inputs, e, myEnableMask, myEnableApplied);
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
    layout::appendDirectionMenu(manager, page, "Stretch Direction");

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
    layout::appendLinePars(manager, page);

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
        OP_StringParameter sp("Depthunits");
        sp.label = "Depth Units";
        sp.page  = depthPage;
        sp.defaultValue = "Auto";
        sp.help  = "How depth values become 0 (near) to 1 (far) before the compare. "
                   "Auto: 8/16-bit depth is used as is; float depth (metres, disparity) is "
                   "remapped from its own nearest to farthest value, measured every frame "
                   "at no extra cost. Already 0-1: used as is. Raw: remapped from the "
                   "Raw Near / Far values below, in the source's units.";
        OP_ParAppendResult res = manager->appendMenu(sp, 3, depthmap::kUnitNames, depthmap::kUnitLabels);
        assert(res == OP_ParAppendResult::Success);
    }
    {
        OP_NumericParameter np("Depthrawrange");
        np.label = "Raw Near / Far";
        np.page  = depthPage;
        np.help  = "Used when Depth Units is Raw: the source values that become 0 and 1.";
        np.defaultValues[0] = 0.5;  np.defaultValues[1] = 5.0;
        for (int i = 0; i < 2; ++i)
        {
            np.minSliders[i] = 0.0; np.maxSliders[i] = 10.0;
            np.clampMins[i] = false; np.clampMaxes[i] = false;
        }
        OP_ParAppendResult res = manager->appendFloat(np, 2);
        assert(res == OP_ParAppendResult::Success);
    }
    {
        OP_NumericParameter np("Depthinvert");
        np.label = "Invert Depth";
        np.page  = depthPage;
        np.help  = "Flip the remapped depth so near is 1 and far is 0.";
        np.defaultValues[0] = 0.0;
        OP_ParAppendResult res = manager->appendToggle(np);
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
        np.help  = "With Depth Compare on In Range, only pixels whose depth (0 near, 1 far "
                   "after Depth Units) lies between these two values are affected. The "
                   "defaults keep the middle half and skip the nearest and farthest quarter.";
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

    const char* effectPage = "Effect";
    {
        OP_StringParameter sp("Effectop");
        sp.label = "Effect";
        sp.page  = effectPage;
        sp.defaultValue = "Off";
        sp.help  = "Extra looks on the stretched result, before the Composite page. Streaks Only: only the smeared pixels show, the rest turn transparent. Streak Glow: smears brighten toward the pixel they come from, like light trails. Streak Tint: smears shift toward the Tint colour along their length. Streak Map: a greyscale matte, white at each smear's source fading to black at its end.";
        { OP_ParAppendResult r_ = manager->appendMenu(sp, pixelstretch::kNumEffects, pixelstretch::kEffectNames, pixelstretch::kEffectLabels); assert(r_ == OP_ParAppendResult::Success); (void)r_; }
    }
    {
        OP_NumericParameter np("Effectamount");
        np.label = "Effect Amount";
        np.page  = effectPage;
        np.help  = "How strongly the effect applies: 0 is none, 1 is the full look.";
        np.defaultValues[0] = 1.0;
        np.minValues[0] = 0.0;  np.maxValues[0] = 1.0;
        np.minSliders[0] = 0.0; np.maxSliders[0] = 1.0;
        np.clampMins[0] = true; np.clampMaxes[0] = true;
        { OP_ParAppendResult r_ = manager->appendFloat(np); assert(r_ == OP_ParAppendResult::Success); (void)r_; }
    }
    {
        OP_NumericParameter np("Effecttint");
        np.label = "Tint";
        np.page  = effectPage;
        np.help  = "Colour used by the tint effect.";
        np.defaultValues[0] = 1.0; np.defaultValues[1] = 1.0; np.defaultValues[2] = 1.0;
        for (int i = 0; i < 3; ++i) { np.minSliders[i] = 0.0; np.maxSliders[i] = 1.0; }
        { OP_ParAppendResult r_ = manager->appendRGB(np); assert(r_ == OP_ParAppendResult::Success); (void)r_; }
    }

    const char* compPage = "Composite";
    {
        OP_StringParameter sp("Compop");
        sp.label = "Operation";
        sp.page  = compPage;
        sp.defaultValue = "Off";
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

}
