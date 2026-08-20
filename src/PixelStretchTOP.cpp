/* Pixel Stretch TOP — TD SDK glue.
 * mirrors the CudaTOP sample (Samples/CPlusPlus/CudaTOP).
 */
#include "PixelStretchTOP.h"

#include <cassert>
#include <cstdio>
#include <algorithm>
#include <cmath>

// keep in sync with customOPInfo.major/minorVersion below
static const char* kVersion = "3.1.1";

extern "C"
{

DLLEXPORT void
FillTOPPluginInfo(TOP_PluginInfo* info)
{
    if (!info->setAPIVersion(TOPCPlusPlusAPIVersion))
        return;

    info->executeMode = TOP_ExecuteMode::CUDA;

    info->customOPInfo.opType->setString("Pixelstretch");
    info->customOPInfo.opLabel->setString("Pixel Stretch");
    info->customOPInfo.opIcon->setString("PXT");
    info->customOPInfo.authorName->setString("SAT");
    info->customOPInfo.authorEmail->setString("levoy@sat.qc.ca");

    // Exactly one input, on purpose. Depth and mask arrive through parameters because asking
    // TouchDesigner for a second input hangs it (AuxSource.h). Capping this at 1 makes that
    // hang unreachable instead of leaving two connectors that would trigger it.
    info->customOPInfo.minInputs = 1;
    info->customOPInfo.maxInputs = 1;

    info->customOPInfo.majorVersion = 3;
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

} // extern "C"

// recreate every cook, never cache: bypass/reactivate frees the cudaArray, leaving a
// cached handle stale (sticky cudaErrorInvalidResourceHandle)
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

// The frame's format decides how the criterion channel decodes, how many bytes each pixel move
// costs, and how the fade scales colour. PixelIO describes every format TouchDesigner can hand
// over except the two packed ones.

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
    // myStretcher frees its buffers
}

void
PixelStretchTOP::getGeneralInfo(TOP_GeneralInfo* ginfo, const OP_Inputs*, void*)
{
    ginfo->cookEveryFrame = false;
    ginfo->cookEveryFrameIfAsked = false;
    // Do NOT call enablePar() (or anything else that mutates parameter state) from here.
    //
    // getGeneralInfo() runs while TouchDesigner is deciding what to cook. Undoing a full
    // "Reset Parameters" rewrites the whole parameter set at that moment, and an enablePar()
    // call landing in the middle of it deadlocks the application -- a hard freeze that has to
    // be killed from Task Manager. Traced to the exact call: over 344 rounds the log shows
    // "BEFORE enablePar" 344 times and "AFTER enablePar" 343, and the 344th never returns.
    // A single parameter change undoes fine; only the full reset does it.
    //
    // Nothing is lost by leaving it out: execute() disables Version before any of its early
    // returns, so the read-only state is applied on every cook including the no-input one.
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
    myWarning = nullptr;
    inputs->enablePar("Version", false);   // read-only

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
    // The bound is on the axis being stretched, not on both dimensions, so read the axis here.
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

    // Every inputs->* and TOP acquisition happens BEFORE beginCUDAOperations().
    OP_CUDAAcquireInfo acquireInfo;
    acquireInfo.stream = myStream;
    const OP_CUDAArrayInfo* inputArrayInfo = topInput->getCUDAArray(acquireInfo, nullptr);

    // Read the comparison first: it decides whether the depth map is wanted at all.
    const pixelstretch::DepthCompare depthCmp =
        (pixelstretch::DepthCompare)std::clamp(inputs->getParInt("Depthcompare"), 0, 4);
    const bool depthWanted = (depthCmp != pixelstretch::DepthCompare::Off);

    // Referenced TOPs, acquired zero-copy exactly like the image -- but only the ones this
    // frame will actually sample. Asking TouchDesigner for a referenced TOP makes it resolve
    // the path and hand over its texture, so doing it for a depth map the comparison is going
    // to ignore is pure cost, and Depth Compare is Off by default. getParString() just reads
    // the path text, which resolves nothing.
    const char* depthPath = inputs->getParString("Depthtop");
    const bool  depthRefd = (depthPath != nullptr && depthPath[0] != '\0');
    if (depthWanted) myDepthSrc.requestPar(inputs, "Depthtop", myStream);
    else             myDepthSrc.forget();
    myMaskSrc.requestPar(inputs, "Masktop", myStream);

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

    p.depthCompare = depthCmp;
    p.depthChannel = (pixelstretch::Channel)     std::clamp(inputs->getParInt("Depthchannel"), 0, 7);
    // Depth values are deliberately NOT clamped to 0..1. A 32-bit float depth input can carry
    // metres, disparity, or any other unbounded scale, and clamping here would collapse every
    // comparison against such a map into the 0..1 window.
    p.depthValue   = (float)inputs->getParDouble("Depthvalue");
    p.depthTol     = fabsf((float)inputs->getParDouble("Depthtolerance"));
    {
        const float lo = (float)inputs->getParDouble("Depthrange", 0);
        const float hi = (float)inputs->getParDouble("Depthrange", 1);
        p.depthMin = std::min(lo, hi);   // tolerate an inverted range
        p.depthMax = std::max(lo, hi);
    }
    p.maskThreshold = (float)std::clamp(inputs->getParDouble("Maskthreshold"), 0.0, 1.0);
    p.confine       = inputs->getParInt("Confine") != 0;

    // grey out the depth controls that the selected comparison does not use
    {
        const bool onDepth = p.depthCompare != pixelstretch::DepthCompare::Off;
        const bool isRange = p.depthCompare == pixelstretch::DepthCompare::Range;
        inputs->enablePar("Depthchannel",   onDepth);
        inputs->enablePar("Depthvalue",     onDepth && !isRange);
        inputs->enablePar("Depthtolerance", p.depthCompare == pixelstretch::DepthCompare::Equal);
        inputs->enablePar("Depthrange",     isRange);
    }

    // A referenced depth TOP that the comparison will ignore is almost certainly a mistake.
    // This reads the parameter text rather than the acquired source, because when the
    // comparison is Off the source is deliberately never acquired.
    if (!depthWanted && depthRefd)
        myWarning = "A Depth TOP is referenced but Depth Compare is Off, so it is ignored.";

    // ---- CUDA: cudaArray pointers become valid here -----------------------------------
    // Everything from here to endCUDAOperations() must be CUDA work only, and must never
    // block the host: begin/end wrap TouchDesigner's Vulkan-CUDA semaphore handshake, and a
    // host-side wait inside that window deadlocks the application.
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

    // Building the texture views needs the CUDA context, so it happens inside the bracket.
    const auxsrc::AuxStatus depthSt = myDepthSrc.resolve(p.depthTex);
    const auxsrc::AuxStatus maskSt  = myMaskSrc.resolve(p.maskTex);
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

    // Swallow any benign sticky error from surface re-creation, so process() reports only
    // what happened on this cook.
    cudaGetLastError();

    const char* algoError = nullptr;
    myStretcher.process(myInputSurface, myOutputSurface, p, myStream, &algoError);
    // Do not overwrite an aux diagnostic set above: "put a Null TOP between it and this
    // node" tells the user what to fix, and a generic kernel error does not.
    if (algoError && !myError)
        myError = algoError;

    // Work is left queued on the stream on purpose. TouchDesigner orders it through the
    // semaphores it signals here; waiting for it on the host would deadlock.
    myContext->endCUDAOperations(nullptr);
}

void
PixelStretchTOP::getErrorString(OP_String* error, void*)
{
    error->setString(myError);
}

void
PixelStretchTOP::getWarningString(OP_String* warning, void*)
{
    warning->setString(myWarning);
}

// Name shown when hovering the input connector (TD 2025.33070+ API).
void
PixelStretchTOP::inputConnectorLabel(int index, OP_InputLabel* inputLabel, void*)
{
    // OP_InputLabel::label has no initialiser in the SDK header ("OP_String* label;", with
    // only reserved[] zeroed), so nothing in the type guarantees it is set -- TouchDesigner
    // fills it in before the callback, and in practice always does. The check below is cheap
    // insurance against a null, and that is all it is: it cannot catch a non-null garbage
    // pointer, so do not read it as proof this callback is safe against a broken host.
    if (!inputLabel || !inputLabel->label)
        return;

    if (index == 0)
        inputLabel->label->setString("Image");
}

// Info CHOP: how each referenced aux TOP was read this cook.
//   0 = not referenced, 1 = zero-copy CUDA array, 2 = TouchDesigner did not map it
int32_t
PixelStretchTOP::getNumInfoCHOPChans(void*)
{
    return 2;
}

void
PixelStretchTOP::getInfoCHOPChan(int32_t index, OP_InfoCHOPChan* chan, void*)
{
    if (index == 0)
    {
        chan->name->setString("depth_top_path");
        chan->value = (float)(int32_t)myDepthSrc.path();
    }
    else
    {
        chan->name->setString("mask_top_path");
        chan->value = (float)(int32_t)myMaskSrc.path();
    }
}

void
PixelStretchTOP::setupParameters(OP_ParameterManager* manager, void*)
{
    const char* page = "Stretch";

    // Bypass — API doesn't report native Bypass to plugin, so expose our own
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
    // Stretch Order — fill direction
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
    // Threshold Criterion — Alpha reproduces the original alpha-based mode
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
    // Threshold (1 = no effect, 0 = full effect / blank)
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
    // Stretch Length — how far the smear travels into each held section (0..1).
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
    // Fade to Black — ramp each held section from the survivor color to black.
    {
        OP_NumericParameter np("Fade");
        np.label = "Fade To Black";
        np.page  = page;
        np.defaultValues[0] = 1.0;
        OP_ParAppendResult res = manager->appendToggle(np);
        assert(res == OP_ParAppendResult::Success);
    }
    // Fade Amount — 0 = flat hold, 1 = reaches black at the end of each held section.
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
    // ---------------------------- Depth (input 2) ----------------------------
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
        sp.defaultValue = "Red";   // depth maps carry depth in R (and in mono, R == value)
        OP_ParAppendResult res = manager->appendMenu(sp, 8, chanNames, chanNames);
        assert(res == OP_ParAppendResult::Success);
    }
    {
        OP_NumericParameter np("Depthvalue");
        np.label = "Depth Value";
        np.page  = depthPage;
        np.defaultValues[0] = 0.5;
        // Sliders cover the usual normalised 0..1 depth map, but the value is NOT clamped:
        // a 32-bit float input can carry metres, disparity, or any other unbounded scale,
        // and typing a number outside the slider must keep working.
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

    // ---------------------------- Mask (input 3) -----------------------------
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
    // Confine — off lets the smear escape the region and fill to the end of each line,
    // on clips it to the region and passes everything outside through untouched.
    {
        OP_NumericParameter np("Confine");
        np.label = "Confine To Region";
        np.page  = maskPage;
        np.defaultValues[0] = 1.0;
        OP_ParAppendResult res = manager->appendToggle(np);
        assert(res == OP_ParAppendResult::Success);
    }

    // Version — read-only string on its own tab (shows the version the node was made with).
    {
        OP_StringParameter sp("Version");
        sp.label = "Version";
        sp.page  = "Version";
        sp.defaultValue = kVersion;
        OP_ParAppendResult res = manager->appendString(sp);
        assert(res == OP_ParAppendResult::Success);
    }
}
