/* Pixel Stretch TOP — TD SDK glue.
 * mirrors the CudaTOP sample (Samples/CPlusPlus/CudaTOP).
 */
#include "PixelStretchTOP.h"

#include <cassert>
#include <cstdio>
#include <algorithm>

// keep in sync with customOPInfo.major/minorVersion below
static const char* kVersion = "2.0.1";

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

    // 1 required image input; 2 = optional depth map, 3 = optional mask
    info->customOPInfo.minInputs = 1;
    info->customOPInfo.maxInputs = 3;

    info->customOPInfo.majorVersion = 2;
    info->customOPInfo.minorVersion = 0;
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

static bool
isSupported8BitRGBA(OP_PixelFormat f)
{
    return f == OP_PixelFormat::BGRA8Fixed || f == OP_PixelFormat::RGBA8Fixed;
}

// Map TD's declared pixel format to the aux decode layout. textureDesc is authoritative
// for the interop array's element layout; deriving it here avoids cudaArrayGetInfo(),
// which can fail on arrays TD imports from Vulkan external memory even though the array
// itself is perfectly usable (seen as a bogus "unsupported pixel format" on valid
// 32-bit float depth inputs).
static bool
auxFormatFromTD(OP_PixelFormat pf, auxtex::AuxFormat& fmt, auxtex::AuxSemantic& sem,
                int32_t& bgra)
{
    using PF = OP_PixelFormat;
    using AF = auxtex::AuxFormat;
    using AS = auxtex::AuxSemantic;
    fmt = AF::None; sem = AS::Mono; bgra = 0;
    switch (pf)
    {
        case PF::BGRA8Fixed:   fmt = AF::RGBA8;   bgra = 1;            break;
        case PF::RGBA8Fixed:   fmt = AF::RGBA8;                        break;
        case PF::RGBA16Fixed:  fmt = AF::RGBA16U;                      break;
        case PF::RGBA16Float:  fmt = AF::RGBA16F;                      break;
        case PF::RGBA32Float:  fmt = AF::RGBA32F;                      break;
        case PF::Mono8Fixed:   fmt = AF::R8;                           break;
        case PF::Mono16Fixed:  fmt = AF::R16U;                         break;
        case PF::Mono16Float:  fmt = AF::R16F;                         break;
        case PF::Mono32Float:  fmt = AF::R32F;                         break;
        case PF::A8Fixed:      fmt = AF::R8;      sem = AS::Alpha;     break;
        case PF::A16Fixed:     fmt = AF::R16U;    sem = AS::Alpha;     break;
        case PF::A16Float:     fmt = AF::R16F;    sem = AS::Alpha;     break;
        case PF::A32Float:     fmt = AF::R32F;    sem = AS::Alpha;     break;
        case PF::MonoA8Fixed:  fmt = AF::RG8;     sem = AS::MonoAlpha; break;
        case PF::MonoA16Fixed: fmt = AF::RG16U;   sem = AS::MonoAlpha; break;
        case PF::MonoA16Float: fmt = AF::RG16F;   sem = AS::MonoAlpha; break;
        case PF::MonoA32Float: fmt = AF::RG32F;   sem = AS::MonoAlpha; break;
        case PF::RG8Fixed:     fmt = AF::RG8;     sem = AS::RedGreen;  break;
        case PF::RG16Fixed:    fmt = AF::RG16U;   sem = AS::RedGreen;  break;
        case PF::RG16Float:    fmt = AF::RG16F;   sem = AS::RedGreen;  break;
        case PF::RG32Float:    fmt = AF::RG32F;   sem = AS::RedGreen;  break;
        default: return false;   // RGB10A2Fixed / RGB11Float / Invalid
    }
    return true;
}

enum class AuxStatus { NotConnected, Ok, NoArray, BadFormat };

// Describe an optional aux input (depth / mask) so the kernels can decode it.
static AuxStatus
setupAuxTex(auxtex::AuxTex& t, cudaSurfaceObject_t* surface,
            const OP_CUDAArrayInfo* arrayInfo)
{
    t = auxtex::AuxTex();

    if (!arrayInfo || !arrayInfo->cudaArray)
    {
        if (*surface) { cudaDestroySurfaceObject(*surface); *surface = 0; }
        return arrayInfo ? AuxStatus::NoArray : AuxStatus::NotConnected;
    }

    auxtex::AuxFormat   fmt;
    auxtex::AuxSemantic sem;
    int32_t             bgra;
    if (!auxFormatFromTD(arrayInfo->textureDesc.pixelFormat, fmt, sem, bgra))
    {
        if (*surface) { cudaDestroySurfaceObject(*surface); *surface = 0; }
        return AuxStatus::BadFormat;
    }

    setupCudaSurface(surface, arrayInfo->cudaArray);
    if (*surface == 0)
        return AuxStatus::NoArray;

    t.surf   = *surface;
    t.width  = (int)arrayInfo->textureDesc.width;
    t.height = (int)arrayInfo->textureDesc.height;
    t.fmt    = fmt;
    t.sem    = sem;
    t.bgra   = bgra;
    return AuxStatus::Ok;
}

PixelStretchTOP::PixelStretchTOP(const OP_NodeInfo* info, TOP_Context* context) :
    myNodeInfo(info), myContext(context), myStream(0),
    myInputSurface(0), myOutputSurface(0), myDepthSurface(0), myMaskSurface(0),
    myError(nullptr)
{
    cudaStreamCreate(&myStream);
}

PixelStretchTOP::~PixelStretchTOP()
{
    if (myInputSurface)  cudaDestroySurfaceObject(myInputSurface);
    if (myOutputSurface) cudaDestroySurfaceObject(myOutputSurface);
    if (myDepthSurface)  cudaDestroySurfaceObject(myDepthSurface);
    if (myMaskSurface)   cudaDestroySurfaceObject(myMaskSurface);
    if (myStream)        cudaStreamDestroy(myStream);
}

void
PixelStretchTOP::getGeneralInfo(TOP_GeneralInfo* ginfo, const OP_Inputs* inputs, void*)
{
    ginfo->cookEveryFrame = false;
    ginfo->cookEveryFrameIfAsked = false;
    // Version read-only (runs even with no input, when execute early-returns)
    if (inputs) inputs->enablePar("Version", false);
}

void
PixelStretchTOP::getInfoPopupString(OP_String* info, void*)
{
    char buf[128];
    snprintf(buf, sizeof(buf),
             "Pixel Stretch v%s\nIn 1: image   In 2: depth map   In 3: mask", kVersion);
    info->setString(buf);
}

void
PixelStretchTOP::execute(TOP_Output* output, const OP_Inputs* inputs, void*)
{
    myError = nullptr;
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
    if (!isSupported8BitRGBA(inDesc.pixelFormat))
    {
        myError = "Input must be 8-bit RGBA/BGRA (BGRA8Fixed or RGBA8Fixed).";
        return;
    }
    if ((int)inDesc.width > pixelstretch::kMaxDim || (int)inDesc.height > pixelstretch::kMaxDim)
    {
        myError = "Resolution exceeds the 16384-pixel limit.";
        return;
    }

    TOP_CUDAOutputInfo info;
    info.textureDesc = inDesc;
    info.stream      = myStream;

    // all input/param queries BEFORE beginCUDAOperations()
    OP_CUDAAcquireInfo acquireInfo;
    acquireInfo.stream = myStream;
    const OP_CUDAArrayInfo* inputArrayInfo = topInput->getCUDAArray(acquireInfo, nullptr);

    // Optional aux inputs. Both may be left unconnected, and TD allows a gap (a mask on
    // input 3 with no depth on input 2), so each slot is probed independently.
    const OP_CUDAArrayInfo* depthArrayInfo = nullptr;
    const OP_CUDAArrayInfo* maskArrayInfo  = nullptr;
    for (int slot = 1; slot <= 2; ++slot)
    {
        // getInputTOP() returns null for an unconnected slot. Do not gate on
        // getNumInputs(): it counts connections, which would skip a mask on input 3
        // when input 2 is left empty.
        const OP_TOPInput* aux = inputs->getInputTOP(slot);
        if (!aux) continue;
        if (aux->textureDesc.texDim != OP_TexDim::e2D) continue;  // ignore non-2D silently
        const OP_CUDAArrayInfo* ai = aux->getCUDAArray(acquireInfo, nullptr);
        if (slot == 1) depthArrayInfo = ai; else maskArrayInfo = ai;
    }

    const OP_CUDAArrayInfo* outputArrayInfo = output->createCUDAArray(info, nullptr);
    if (!outputArrayInfo)
    {
        myError = "Failed to create output CUDA array.";
        return;
    }

    pixelstretch::Params p;
    p.width     = (int)inDesc.width;
    p.height    = (int)inDesc.height;
    p.bgra      = (inDesc.pixelFormat == OP_PixelFormat::BGRA8Fixed);
    p.axis      = (pixelstretch::Axis)   std::clamp(inputs->getParInt("Axis"), 0, 1);
    p.order     = (pixelstretch::Order)  std::clamp(inputs->getParInt("Order"), 0, 1);
    p.criterion = (pixelstretch::Channel)std::clamp(inputs->getParInt("Threshcrit"), 0, 7);
    p.threshold = (float)std::clamp(inputs->getParDouble("Threshold"), 0.0, 1.0);
    p.stretchLength = (float)std::clamp(inputs->getParDouble("Stretchlength"), 0.0, 1.0);
    p.fade       = inputs->getParInt("Fade") != 0;
    p.fadeAmount = (float)std::clamp(inputs->getParDouble("Fadeamount"), 0.0, 1.0);
    p.bypass     = inputs->getParInt("Bypass") != 0;

    p.depthCompare = (pixelstretch::DepthCompare)std::clamp(inputs->getParInt("Depthcompare"), 0, 4);
    p.depthChannel = (pixelstretch::Channel)     std::clamp(inputs->getParInt("Depthchannel"), 0, 7);
    p.depthValue   = (float)std::clamp(inputs->getParDouble("Depthvalue"), 0.0, 1.0);
    p.depthTol     = (float)std::clamp(inputs->getParDouble("Depthtolerance"), 0.0, 1.0);
    {
        float lo = (float)std::clamp(inputs->getParDouble("Depthrange", 0), 0.0, 1.0);
        float hi = (float)std::clamp(inputs->getParDouble("Depthrange", 1), 0.0, 1.0);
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

    // cudaArray pointers for the aux inputs are only valid inside the CUDA block too
    const AuxStatus depthSt = setupAuxTex(p.depthTex, &myDepthSurface, depthArrayInfo);
    const AuxStatus maskSt  = setupAuxTex(p.maskTex,  &myMaskSurface,  maskArrayInfo);
    if      (depthSt == AuxStatus::BadFormat)
        myError = "Depth input (2): unsupported pixel format (RGB10A2 / RGB11Float). "
                  "Any Mono/RG/RGBA TOP in 8-bit, 16-bit or float works.";
    else if (depthSt == AuxStatus::NoArray)
        myError = "Depth input (2): TouchDesigner could not hand this texture to CUDA. "
                  "Insert a Null TOP right before this input.";
    else if (maskSt == AuxStatus::BadFormat)
        myError = "Mask input (3): unsupported pixel format (RGB10A2 / RGB11Float). "
                  "Any Mono/RG/RGBA TOP in 8-bit, 16-bit or float works.";
    else if (maskSt == AuxStatus::NoArray)
        myError = "Mask input (3): TouchDesigner could not hand this texture to CUDA. "
                  "Insert a Null TOP right before this input.";

    // swallow benign sticky error from surface (re)creation so process() reports only this cook
    cudaGetLastError();

    const char* algoError = nullptr;
    myStretcher.process(myInputSurface, myOutputSurface, p, myStream, &algoError);
    if (algoError)
        myError = algoError;

    myContext->endCUDAOperations(nullptr);
}

void
PixelStretchTOP::getErrorString(OP_String* error, void*)
{
    error->setString(myError);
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
        np.minValues[0] = 0.0;  np.maxValues[0] = 1.0;
        np.minSliders[0] = 0.0; np.maxSliders[0] = 1.0;
        np.clampMins[0] = true; np.clampMaxes[0] = true;
        OP_ParAppendResult res = manager->appendFloat(np);
        assert(res == OP_ParAppendResult::Success);
    }
    {
        OP_NumericParameter np("Depthtolerance");
        np.label = "Depth Tolerance";
        np.page  = depthPage;
        np.defaultValues[0] = 0.05;
        np.minValues[0] = 0.0;  np.maxValues[0] = 1.0;
        np.minSliders[0] = 0.0; np.maxSliders[0] = 0.5;
        np.clampMins[0] = true; np.clampMaxes[0] = true;
        OP_ParAppendResult res = manager->appendFloat(np);
        assert(res == OP_ParAppendResult::Success);
    }
    {
        OP_NumericParameter np("Depthrange");
        np.label = "Depth Range";
        np.page  = depthPage;
        np.defaultValues[0] = 0.4;  np.defaultValues[1] = 0.6;
        for (int i = 0; i < 2; ++i)
        {
            np.minValues[i] = 0.0;  np.maxValues[i] = 1.0;
            np.minSliders[i] = 0.0; np.maxSliders[i] = 1.0;
            np.clampMins[i] = true; np.clampMaxes[i] = true;
        }
        OP_ParAppendResult res = manager->appendFloat(np, 2);
        assert(res == OP_ParAppendResult::Success);
    }

    // ---------------------------- Mask (input 3) -----------------------------
    const char* maskPage = "Mask";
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
        np.defaultValues[0] = 0.0;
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
