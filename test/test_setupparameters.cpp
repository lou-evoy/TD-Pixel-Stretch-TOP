/* Regression test: setupParameters() must actually append its parameters in a RELEASE build.
 *
 * Pixel Sort v3.0.0 shipped with every append written as an assert() argument. Release defines
 * NDEBUG, assert() expands to nothing, so the appends were never evaluated: that node came up in
 * TouchDesigner with only its built-in Common page and "Cannot find parameter named: ..." for
 * every parameter it queried. It still built, linked, loaded and cooked, and every golden-hash
 * test still passed, because none of them look at the parameters.
 *
 * This node did NOT have that defect. It is guarded anyway: it is deliberately kept in lockstep
 * with the sorter by hand-applied edits, which is exactly how it would acquire it.
 *
 * Drives the real setupParameters() through a recording OP_ParameterManager and checks the
 * parameters, their pages, their order and their menu entries. It MUST be compiled with NDEBUG
 * and optimisation, exactly like the shipping DLL -- that is the whole point.
 */
#include "PixelStretchTOP.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#ifndef NDEBUG
#error "Build this test with /DNDEBUG. Without it, the defect it guards against cannot occur."
#endif

using namespace TD;

namespace {

struct Appended
{
    std::string kind;
    std::string name;
    std::string label;
    std::string page;
    std::vector<std::string> menu;
    int size = 1;
};

class RecordingManager : public OP_ParameterManager
{
public:
    std::vector<Appended> pars;

    OP_ParAppendResult num(const char* kind, const OP_NumericParameter& np, int size = 1)
    {
        Appended a;
        a.kind = kind; a.size = size;
        a.name  = np.name  ? np.name  : "";
        a.label = np.label ? np.label : "";
        a.page  = np.page  ? np.page  : "";
        pars.push_back(a);
        return OP_ParAppendResult::Success;
    }
    OP_ParAppendResult str(const char* kind, const OP_StringParameter& sp)
    {
        Appended a;
        a.kind = kind;
        a.name  = sp.name  ? sp.name  : "";
        a.label = sp.label ? sp.label : "";
        a.page  = sp.page  ? sp.page  : "";
        pars.push_back(a);
        return OP_ParAppendResult::Success;
    }

    OP_ParAppendResult appendFloat(const OP_NumericParameter& np, int32_t size) override { return num("float", np, size); }
    OP_ParAppendResult appendInt(const OP_NumericParameter& np, int32_t size) override   { return num("int", np, size); }
    OP_ParAppendResult appendToggle(const OP_NumericParameter& np) override              { return num("toggle", np); }
    OP_ParAppendResult appendString(const OP_StringParameter& sp) override               { return str("string", sp); }
    OP_ParAppendResult appendTOP(const OP_StringParameter& sp) override                  { return str("TOP", sp); }

    OP_ParAppendResult appendMenu(const OP_StringParameter& sp, int32_t nitems,
                                  const char** names, const char** labels) override
    {
        str("menu", sp);
        for (int32_t i = 0; i < nitems; ++i)
            pars.back().menu.push_back(names && names[i] ? names[i] : "<null>");
        pars.back().size = nitems;
        (void)labels;
        return OP_ParAppendResult::Success;
    }

    OP_ParAppendResult appendXY(const OP_NumericParameter& np) override        { return num("xy", np); }
    OP_ParAppendResult appendXYZ(const OP_NumericParameter& np) override       { return num("xyz", np); }
    OP_ParAppendResult appendXYZW(const OP_NumericParameter& np) override      { return num("xyzw", np); }
    OP_ParAppendResult appendUV(const OP_NumericParameter& np) override        { return num("uv", np); }
    OP_ParAppendResult appendUVW(const OP_NumericParameter& np) override       { return num("uvw", np); }
    OP_ParAppendResult appendWH(const OP_NumericParameter& np) override        { return num("wh", np); }
    OP_ParAppendResult appendRGB(const OP_NumericParameter& np) override       { return num("rgb", np); }
    OP_ParAppendResult appendRGBA(const OP_NumericParameter& np) override      { return num("rgba", np); }
    OP_ParAppendResult appendPulse(const OP_NumericParameter& np) override     { return num("pulse", np); }
    OP_ParAppendResult appendMomentary(const OP_NumericParameter& np) override { return num("momentary", np); }
    OP_ParAppendResult appendDynamicMenu(const OP_NumericParameter& np) override { return num("dynmenu", np); }
    OP_ParAppendResult appendFile(const OP_StringParameter& sp) override       { return str("file", sp); }
    OP_ParAppendResult appendFileSave(const OP_StringParameter& sp) override   { return str("filesave", sp); }
    OP_ParAppendResult appendFolder(const OP_StringParameter& sp) override     { return str("folder", sp); }
    OP_ParAppendResult appendDAT(const OP_StringParameter& sp) override        { return str("DAT", sp); }
    OP_ParAppendResult appendCHOP(const OP_StringParameter& sp) override       { return str("CHOP", sp); }
    OP_ParAppendResult appendSOP(const OP_StringParameter& sp) override        { return str("SOP", sp); }
    OP_ParAppendResult appendPOP(const OP_StringParameter& sp) override        { return str("POP", sp); }
    OP_ParAppendResult appendMAT(const OP_StringParameter& sp) override        { return str("MAT", sp); }
    OP_ParAppendResult appendCOMP(const OP_StringParameter& sp) override       { return str("COMP", sp); }
    OP_ParAppendResult appendPanelCOMP(const OP_StringParameter& sp) override  { return str("panelCOMP", sp); }
    OP_ParAppendResult appendObject(const OP_StringParameter& sp) override     { return str("object", sp); }
    OP_ParAppendResult appendOP(const OP_StringParameter& sp) override         { return str("OP", sp); }
    OP_ParAppendResult appendPython(const OP_StringParameter& sp) override     { return str("python", sp); }
    OP_ParAppendResult appendHeader(const OP_StringParameter& sp) override     { return str("header", sp); }
    OP_ParAppendResult appendDynamicStringMenu(const OP_StringParameter& sp) override { return str("dynstrmenu", sp); }
    OP_ParAppendResult appendStringMenu(const OP_StringParameter& sp, int32_t nitems,
                                        const char** names, const char** labels) override
    { return appendMenu(sp, nitems, names, labels); }
};

int failures = 0;

void check(bool ok, const char* what)
{
    printf("  %-4s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++failures;
}

struct Expect { const char* name; const char* kind; const char* page; };

const Expect kExpected[] = {
    { "Bypass",         "toggle", "Stretch" },
    { "Axis",           "menu",   "Stretch" },
    { "Order",          "menu",   "Stretch" },
    { "Threshcrit",     "menu",   "Stretch" },
    { "Threshold",      "float",  "Stretch" },
    { "Stretchlength",  "float",  "Stretch" },
    { "Fade",           "toggle", "Stretch" },
    { "Fadeamount",     "float",  "Stretch" },
    { "Lineangle",      "float",  "Stretch" },
    { "Linecenter",     "xy",     "Stretch" },
    { "Linestart",      "float",  "Stretch" },
    { "Linewidth",      "float",  "Stretch" },
    { "Spiralpitch",    "float",  "Stretch" },
    { "Domeradius",     "float",  "Stretch" },
    { "Domefov",        "float",  "Stretch" },
    { "Domelines",      "menu",   "Stretch" },
    { "Poletilt",       "float",  "Stretch" },
    { "Poledir",        "float",  "Stretch" },
    { "Depthtop",       "TOP",    "Depth" },
    { "Depthcompare",   "menu",   "Depth" },
    { "Depthchannel",   "menu",   "Depth" },
    { "Depthunits",     "menu",   "Depth" },
    { "Depthrawrange",  "float",  "Depth" },
    { "Depthinvert",    "toggle", "Depth" },
    { "Depthvalue",     "float",  "Depth" },
    { "Depthtolerance", "float",  "Depth" },
    { "Depthrange",     "float",  "Depth" },
    { "Masktop",        "TOP",    "Mask"  },
    { "Maskthreshold",  "float",  "Mask"  },
    { "Confine",        "toggle", "Mask"  },
    { "Drivertop",      "TOP",    "Driver" },
    { "Drivermix",      "float",  "Driver" },
    { "Effectop",       "menu",   "Effect" },
    { "Effectamount",   "float",  "Effect" },
    { "Effecttint",     "rgb",    "Effect" },
    { "Compop",         "menu",   "Composite" },
    { "Compmix",        "float",  "Composite" },
};
const int kNumExpected = (int)(sizeof(kExpected) / sizeof(kExpected[0]));

}

int main()
{
    printf("setupParameters() in a Release (NDEBUG) build\n\n");

    PixelStretchTOP  top(nullptr, nullptr);
    RecordingManager mgr;
    top.setupParameters(&mgr, nullptr);

    check(!mgr.pars.empty(), "setupParameters appended at least one parameter");
    if (mgr.pars.empty())
    {
        printf("\nNOTHING WAS APPENDED. An append is being swallowed by the build -- check that\n"
               "no append*() call sits inside an assert(), which NDEBUG removes entirely.\n");
        return 1;
    }

    char buf[160];
    snprintf(buf, sizeof(buf), "appended exactly %d parameters (got %d)",
             kNumExpected, (int)mgr.pars.size());
    check((int)mgr.pars.size() == kNumExpected, buf);

    const int n = (int)mgr.pars.size() < kNumExpected ? (int)mgr.pars.size() : kNumExpected;
    bool namesOk = true, kindsOk = true, pagesOk = true;
    for (int i = 0; i < n; ++i)
    {
        if (mgr.pars[i].name != kExpected[i].name)
        {
            printf("       #%-2d name: expected %-15s got %s\n", i, kExpected[i].name,
                   mgr.pars[i].name.c_str());
            namesOk = false;
        }
        if (mgr.pars[i].kind != kExpected[i].kind)
        {
            printf("       #%-2d %-15s kind: expected %-8s got %s\n", i, kExpected[i].name,
                   kExpected[i].kind, mgr.pars[i].kind.c_str());
            kindsOk = false;
        }
        if (mgr.pars[i].page != kExpected[i].page)
        {
            printf("       #%-2d %-15s page: expected %-8s got %s\n", i, kExpected[i].name,
                   kExpected[i].page, mgr.pars[i].page.c_str());
            pagesOk = false;
        }
    }
    check(namesOk, "every parameter name matches, in order");
    check(kindsOk, "every parameter has the right type");
    check(pagesOk, "every parameter is on the right page");

    bool depthFirst = false, maskFirst = false;
    for (const auto& p : mgr.pars)
    {
        if (p.page == "Depth" && !depthFirst) depthFirst = (p.name == "Depthtop" && p.kind == "TOP");
        if (p.page == "Mask"  && !maskFirst)  maskFirst  = (p.name == "Masktop"  && p.kind == "TOP");
        if (depthFirst && maskFirst) break;
    }
    check(depthFirst, "Depth page leads with the Depth TOP reference");
    check(maskFirst,  "Mask page leads with the Mask TOP reference");

    // entries themselves the assertion.
    bool menusOk = true;
    for (const auto& p : mgr.pars)
    {
        if (p.kind != "menu") continue;
        if (p.menu.empty()) { printf("       %s: menu with no entries\n", p.name.c_str()); menusOk = false; }
        for (const auto& e : p.menu)
            if (e.empty() || e == "<null>")
            { printf("       %s: empty/null menu entry\n", p.name.c_str()); menusOk = false; }
    }
    check(menusOk, "every menu has non-empty entries");

    struct { const char* name; int n; } kMenuSizes[] = {
        { "Axis", layout::kNumDirections }, { "Domelines", layout::kNumDomeLines }, { "Order", 2 }, { "Threshcrit", 8 },
        { "Depthcompare", 5 }, { "Depthchannel", 8 }, { "Depthunits", 3 },
        { "Compop", comp::kNumOps }, { "Effectop", pixelstretch::kNumEffects },
    };
    bool sizesOk = true;
    for (const auto& want : kMenuSizes)
    {
        bool found = false;
        for (const auto& p : mgr.pars)
            if (p.name == want.name)
            {
                found = true;
                if (p.size != want.n)
                {
                    printf("       %s: expected %d menu entries, got %d\n", want.name, want.n, p.size);
                    sizesOk = false;
                }
            }
        if (!found) { printf("       %s: not appended at all\n", want.name); sizesOk = false; }
    }
    check(sizesOk, "every menu has the expected number of entries");

    bool rangeOk = false;
    for (const auto& p : mgr.pars)
        if (p.name == "Depthrange") rangeOk = (p.size == 2);
    check(rangeOk, "Depthrange is a 2-value float");

    printf("\n%s (%d failure%s)\n", failures ? "SETUPPARAMETERS IS BROKEN" : "SETUPPARAMETERS IS SOUND",
           failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
