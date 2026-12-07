#ifndef LAYOUT_PARAMS_H
#define LAYOUT_PARAMS_H

// The Direction menu and the Lines page, shared by Pixel Sort and Pixel Stretch.

#include "Layout.h"
#include "CPlusPlus_Common.h"

#include <algorithm>
#include <cassert>
#include <cstdint>

namespace layout {

inline void appendOk(OP_ParAppendResult res)
{
    assert(res == OP_ParAppendResult::Success);
    (void)res;
}

// Keeps the name "Axis" so projects saved with Horizontal / Vertical still load.
inline void appendDirectionMenu(OP_ParameterManager* manager, const char* page, const char* label)
{
    OP_StringParameter sp("Axis");
    sp.label = label;
    sp.page  = page;
    sp.defaultValue = "Horizontal";
    sp.help  = "The lines the effect runs along. Horizontal and Vertical are the fastest; the "
               "others follow the Lines page and cost about the same once set up.";
    appendOk(manager->appendMenu(sp, kNumDirections, kDirNames, kDirLabels));
}

// The line controls sit on the node's main page, below everything else; the ones the chosen
// direction does not use are greyed out by setEnableStates().
inline void appendLinePars(OP_ParameterManager* manager, const char* page)
{
    {
        OP_NumericParameter np("Lineangle");
        np.label = "Angle";
        np.page  = page;
        np.help  = "Angle direction: degrees from horizontal, counter-clockwise.";
        np.defaultValues[0] = 45.0;
        np.minSliders[0] = -180.0; np.maxSliders[0] = 180.0;
        appendOk(manager->appendFloat(np));
    }
    {
        OP_NumericParameter np("Linecenter");
        np.label = "Center";
        np.page  = page;
        np.help  = "Centre of Radial and Circular lines, 0-1 across the image. Dome: where the "
                   "pole sits on the fisheye, the point the rings circle and the meridians leave "
                   "from. The middle is the zenith; the further out, the further the pole leans "
                   "over, reaching the edge of the view at the rim and going below it past the rim.";
        np.defaultValues[0] = 0.5; np.defaultValues[1] = 0.5;
        for (int i = 0; i < 2; ++i) { np.minSliders[i] = 0.0; np.maxSliders[i] = 1.0; }
        appendOk(manager->appendXY(np));
    }
    {
        OP_NumericParameter np("Linestart");
        np.label = "Start Angle";
        np.page  = page;
        np.help  = "Circular and Dome rings: where each ring starts and ends, in degrees. Sort "
                   "begins every ring here, so it moves where dark meets bright. Stretch carries "
                   "its smears across it, so it only shows where a depth or mask region cuts a "
                   "ring.";
        np.defaultValues[0] = 0.0;
        np.minSliders[0] = 0.0; np.maxSliders[0] = 360.0;
        appendOk(manager->appendFloat(np));
    }
    {
        OP_NumericParameter np("Domefov");
        np.label = "Dome FOV";
        np.page  = page;
        np.help  = "Dome: degrees the fisheye circle covers (equidistant fisheye). The circle "
                   "is centred and touches the shorter edge, like a dome master; outside it the "
                   "result is transparent. 180 is a hemisphere; 210 reaches 15 degrees below "
                   "the horizon.";
        np.defaultValues[0] = 180.0;
        np.minValues[0] = 1.0;  np.clampMins[0]  = true;
        np.maxValues[0] = 360.0; np.clampMaxes[0] = true;
        np.minSliders[0] = 90.0; np.maxSliders[0] = 360.0;
        appendOk(manager->appendFloat(np));
    }
    {
        OP_StringParameter sp("Domelines");
        sp.label = "Dome Lines";
        sp.page  = page;
        sp.defaultValue = kDomeLineNames[0];
        sp.help  = "Dome: Rings are circles on the sphere around the pole, Meridians run from "
                   "the pole to its opposite. With Center in the middle they look like Circular "
                   "and Radial; move Center out to where the view meets the horizon and the "
                   "rings loop front, over the top, back and under the floor.";
        appendOk(manager->appendMenu(sp, kNumDomeLines, kDomeLineNames, kDomeLineLabels));
    }
}

// Which parameters are live. Built every cook from numeric reads only, then applied with
// enablePar() only when it differs from what was applied last (see applyIfChanged).
struct EnableList
{
    static constexpr int kMax = 32;
    const char* name[kMax];
    bool        on[kMax];
    int         n = 0;

    void add(const char* parName, bool enabled)
    {
        assert(n < kMax);
        if (n < kMax) { name[n] = parName; on[n] = enabled; ++n; }
    }
    uint64_t mask() const
    {
        uint64_t m = (uint64_t)n << 40;
        for (int i = 0; i < n; ++i) if (on[i]) m |= 1ull << i;
        return m;
    }
};

// What the chosen direction uses. seamShows: whether a ring's start shows in the result.
// Sort begins every ring there; Stretch carries smears across it unless a region cuts the ring.
inline void lineEnables(const OP_Inputs* inputs, EnableList& e, bool seamShows = true)
{
    const auto dir = (Direction)std::clamp(inputs->getParInt("Axis"), 0, kNumDirections - 1);
    const bool round  = dir == Direction::Radial || dir == Direction::Circular
                     || dir == Direction::Dome;
    const bool dome   = dir == Direction::Dome;
    const bool rings  = dir == Direction::Circular
                     || (dome && inputs->getParInt("Domelines") == (int)DomeLines::Rings);
    // Rays and meridians are one pixel wide: a start angle would only shift their boundaries
    // by less than a pixel, so it is rings only.
    e.add("Lineangle",   dir == Direction::Angle);
    e.add("Linecenter",  round);
    e.add("Linestart",   rings && seamShows);
    e.add("Domefov",     dome);
    e.add("Domelines",   dome);
}

// The Depth page, shared by both nodes: Off 0, Less 1, Greater 2, Equal 3, Range 4.
inline void depthEnables(const OP_Inputs* inputs, EnableList& e)
{
    const int  cmp = std::clamp(inputs->getParInt("Depthcompare"), 0, 4);
    const bool on  = cmp != 0;
    e.add("Depthchannel",   on);
    e.add("Depthunits",     on);
    e.add("Depthrawrange",  on && inputs->getParInt("Depthunits") == 2);
    e.add("Depthinvert",    on);
    e.add("Depthvalue",     cmp >= 1 && cmp <= 3);
    e.add("Depthtolerance", cmp == 3);
    e.add("Depthrange",     cmp == 4);
}

// TouchDesigner 2025.33500 calls setParameterEnableStates() only while a node loads, so it
// cannot follow a menu change; enablePar() from execute() can. Every call is kept to cooks
// where something changed: an enablePar() landing while TouchDesigner undoes a full
// parameter reset has frozen it before (2026-08), and fewer calls mean fewer chances.
// The first cook applies everything, because TouchDesigner saves enable states in the .toe.
inline void applyIfChanged(const OP_Inputs* inputs, const EnableList& e,
                           uint64_t& applied, bool& haveApplied)
{
    const uint64_t m = e.mask();
    if (haveApplied && m == applied) return;
    for (int i = 0; i < e.n; ++i) inputs->enablePar(e.name[i], e.on[i]);
    applied     = m;
    haveApplied = true;
}

// width / height are filled in later from the input.
inline Geometry readGeometry(const OP_Inputs* inputs)
{
    Geometry g;
    g.dir       = (Direction)std::clamp(inputs->getParInt("Axis"), 0, kNumDirections - 1);
    g.angle     = (float)inputs->getParDouble("Lineangle");
    g.cx        = (float)inputs->getParDouble("Linecenter", 0);
    g.cy        = (float)inputs->getParDouble("Linecenter", 1);
    g.start     = (float)inputs->getParDouble("Linestart");
    g.spacing   = 1.0f;   // every line one pixel wide
    g.fov       = std::clamp((float)inputs->getParDouble("Domefov"), 1.0f, 360.0f);
    g.domeLines = (DomeLines)std::clamp(inputs->getParInt("Domelines"), 0, kNumDomeLines - 1);

    // Fields a direction ignores are zeroed, so changing them never rebuilds the table.
    const bool round = g.dir == Direction::Radial || g.dir == Direction::Circular
                    || g.dir == Direction::Dome;
    const bool rings = g.dir == Direction::Circular
                    || (g.dir == Direction::Dome && g.domeLines == DomeLines::Rings);
    if (g.dir != Direction::Angle)  g.angle = 0.0f;
    if (!round)                     { g.cx = g.cy = 0.0f; }
    if (!rings)                     g.start = 0.0f;   // greyed out there, see lineEnables
    if (g.dir != Direction::Dome)
    {
        g.fov = 0.0f;
        g.domeLines = DomeLines::Rings;
    }
    if (!g.tabled()) g.spacing = 0.0f;
    return g;
}

} // namespace layout

#endif
