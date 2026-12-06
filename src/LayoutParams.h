#ifndef LAYOUT_PARAMS_H
#define LAYOUT_PARAMS_H

// The Direction menu and the Lines page, shared by Pixel Sort and Pixel Stretch.

#include "Layout.h"
#include "CPlusPlus_Common.h"
#include "TOP_CPlusPlusBase.h"

#include <algorithm>
#include <cassert>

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
        np.label = "Center / Zenith";
        np.page  = page;
        np.help  = "Centre of Radial, Circular and Spiral lines, and the zenith (fisheye centre) "
                   "for Dome. 0-1 across the image.";
        np.defaultValues[0] = 0.5; np.defaultValues[1] = 0.5;
        for (int i = 0; i < 2; ++i) { np.minSliders[i] = 0.0; np.maxSliders[i] = 1.0; }
        appendOk(manager->appendXY(np));
    }
    {
        OP_NumericParameter np("Linestart");
        np.label = "Start Angle";
        np.page  = page;
        np.help  = "Where each loop starts and ends (its seam), in degrees. Radial: where the rays "
                   "are split. Circular, Spiral and Dome: where every line begins.";
        np.defaultValues[0] = 0.0;
        np.minSliders[0] = 0.0; np.maxSliders[0] = 360.0;
        appendOk(manager->appendFloat(np));
    }
    {
        OP_NumericParameter np("Linewidth");
        np.label = "Line Width";
        np.page  = page;
        np.help  = "Pixels per line. 1 keeps every line one pixel wide; wider lines gather "
                   "neighbouring pixels into the same line for a chunkier look.";
        np.defaultValues[0] = 1.0;
        np.minValues[0] = 0.5; np.clampMins[0] = true;
        np.minSliders[0] = 1.0; np.maxSliders[0] = 32.0;
        appendOk(manager->appendFloat(np));
    }
    {
        OP_NumericParameter np("Spiralpitch");
        np.label = "Spiral Pitch";
        np.page  = page;
        np.help  = "Spiral: pixels outward per full turn. Negative turns the other way.";
        np.defaultValues[0] = 48.0;
        np.minSliders[0] = -256.0; np.maxSliders[0] = 256.0;
        appendOk(manager->appendFloat(np));
    }
    {
        OP_NumericParameter np("Domeradius");
        np.label = "Dome Radius";
        np.page  = page;
        np.help  = "Dome: radius of the fisheye circle. 1 touches the shorter image edge. "
                   "Pixels outside the circle are left as they are.";
        np.defaultValues[0] = 1.0;
        np.minValues[0] = 0.01; np.clampMins[0] = true;
        np.minSliders[0] = 0.0; np.maxSliders[0] = 2.0;
        appendOk(manager->appendFloat(np));
    }
    {
        OP_NumericParameter np("Domefov");
        np.label = "Dome FOV";
        np.page  = page;
        np.help  = "Dome: degrees the fisheye circle covers (equidistant fisheye). 180 is a "
                   "hemisphere; 210 reaches 15 degrees below the horizon.";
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
                   "the pole to its opposite. With the pole at the zenith they look like Circular "
                   "and Radial; tilt it 90 degrees and the rings loop front, over the top, back "
                   "and under the floor.";
        appendOk(manager->appendMenu(sp, kNumDomeLines, kDomeLineNames, kDomeLineLabels));
    }
    {
        OP_NumericParameter np("Poletilt");
        np.label = "Pole Tilt";
        np.page  = page;
        np.help  = "Dome: degrees the pole leans away from the zenith. 0 = zenith, 90 = on the "
                   "horizon, 180 = straight down.";
        np.defaultValues[0] = 0.0;
        np.minSliders[0] = 0.0; np.maxSliders[0] = 180.0;
        appendOk(manager->appendFloat(np));
    }
    {
        OP_NumericParameter np("Poledir");
        np.label = "Pole Direction";
        np.page  = page;
        np.help  = "Dome: which way the pole leans, in degrees around the image (0 = right, "
                   "90 = up).";
        np.defaultValues[0] = 0.0;
        np.minSliders[0] = 0.0; np.maxSliders[0] = 360.0;
        appendOk(manager->appendFloat(np));
    }
}

// Greys out what the chosen direction does not use. Call from setParameterEnableStates(),
// the SDK's replacement for enablePar().
inline void setEnableStates(const OP_Inputs* inputs, OP_ParEnableState* state)
{
    const auto dir = (Direction)std::clamp(inputs->getParInt("Axis"), 0, kNumDirections - 1);
    const bool tabled = dir != Direction::Horizontal && dir != Direction::Vertical;
    const bool round  = dir == Direction::Radial || dir == Direction::Circular
                     || dir == Direction::Spiral || dir == Direction::Dome;
    const bool dome   = dir == Direction::Dome;
    state->setEnableState("Lineangle",   dir == Direction::Angle);
    state->setEnableState("Linecenter",  round);
    state->setEnableState("Linestart",   round);
    state->setEnableState("Linewidth",   tabled);
    state->setEnableState("Spiralpitch", dir == Direction::Spiral);
    state->setEnableState("Domeradius",  dome);
    state->setEnableState("Domefov",     dome);
    state->setEnableState("Domelines",   dome);
    state->setEnableState("Poletilt",    dome);
    state->setEnableState("Poledir",     dome);
}

// The Depth page, shared by both nodes: Off 0, Less 1, Greater 2, Equal 3, Range 4.
inline void setDepthEnableStates(const OP_Inputs* inputs, OP_ParEnableState* state)
{
    const int  cmp = std::clamp(inputs->getParInt("Depthcompare"), 0, 4);
    const bool on  = cmp != 0;
    state->setEnableState("Depthchannel",   on);
    state->setEnableState("Depthunits",     on);
    state->setEnableState("Depthrawrange",  on && inputs->getParInt("Depthunits") == 2);
    state->setEnableState("Depthinvert",    on);
    state->setEnableState("Depthvalue",     cmp >= 1 && cmp <= 3);
    state->setEnableState("Depthtolerance", cmp == 3);
    state->setEnableState("Depthrange",     cmp == 4);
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
    g.spacing   = std::max(0.5f, (float)inputs->getParDouble("Linewidth"));
    g.pitch     = (float)inputs->getParDouble("Spiralpitch");
    g.radius    = std::max(0.01f, (float)inputs->getParDouble("Domeradius"));
    g.fov       = std::clamp((float)inputs->getParDouble("Domefov"), 1.0f, 360.0f);
    g.domeLines = (DomeLines)std::clamp(inputs->getParInt("Domelines"), 0, kNumDomeLines - 1);
    g.tilt      = (float)inputs->getParDouble("Poletilt");
    g.tiltDir   = (float)inputs->getParDouble("Poledir");

    // Fields a direction ignores are zeroed, so changing them never rebuilds the table.
    const bool round = g.dir == Direction::Radial || g.dir == Direction::Circular
                    || g.dir == Direction::Spiral || g.dir == Direction::Dome;
    if (g.dir != Direction::Angle)  g.angle = 0.0f;
    if (!round)                     { g.cx = g.cy = 0.0f; g.start = 0.0f; }
    if (g.dir != Direction::Spiral) g.pitch = 0.0f;
    if (g.dir != Direction::Dome)
    {
        g.radius = g.fov = g.tilt = g.tiltDir = 0.0f;
        g.domeLines = DomeLines::Rings;
    }
    if (!g.tabled()) g.spacing = 0.0f;
    return g;
}

} // namespace layout

#endif
