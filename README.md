# Pixel Stretch TOP — real-time GPU pixel stretch for TouchDesigner (CUDA)

A custom TOP that propagates the last surviving pixel's color across the parts of each
scanline removed by a threshold, along rows, columns, angles, rays, rings or dome circles. The node allows for an optional fade-to-black and adjustable stretch length.

**Input:** one image. Depth and mask are optional and come from the **Depth TOP** and
**Mask TOP** parameters rather than from input connectors — on TouchDesigner 2025.33070,
asking a CUDA TOP for a second input hangs the application, and a referenced TOP is
acquired the same zero-copy way with none of that risk.
Depth and mask restrict *where* the stretch happens, and they behave differently. The depth
comparison (Less / Greater / Equal / Range) **always confines** — pixels outside the selected
slice are never touched and no smear crosses its edge. **Confine To Region** (on by default)
governs the *mask* only: on, the smear stops at the mask edge and the stretch and its fade
are sized to that span; off, it escapes and keeps filling, and wherever it does not reach the
original pixel stands. Depth values are not clamped to 0–1, so a 32-bit float depth map in
metres or disparity works: **Depth Units** on Auto measures its range on the GPU and
normalises it for free, or type the Raw Near / Far yourself.

**Directions.** Besides Horizontal and Vertical, lines can run at any **Angle**, as **Radial**
rays or **Circular** rings around a centre, or across a **Dome** (equidistant
fisheye, 180° by default and any FOV up to 360°). The fisheye circle is centred and touches
the shorter edge, like a dome master; outside it the result is transparent (alpha 0). In Dome
mode the lines are circles on the sphere around a pole, and **Center** places the pole: in the
middle (the zenith) the lines are rings or rays; moved out to where the view meets the horizon,
each ring loops from the front, over the top, to the back and under the floor, skipping the
part the fisheye doesn't see. Every line is one pixel wide. The non-row directions use a pixel-order table built
on the GPU only when the geometry changes, so a frame costs within about 10–40% of a plain row
pass. Animating the geometry rebuilds the table each frame: about 0.5–1 ms at 4K on an RTX
A6000, each line sorted in shared memory.

**Pixel formats.** Every format TouchDesigner can hand over is accepted: 8-bit and 16-bit fixed,
16-bit float and 32-bit float, in Mono, Mono+Alpha, Alpha, RG, RGBA and BGRA. The output keeps the
input's format. Float inputs are treated as float -- values below 0 and above 1 order correctly
instead of being flattened by a clamp -- and the work is sized to the format, so a 1-byte Mono8
frame moves a quarter of the bytes an RGBA8 frame does. The kernels are compiled per format, so
nothing about it is decided at runtime.

The two packed formats, RGB10A2Fixed and RGB11Float, are refused with a message: their channels sit
at bit offsets no CUDA channel descriptor can address, so reading them through a surface would
scramble the colour rather than convert it.


## Demo

https://github.com/user-attachments/assets/86fc6a35-1e2b-4fd0-95af-2d21d4f01ae9

## Why this one

- **No sort.** The effect is a single segmented inclusive scan over the frame — that's what
  keeps it cheap.
- **Allocate-once, zero-copy**, with built-in fade-to-black and stretch-length controls.

**Resolution:** no dimension or aspect-ratio limit — the stretch scales to whatever the GPU can hold. The only bound is the total pixel count (just under 2.15 billion) and available VRAM, which the node checks up front and reports rather than stalling on.

## Getting the node

The compiled plugin isn't distributed here — precompiled builds are available on **[Gumroad](https://louevoy.gumroad.com)**. To build it yourself, read on.

## Build it yourself

**Requirements:** TouchDesigner 2025.33230 or newer (built against the 2025.33500 SDK, `OP_CommonAPIVersion` 3 — will not load in 2025.33070 or older), CUDA Toolkit 12.8+, Visual Studio 2022/2026 (Desktop development with C++), CMake 3.24+, and an NVIDIA GPU (Turing / RTX 20 or newer).

The TD C++ SDK headers (`TOP_CPlusPlusBase.h`, `CPlusPlus_Common.h`) aren't in this repo — they ship with TouchDesigner at `<TD install>/Samples/CPlusPlus/CudaTOP`. Point `-DTD_SDK_DIR` there if your install isn't the default below.

Run from the **x64 Native Tools Command Prompt for VS** (a normal shell won't have `cl`/`nvcc` on `PATH`):

```bat
cmake -S . -B build -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Release ^
      -DTD_SDK_DIR="C:/Program Files/Derivative/TouchDesigner.2025.33500/Samples/CPlusPlus/CudaTOP"
cmake --build build
```

Copy the built `.dll` from `build\` to `%USERPROFILE%\Documents\Derivative\Plugins\` (or run `cmake --build build --target install_to_td`), restart TouchDesigner, and add the node via **OP Create → Custom → "Pixel Stretch"**.
