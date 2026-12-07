// The bucket table build (count lines, drop pixels into them, sort each line) must give the
// same table, bit for bit, as the reference build (one radix sort over every pixel).
// Shared file: identical in Pixel Sort and Pixel Stretch.
#include "Layout.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace layout;

static const int32_t kCaps[8] = { 256, 512, 1024, 2048, 3072, 4096, 8192, 16384 };

struct Host
{
    Slots s;
    std::vector<uint32_t> xy, line, start;
    uint32_t cls[Table::kMaxClasses + 1] = {};
    bool ok = false;
};

static Host fetch(Table& t, const Geometry& g)
{
    Host h;
    const char* err = nullptr;
    if (t.update(g, 0, h.s, &err) != cudaSuccess) { cudaGetLastError(); return h; }
    cudaDeviceSynchronize();
    h.xy.resize(h.s.count); h.line.resize(h.s.count); h.start.resize(h.s.lines + 1);
    cudaMemcpy(h.xy.data(),    h.s.xy,    h.xy.size() * 4,    cudaMemcpyDeviceToHost);
    cudaMemcpy(h.line.data(),  h.s.line,  h.line.size() * 4,  cudaMemcpyDeviceToHost);
    cudaMemcpy(h.start.data(), h.s.start, h.start.size() * 4, cudaMemcpyDeviceToHost);
    for (int c = 0; c <= 8; ++c) h.cls[c] = t.lengthClassCount(c);
    h.ok = cudaGetLastError() == cudaSuccess;
    return h;
}

static const char* differs(const Host& a, const Host& b)
{
    if (!a.ok || !b.ok) return "build failed";
    if (a.s.count != b.s.count) return "slot count";
    if (a.s.lines != b.s.lines) return "line count";
    if (a.s.maxLen != b.s.maxLen) return "longest line";
    if (memcmp(a.cls, b.cls, sizeof(a.cls))) return "length classes";
    if (a.xy != b.xy) return "slot order (xy)";
    if (a.line != b.line) return "slot lines";
    if (a.start != b.start) return "line starts";
    return nullptr;
}

static int failures = 0, comparisons = 0;

static void check(Table& fast, Table& ref, const Geometry& g, const char* what)
{
    const Host a = fetch(fast, g), b = fetch(ref, g);
    ++comparisons;
    if (!a.ok && !b.ok) return;   // both refuse (no pixel inside the dome): same answer
    if (const char* why = differs(a, b))
    {
        if (failures++ < 12)
        {
            printf("  FAIL %s %dx%d: %s (count %d/%d lines %d/%d longest %d/%d)\n", what, g.width,
                   g.height, why, a.s.count, b.s.count, a.s.lines, b.s.lines, a.s.maxLen, b.s.maxLen);
            if (getenv("LB_DETAIL") && a.ok && b.ok && a.s.lines == b.s.lines)
            {
                int shown = 0;
                for (int l = 0; l < a.s.lines && shown < 6; ++l)
                    if (a.start[l + 1] - a.start[l] != b.start[l + 1] - b.start[l] || a.start[l] != b.start[l])
                    {
                        printf("       line %d: fast start %u len %u, ref start %u len %u\n", l, a.start[l],
                               a.start[l + 1] - a.start[l], b.start[l], b.start[l + 1] - b.start[l]);
                        ++shown;
                    }
            }
        }
    }
}

int main()
{
    Table fast, ref;
    fast.setLengthClasses(kCaps, 8); ref.setLengthClasses(kCaps, 8);
    ref.useReferenceBuild(true);

    const int sizes[][2] = { { 257, 131 }, { 640, 360 }, { 1, 77 }, { 77, 1 }, { 1920, 1080 } };
    int before = 0;

    // 1. Every direction over a spread of settings.
    for (auto& sz : sizes)
    {
        Geometry base; base.width = sz[0]; base.height = sz[1];
        before = failures;
        for (float sp : { 1.0f, 2.5f, 7.0f })
        {
            for (float a : { 0.0f, 1.0f, 30.0f, 45.0f, 89.9f, 90.0f, 135.0f, 180.0f, 217.3f, -60.0f, 359.0f })
            { Geometry g = base; g.dir = Direction::Angle; g.angle = a; g.spacing = sp; check(fast, ref, g, "Angle"); }
            for (auto c : { std::pair<float,float>{ 0.5f, 0.5f }, { 0.0f, 0.0f }, { 1.3f, -0.2f }, { 0.31f, 0.77f } })
                for (float st : { 0.0f, 33.0f })
                {
                    Geometry g = base; g.cx = c.first; g.cy = c.second; g.start = st; g.spacing = sp;
                    g.dir = Direction::Radial;   check(fast, ref, g, "Radial");
                    g.dir = Direction::Circular; check(fast, ref, g, "Circular");
                }
            for (DomeLines dl : { DomeLines::Rings, DomeLines::Meridians })
                for (float fov : { 90.0f, 180.0f, 210.0f, 360.0f })
                    for (auto pole : { std::pair<float,float>{ 0.5f, 0.5f }, { 0.62f, 0.41f },
                                       { 0.95f, 0.5f }, { 1.4f, -0.3f } })
                    {
                        Geometry g = base; g.dir = Direction::Dome; g.domeLines = dl; g.fov = fov;
                        g.cx = pole.first; g.cy = pole.second; g.spacing = sp; g.start = 10.0f;
                        check(fast, ref, g, "Dome");
                    }
        }
        printf("  %-4s %dx%d: every direction\n", failures == before ? "PASS" : "FAIL", sz[0], sz[1]);
    }

    // 2. 4K, where lines are long and positions crowd.
    before = failures;
    {
        Geometry g; g.width = 3840; g.height = 2160;
        g.dir = Direction::Angle;    g.angle = 33.0f;              check(fast, ref, g, "4K Angle");
        g.dir = Direction::Angle;    g.angle = 0.0f;               check(fast, ref, g, "4K Angle 0");
        g.dir = Direction::Radial;   g.cx = 0.3f;                  check(fast, ref, g, "4K Radial");
        g.dir = Direction::Circular;                               check(fast, ref, g, "4K Circular");
        g.dir = Direction::Dome;     g.fov = 210.0f; g.cx = 0.5f;  check(fast, ref, g, "4K Dome");
        g.domeLines = DomeLines::Meridians; g.fov = 3.0f;          check(fast, ref, g, "4K Dome narrow meridians");
    }
    printf("  %-4s 3840x2160: long lines, many meridians\n", failures == before ? "PASS" : "FAIL");

    // 2b. Lines longer than any per-line tier: the build hands over to the reference sort.
    before = failures;
    {
        Geometry g; g.width = 20000; g.height = 40; g.dir = Direction::Angle; g.angle = 0.0f;
        check(fast, ref, g, "rows of 20000");
        g.angle = 0.3f; check(fast, ref, g, "near-rows of 20000");
        g.width = 7680; g.height = 4320; g.dir = Direction::Circular; g.cx = 0.0f; g.cy = 0.0f;
        check(fast, ref, g, "8K quarter rings");
        g.dir = Direction::Dome; g.cx = 0.7f; g.cy = 0.5f; g.fov = 360.0f;
        check(fast, ref, g, "8K dome");
    }
    printf("  %-4s longer than every tier (reference hand-over)\n", failures == before ? "PASS" : "FAIL");

    // 2c. Dome: Center places the pole, so the innermost ring sits on the Center point, and
    //     the fisheye circle stays centred whatever Center is.
    before = failures;
    {
        const float poles[][2] = { { 0.5f, 0.5f }, { 0.7f, 0.4f }, { 0.25f, 0.8f }, { 0.8f, 0.5f } };   // inside the circle (radius 300 of 900x600)
        for (auto& pl : poles)
            for (float fov : { 180.0f, 210.0f })
            {
                Geometry g; g.width = 900; g.height = 600; g.dir = Direction::Dome; g.fov = fov;
                g.cx = pl[0]; g.cy = pl[1];
                const Host h = fetch(fast, g);
                ++comparisons;
                if (!h.ok) { ++failures; printf("  FAIL dome pole %.2f,%.2f: build failed\n", pl[0], pl[1]); continue; }
                double sx = 0, sy = 0;
                const uint32_t b = h.start[0], e = h.start[1];
                for (uint32_t k = b; k < e; ++k) { sx += (h.xy[k] & 0xffff) + 0.5; sy += (h.xy[k] >> 16) + 0.5; }
                const double mx = sx / (e - b), my = sy / (e - b);
                const double ex = pl[0] * g.width, ey = pl[1] * g.height;
                const bool onCenter = fabs(mx - ex) < 2.0 && fabs(my - ey) < 2.0;
                // The circle: centred, radius 300 (half the shorter side) -> pi * 300^2 pixels.
                const bool circle = fabs((double)h.s.count - 3.14159265 * 300.0 * 300.0) < 3000.0;
                if (!onCenter || !circle)
                {
                    ++failures;
                    printf("  FAIL dome pole %.2f,%.2f fov %.0f: first ring at %.1f,%.1f (want %.1f,%.1f), %d slots\n",
                           pl[0], pl[1], fov, mx, my, ex, ey, h.s.count);
                }
            }
    }
    printf("  %-4s dome: first ring on Center, circle fixed to the frame\n", failures == before ? "PASS" : "FAIL");

    // 3. Animated: one table rebuilt every frame (buffers reused), then held still past the
    //    point where its scratch is freed, then moved again.
    before = failures;
    {
        Geometry g; g.width = 1280; g.height = 720; g.dir = Direction::Angle;
        for (int f = 0; f < 40; ++f)
        {
            g.angle += 7.3f; g.start += 11.0f; g.cx += 0.01f;
            g.dir = (f % 4 == 0) ? Direction::Angle : (f % 4 == 1) ? Direction::Circular
                  : (f % 4 == 2) ? Direction::Dome : Direction::Radial;
            check(fast, ref, g, "animated");
        }
        Slots s; const char* err = nullptr;
        for (int f = 0; f < Table::kKeepScratchFrames + 2; ++f) fast.update(g, 0, s, &err);
        g.angle += 1.0f; g.dir = Direction::Angle;
        check(fast, ref, g, "after holding still");
        g.width = 2000; g.height = 1000; check(fast, ref, g, "resized");
    }
    printf("  %-4s animated: rebuilt every frame, held still, resized\n", failures == before ? "PASS" : "FAIL");

    printf("\n%s (%d failures, %d comparisons)\n", failures ? "TABLE BUILD FAILED" : "TABLE BUILD IS SOUND",
           failures, comparisons);
    return failures ? 1 : 0;
}
