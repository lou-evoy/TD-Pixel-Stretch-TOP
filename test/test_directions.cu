// Directions: every line stretches its survivors exactly like a row would, Angle 0 / 90
// match Horizontal / Vertical, and a dome's outside comes out transparent.

#include "PixelStretchCUDA.h"
#include "PixelIO.h"
#include "Layout.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <vector>
#include <random>

using namespace pixelstretch;

static const int W = 150, H = 101;
static int failures = 0;

static void check(bool ok, const char* what)
{
    printf("  %-4s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++failures;
}

struct Img
{
    cudaArray_t arr = nullptr;
    cudaSurfaceObject_t s = 0;
    void make()
    {
        cudaChannelFormatDesc cd = cudaCreateChannelDesc<uchar4>();
        cudaMallocArray(&arr, &cd, W, H, cudaArraySurfaceLoadStore);
        cudaResourceDesc rd; memset(&rd, 0, sizeof(rd));
        rd.resType = cudaResourceTypeArray; rd.res.array.array = arr;
        cudaCreateSurfaceObject(&s, &rd);
    }
};

int main()
{
    // Alpha is the criterion: 255 survives, 0 does not, so the host reference is exact.
    std::vector<uchar4> in((size_t)W * H);
    { std::mt19937 rng(5);
      for (auto& c : in)
          c = make_uchar4(rng() & 255, rng() & 255, rng() & 255, (rng() % 9 == 0) ? 255 : 0); }

    Img a, b; a.make(); b.make();
    cudaMemcpy2DToArray(a.arr, 0, 0, in.data(), W * 4, W * 4, H, cudaMemcpyHostToDevice);

    PixelStretcher st;
    std::vector<uchar4> out((size_t)W * H);

    auto run = [&](const layout::Geometry& g, Order o, Effect fx = Effect::Off) {
        Params p;
        p.width = W; p.height = H;
        p.fmt = { pixio::Prec::U8, pixio::Sem::RGBA, 4, 4 };
        p.criterion = Channel::Alpha;
        p.threshold = 0.5f;
        p.stretchLength = 1.0f;
        p.fade = false;
        p.order = o;
        p.geom = g;
        p.effect = fx;
        const char* err = nullptr;
        st.process(a.s, b.s, p, 0, &err);
        cudaDeviceSynchronize();
        if (err) printf("       process: %s\n", err);
        cudaMemcpy2DFromArray(out.data(), W * 4, b.arr, 0, 0, W * 4, H, cudaMemcpyDeviceToHost);
        return err == nullptr;
    };
    auto same = [&](const std::vector<uchar4>& x, const std::vector<uchar4>& y) {
        return memcmp(x.data(), y.data(), x.size() * 4) == 0;
    };

    printf("Stretch directions, 8-bit RGBA, %dx%d\n\n", W, H);

    for (Order o : { Order::Ascending, Order::Descending })
    {
        const char* on = (o == Order::Ascending) ? "ascending" : "descending";
        layout::Geometry gh; gh.dir = layout::Direction::Horizontal;
        layout::Geometry gv; gv.dir = layout::Direction::Vertical;
        run(gh, o); const auto outH = out;
        run(gv, o); const auto outV = out;
        layout::Geometry ga; ga.dir = layout::Direction::Angle;
        char buf[96];
        ga.angle = 0.0f;  run(ga, o);
        snprintf(buf, sizeof(buf), "Angle 0 gives exactly the Horizontal result (%s)", on);
        check(same(out, outH), buf);
        ga.angle = 90.0f; run(ga, o);
        snprintf(buf, sizeof(buf), "Angle 90 gives exactly the Vertical result (%s)", on);
        check(same(out, outV), buf);
    }

    struct Case { const char* name; layout::Geometry g; };
    std::vector<Case> cases;
    { layout::Geometry g; g.dir = layout::Direction::Angle;    g.angle = 33;  cases.push_back({ "Angle 33", g }); }
    { layout::Geometry g; g.dir = layout::Direction::Radial;                  cases.push_back({ "Radial", g }); }
    { layout::Geometry g; g.dir = layout::Direction::Circular; g.start = 45;  cases.push_back({ "Circular", g }); }
    { layout::Geometry g; g.dir = layout::Direction::Dome;     g.cx = 0.67f; g.start = 100; cases.push_back({ "Dome rings, pole moved", g }); }
    { layout::Geometry g; g.dir = layout::Direction::Dome;     g.fov = 210; g.cx = 0.93f; cases.push_back({ "Dome 210, pole near the rim", g }); }
    { layout::Geometry g; g.dir = layout::Direction::Dome;     g.domeLines = layout::DomeLines::Meridians; cases.push_back({ "Dome meridians", g }); }

    for (auto& c : cases)
    {
        printf("\n%s\n", c.name);
        c.g.width = W; c.g.height = H;

        layout::Table tab;
        layout::Slots s;
        const char* err = nullptr;
        if (tab.update(c.g, 0, s, &err) != cudaSuccess) { check(false, "table builds"); continue; }
        std::vector<uint32_t> xy(s.count), start(s.lines + 1);
        cudaMemcpy(xy.data(),    s.xy,    s.count * 4,       cudaMemcpyDeviceToHost);
        cudaMemcpy(start.data(), s.start, (s.lines + 1) * 4, cudaMemcpyDeviceToHost);
        printf("       %d slots, %d lines, longest %d\n", s.count, s.lines, s.maxLen);

        for (Order o : { Order::Ascending, Order::Descending })
        {
            if (!run(c.g, o)) { check(false, "process succeeds"); continue; }

            // Outside the dome: transparent (all zero). Inside, every pixel is a slot below.
            std::vector<uchar4> want(in.size(), make_uchar4(0, 0, 0, 0));
            for (int m = 0; m < s.lines; ++m)
            {
                const int b0 = (int)start[m], e0 = (int)start[m + 1];
                const int step = (o == Order::Ascending) ? 1 : -1;
                int k = (o == Order::Ascending) ? b0 : e0 - 1;
                bool have = false; uchar4 col = make_uchar4(0, 0, 0, 0);
                if (s.closed)   // a loop starts with the survivor just before it, round the seam
                    for (int j = (o == Order::Ascending) ? e0 - 1 : b0; j >= b0 && j < e0; j -= step)
                    {
                        const size_t i = (size_t)(xy[j] >> 16) * W + (xy[j] & 0xffff);
                        if (in[i].w == 255) { have = true; col = in[i]; break; }
                    }
                for (; k >= b0 && k < e0; k += step)
                {
                    const size_t i = (size_t)(xy[k] >> 16) * W + (xy[k] & 0xffff);
                    if (in[i].w == 255) { have = true; col = in[i]; }
                    want[i] = have ? col : make_uchar4(0, 0, 0, 0);
                }
            }
            char buf[96];
            snprintf(buf, sizeof(buf), "matches the per-line reference (%s)",
                     o == Order::Ascending ? "ascending" : "descending");
            check(same(out, want), buf);
        }
    }

    printf("\nStart Angle on loops\n");
    for (layout::Geometry g : { [] { layout::Geometry g; g.dir = layout::Direction::Circular; return g; }(),
                                [] { layout::Geometry g; g.dir = layout::Direction::Dome; g.cx = 0.67f; return g; }() })
    {
        g.width = W; g.height = H;
        for (bool fade : { false, true })
        {
            auto runS = [&](float start) {
                layout::Geometry h = g; h.start = start;
                Params p;
                p.width = W; p.height = H;
                p.fmt = { pixio::Prec::U8, pixio::Sem::RGBA, 4, 4 };
                p.criterion = Channel::Alpha; p.threshold = 0.5f;
                p.stretchLength = fade ? 0.6f : 1.0f; p.fade = fade; p.fadeAmount = 1.0f;
                p.order = Order::Ascending; p.geom = h;
                const char* err = nullptr;
                st.process(a.s, b.s, p, 0, &err);
                cudaDeviceSynchronize();
                cudaMemcpy2DFromArray(out.data(), W * 4, b.arr, 0, 0, W * 4, H, cudaMemcpyDeviceToHost);
            };
            runS(0.0f);   const auto s0 = out;
            runS(137.0f); int diff = 0;
            for (size_t i = 0; i < out.size(); ++i) diff += memcmp(&out[i], &s0[i], 4) != 0;
            char buf[120];
            snprintf(buf, sizeof(buf), "%s%s: Start Angle 0 vs 137 differ at %d of %d pixels",
                     g.dir == layout::Direction::Circular ? "Circular" : "Dome rings",
                     fade ? ", length 0.6 + fade" : "", diff, (int)out.size());
            check(diff * 1000 < (int)out.size(), buf);   // the seam is gone; only ties in angle may swap
        }
    }

    printf("\nEffects\n");
    {
        layout::Geometry g; g.dir = layout::Direction::Horizontal;
        run(g, Order::Ascending); const auto plain = out;
        run(g, Order::Ascending, Effect::StreaksOnly);
        bool ok = true;
        const uchar4 z = make_uchar4(0, 0, 0, 0);
        for (size_t i = 0; i < out.size(); ++i)
        {
            const bool source = in[i].w == 255;
            if (source ? memcmp(&out[i], &z, 4) != 0
                       : memcmp(&out[i], &plain[i], 4) != 0) ok = false;
        }
        check(ok, "Streaks Only: sources transparent, smears unchanged");
        run(g, Order::Ascending, Effect::StreakMap);
        bool mapOk = true;
        for (int y = 0; y < H && mapOk; ++y)
        {
            int prev = -1;
            for (int x = 0; x < W; ++x)
            {
                const uchar4 o = out[(size_t)y * W + x], i0 = in[(size_t)y * W + x];
                const int bad0 = mapOk;
                if (o.w != 255 || o.x != o.y) { mapOk = false; }
                else if (i0.w == 255) { if (o.x != 255) mapOk = false; }
                else if (prev < 0) { if (o.x != 0) mapOk = false; }
                else if (o.x > prev) mapOk = false;
                if (bad0 && !mapOk) printf("       first miss at %d,%d: out %d %d %d %d, src a %d, prev %d\n", x, y, o.x, o.y, o.z, o.w, i0.w, prev);
                if (!mapOk) break;
                if (i0.w == 255) { if (o.x != 255) mapOk = false; prev = 255; continue; }
                if (prev < 0) { if (o.x != 0) mapOk = false; continue; }
                if (o.x > prev) mapOk = false;   // falls along the smear
                prev = o.x;
            }
        }
        check(mapOk, "Streak Map: white at each source, falling along its smear, black before any");
    }

    printf("\n%s (%d failures)\n", failures ? "DIRECTIONS FAILED" : "DIRECTIONS ARE SOUND", failures);
    return failures ? 1 : 0;
}
