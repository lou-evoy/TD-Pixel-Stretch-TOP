#ifndef LAYOUT_H
#define LAYOUT_H

// Line layouts shared by Pixel Sort and Pixel Stretch.
//
// Every effect works on "slots": the pixels of the image laid out line after line. Rows and
// columns are computed on the fly. Every other direction uses a table built once on the GPU
// and rebuilt only when the geometry changes, so a frame costs the same as with rows, plus
// one coordinate read per pixel.

#include <cstdint>
#include <cstring>
#include "cuda_runtime.h"

namespace layout {

enum class Direction : int32_t
{
    Horizontal = 0,
    Vertical,
    Angle,
    Radial,
    Circular,
    Dome,
};

inline constexpr int kNumDirections = 6;
inline const char* kDirNames[kNumDirections] = {
    "Horizontal", "Vertical", "Angle", "Radial", "Circular", "Dome"
};
inline const char* kDirLabels[kNumDirections] = {
    "Horizontal", "Vertical", "Angle", "Radial (Rays)", "Circular (Rings)", "Dome (Fisheye)"
};

enum class DomeLines : int32_t
{
    Rings     = 0,   // circles around the pole
    Meridians = 1,   // half great circles from the pole to its opposite
};

inline constexpr int kNumDomeLines = 2;
inline const char* kDomeLineNames[kNumDomeLines]  = { "Rings", "Meridians" };
inline const char* kDomeLineLabels[kNumDomeLines] = { "Rings Around Pole", "Meridians From Pole" };

// Everything that decides the table. All fields are 4 bytes, so memcmp is a safe compare.
struct Geometry
{
    Direction dir      = Direction::Horizontal;
    int32_t   width    = 0;
    int32_t   height   = 0;
    float     angle    = 0.0f;   // degrees, Angle
    float     cx       = 0.5f;   // centre / zenith, 0-1 across the image
    float     cy       = 0.5f;
    float     start    = 0.0f;   // degrees, where a loop starts (its seam)
    float     spacing  = 1.0f;   // line width in pixels
    float     radius   = 1.0f;   // Dome: 1 = half the shorter side
    float     fov      = 180.0f; // Dome: degrees across the fisheye circle
    DomeLines domeLines = DomeLines::Rings;
    float     tilt     = 0.0f;   // Dome: pole tilt from the zenith, degrees
    float     tiltDir  = 0.0f;   // Dome: direction the pole tilts toward, degrees

    bool tabled() const { return dir != Direction::Horizontal && dir != Direction::Vertical; }
    // Lines that are closed loops: their end meets their start at the Start Angle.
    bool loops()  const
    {
        return dir == Direction::Circular || (dir == Direction::Dome && domeLines == DomeLines::Rings);
    }
    bool same(const Geometry& o) const { return std::memcmp(this, &o, sizeof(*this)) == 0; }
};

// What the kernels see. With xy == nullptr the slots are plain rows or columns.
struct Slots
{
    const uint32_t* xy    = nullptr;   // slot -> x | y << 16
    const uint32_t* line  = nullptr;   // slot -> line
    const uint32_t* start = nullptr;   // line -> first slot; start[lines] == count
    int32_t W = 0, H = 0;
    int32_t count  = 0;                // slots to process (pixels outside a dome are not slots)
    int32_t lines  = 0;
    int32_t maxLen = 0;
    int32_t L      = 0;                // line length on the row / column path
    int32_t vertical = 0;
    int32_t closed   = 0;              // every line is a loop (Circular, Dome rings)

    bool tabled()  const { return xy != nullptr; }
    bool partial() const { return count < W * H; }

#ifdef __CUDACC__
    __device__ __forceinline__ void toXY(int k, int& x, int& y) const
    {
        if (xy)            { const uint32_t p = xy[k]; x = (int)(p & 0xffffu); y = (int)(p >> 16); }
        else if (!vertical){ y = k / W; x = k - y * W; }
        else               { x = k / H; y = k - x * H; }
    }
    __device__ __forceinline__ void linePos(int k, int& ln, int& pos) const
    {
        if (xy) { ln = (int)line[k]; pos = k - (int)start[ln]; }
        else    { ln = k / L;        pos = k - ln * L; }
    }
    __device__ __forceinline__ int lineFirst(int ln) const
    {
        return xy ? (int)start[ln] : ln * L;
    }
    __device__ __forceinline__ int lineLen(int ln) const
    {
        return xy ? (int)(start[ln + 1] - start[ln]) : L;
    }
#endif
};

// Rows and columns, no table.
inline Slots analyticSlots(int W, int H, bool vertical)
{
    Slots s;
    s.W = W; s.H = H;
    s.count    = W * H;
    s.vertical = vertical ? 1 : 0;
    s.L        = vertical ? H : W;
    s.lines    = vertical ? W : H;
    s.maxLen   = s.L;
    return s;
}

// Owns the table for one node. update() is cheap when nothing changed.
class Table
{
public:
    Table() = default;
    ~Table();
    Table(const Table&) = delete;
    Table& operator=(const Table&) = delete;

    // Fills out for g. Builds (and waits for the build) only when g differs from the last one.
    // While the geometry keeps changing (an animated angle, say) the build buffers are kept,
    // so a rebuild allocates nothing; once it has held still for kKeepScratchFrames updates
    // they are freed.
    static constexpr int kKeepScratchFrames = 30;
    cudaError_t update(const Geometry& g, cudaStream_t stream, Slots& out, const char** err);
    void release();
    // Changes every time the table is rebuilt, so users can cache what they derive from it.
    uint64_t version() const { return myVersion; }
    // Test hook: build with one device-wide radix sort over every pixel, the way 2.1 did.
    // Slower; must give the identical table.
    void useReferenceBuild(bool on) { if (on != myReference) { myReference = on; myValid = false; } }

    // Optional: count lines by length while building. Class c < n holds lengths up to
    // caps[c] (ascending); longer lines fall in class n. Read with lengthClassCount() after
    // update(). Free: the build already reads every line's length and waits for its counts.
    static constexpr int kMaxClasses = 9;
    void     setLengthClasses(const int32_t* caps, int n);
    uint32_t lengthClassCount(int c) const { return myClassCount[c]; }

private:
    void releaseScratch();
    cudaError_t ensureTemp(size_t bytes);

    Geometry  myGeom;
    bool      myValid = false;
    bool      myReference = false;
    int32_t   myStill = 0;              // updates in a row with the same geometry
    uint64_t  myVersion = 0;
    int32_t   myClassCaps[kMaxClasses] = {};
    int32_t   myClasses = 0;
    uint32_t  myClassCount[kMaxClasses + 1] = {};
    int64_t   myCap   = 0;              // pixels the table buffers hold
    uint32_t* myXY    = nullptr;
    uint32_t* myLine  = nullptr;
    uint32_t* myStart = nullptr;        // myCap + 1 entries
    Slots     mySlots;

    int64_t             myScratchCap = 0;
    unsigned long long* myKeys    = nullptr;
    unsigned long long* myKeysAlt = nullptr;
    uint32_t*           myVals    = nullptr;
    uint32_t*           myCounts  = nullptr;
    void*               myTemp    = nullptr;
    size_t              myTempBytes = 0;
    int64_t             myRawCap  = 0;      // raw line ids the per-line arrays hold
    uint32_t*           myHist    = nullptr; // raw line -> pixels
    uint32_t*           myCursor  = nullptr; // raw line -> next free slot while scattering
    unsigned long long* myScan    = nullptr; // raw line -> first slot | table line << 32
    int64_t             myTierCap = 0;
    uint32_t*           myTierList = nullptr; // raw lines to sort, by length tier
};

} // namespace layout

#endif
