/* Temporary diagnostic tracing. Compiled out entirely unless PS_TRACE is defined, so the
 * shipping DLL is untouched by it.
 *
 * Two files, because the two questions need different things:
 *
 *   <node>_events.log   APPEND. Every callback except the innards of a cook: plugin load,
 *                       construction, setupParameters (with the result of every single
 *                       append), getGeneralInfo, the info/error/warning callbacks, destruction.
 *                       These are rare, so a full history fits, and it shows what TouchDesigner
 *                       actually does when you reset the parameters and undo it.
 *
 *   <node>_cook.log     TRUNCATED at the start of every execute(). Steady cooking keeps
 *                       overwriting it, so if the application freezes the file holds the steps
 *                       of the cook that never finished -- the last line is where it stopped.
 *
 * Every line carries a sequence number, a millisecond timestamp and the THREAD ID. The thread
 * id is the point: if a freeze is two threads waiting on each other, the log shows the cook
 * thread and the UI thread interleaving and then stopping.
 */
#ifndef PS_TRACE_H
#define PS_TRACE_H

#ifdef PS_TRACE

#include <cstdio>
#include <cstdarg>
#include <cstring>
#include <windows.h>

namespace pstrace {

inline const char* dir()
{
    static char buf[MAX_PATH] = {};
    if (!buf[0])
    {
        const char* home = getenv("USERPROFILE");
        snprintf(buf, sizeof(buf), "%s\\Desktop", home ? home : "C:");
    }
    return buf;
}

inline long long nowMs()
{
    static LARGE_INTEGER freq = {};
    if (!freq.QuadPart) QueryPerformanceFrequency(&freq);
    LARGE_INTEGER t; QueryPerformanceCounter(&t);
    return (long long)(1000.0 * (double)t.QuadPart / (double)freq.QuadPart);
}

inline long nextSeq()
{
    static volatile long seq = 0;
    return InterlockedIncrement(&seq);
}

// Opened and closed per line, and flushed: if the process is killed mid-freeze the file on
// disk is still complete up to the last thing that happened.
inline void write(const char* file, bool truncate, const char* fmt, va_list ap)
{
    char path[MAX_PATH];
    snprintf(path, sizeof(path), "%s\\%s", dir(), file);
    FILE* f = fopen(path, truncate ? "w" : "a");
    if (!f) return;
    fprintf(f, "[%06ld %lld t%05lu] ", nextSeq(), nowMs(), GetCurrentThreadId());
    vfprintf(f, fmt, ap);
    fputc('\n', f);
    fflush(f);
    fclose(f);
}

inline void event(const char* fmt, ...)
{
    va_list ap; va_start(ap, fmt);
    write(PS_TRACE_NAME "_events.log", false, fmt, ap);
    va_end(ap);
}

inline void cookStart(const char* fmt, ...)
{
    va_list ap; va_start(ap, fmt);
    write(PS_TRACE_NAME "_cook.log", true, fmt, ap);
    va_end(ap);
}

inline void cook(const char* fmt, ...)
{
    va_list ap; va_start(ap, fmt);
    write(PS_TRACE_NAME "_cook.log", false, fmt, ap);
    va_end(ap);
}

} // namespace pstrace

#define TR_EVENT(...)      ::pstrace::event(__VA_ARGS__)
#define TR_COOK_START(...) ::pstrace::cookStart(__VA_ARGS__)
#define TR_COOK(...)       ::pstrace::cook(__VA_ARGS__)

#else   // PS_TRACE not defined: nothing at all

#define TR_EVENT(...)      ((void)0)
#define TR_COOK_START(...) ((void)0)
#define TR_COOK(...)       ((void)0)

#endif  // PS_TRACE
#endif  // PS_TRACE_H
