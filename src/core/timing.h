#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <cstdint>

namespace sd {

// High-resolution QPC timer utilities.

inline int64_t qpcNow() {
    LARGE_INTEGER li;
    QueryPerformanceCounter(&li);
    return li.QuadPart;
}

inline int64_t qpcFrequency() {
    LARGE_INTEGER li;
    QueryPerformanceFrequency(&li);
    return li.QuadPart;
}

inline double qpcToMs(int64_t ticks) {
    static const double inv_freq = 1000.0 / static_cast<double>(qpcFrequency());
    return static_cast<double>(ticks) * inv_freq;
}

inline double qpcElapsedMs(int64_t start) {
    return qpcToMs(qpcNow() - start);
}

} // namespace sd
