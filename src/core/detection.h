#pragma once

#include <cstdint>

namespace sd {

struct Detection {
    float x1, y1, x2, y2;   // bounding box in screen coordinates
    float confidence;
    int   class_id;
};

} // namespace sd
