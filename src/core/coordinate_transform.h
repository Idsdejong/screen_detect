#pragma once

namespace sd {

// Maps model output coordinates to screen coordinates (see architecture.md section 10).
struct CoordinateTransform {
    float scale_x;   // detection_region_w / model_input_w
    float scale_y;   // detection_region_h / model_input_h
    float offset_x;  // detection_region_origin_x (screen pixels)
    float offset_y;  // detection_region_origin_y (screen pixels)

    void apply(float model_x, float model_y, float& screen_x, float& screen_y) const {
        screen_x = model_x * scale_x + offset_x;
        screen_y = model_y * scale_y + offset_y;
    }
};

} // namespace sd
