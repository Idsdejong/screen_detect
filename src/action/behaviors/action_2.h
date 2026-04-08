#pragma once

#include "action/behaviors/behavior.h"
#include <cstdint>

namespace sd {

class ActionTwo : public Behavior {
public:
    struct Config {
        uint16_t activation_key        = 0x06;   // VK_XBUTTON2
        float    sensitivity           = 1.0f;
        float    smoothing             = 0.15f;  // EMA alpha (lower = smoother)
        float    aim_point_y           = 0.25f;  // vertical fraction in bbox (0=top)
        float    max_delta_per_cycle   = 50.0f;
        float    min_distance          = 3.0f;   // deadzone px
        float    confidence_threshold  = 0.40f;
    };

    void init(const Config& config) { config_ = config; }

    ActionIntent update(const WorldSnapshot& snapshot) override;

private:
    // Returns index into tracked_objects (or detections if no tracker), -1 if none.
    int selectTrackedTarget(const WorldSnapshot& snap, float crosshair_x, float crosshair_y) const;
    int selectDetectionTarget(const WorldSnapshot& snap, float crosshair_x, float crosshair_y) const;

    Config config_;
    float  ema_dx_ = 0.0f;
    float  ema_dy_ = 0.0f;
};

} // namespace sd
