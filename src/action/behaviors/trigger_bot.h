#pragma once

#include "action/behaviors/behavior.h"
#include "core/timing.h"
#include <cstdint>

namespace sd {

class TriggerBot : public Behavior {
public:
    struct Config {
        uint16_t activation_key       = 0x06;  // VK_XBUTTON2 (mouse 5)
        float    fire_delay_ms        = 50.0f;
        float    fire_jitter_ms       = 20.0f;
        float    click_duration_ms    = 40.0f;
        float    click_jitter_ms      = 15.0f;
        float    confidence_threshold = 0.40f;
    };

    void init(const Config& config) { config_ = config; }

    ActionIntent update(const WorldSnapshot& snapshot) override;

private:
    Config  config_;
    bool    targeting_        = false;
    int64_t target_start_qpc_ = 0;
    float   target_delay_ms_  = 0;
};

} // namespace sd
