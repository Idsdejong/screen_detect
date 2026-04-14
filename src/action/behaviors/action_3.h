#pragma once

#include "action/behaviors/behavior.h"
#include <atomic>
#include <cstdint>

namespace sd {

class ActionThree : public Behavior {
public:
    static constexpr int MAX_CLASSES = 8;

    struct Config {
        uint16_t activation_key        = 0x06;   // VK_XBUTTON2
        float    sensitivity           = 1.0f;
        float    zoom_sensitivity      = 1.0f;
        float    fov                   = 90.0f;  // default/base FOV
        float    actual_fov            = 85.0f;  // actual vertical FOV
        float    scoped_fov            = 10.0f;  // weapon scoped FOV
        float    yaw                   = 0.022f; // m_yaw
        float    pitch                 = 0.022f; // m_pitch
        int      monitor_width         = 2560;
        int      monitor_height        = 1440;
        bool     is_scoped             = false;
        float    confidence_threshold  = 0.40f;
        bool     do_click              = true;
        float    click_delay_ms        = 0.0f;  // delay between flick and click

        // Prediction
        float    extra_prediction_ms   = 0.0f;  // initial/manual lookahead offset
        float    max_prediction_ms     = 50.0f; // safety clamp
        float    calibration_ema_alpha = 0.15f; // feedback learning rate

        // Class targeting: ordered by preference (first = highest priority)
        int   target_priority[MAX_CLASSES] = {0};
        int   target_priority_count        = 1;
        // Per-class aim point Y (indexed by class_id, 0=top 1=bottom)
        float class_aim_point_y[MAX_CLASSES] = {0.35f, 0.5f};
        int   class_count                    = 2;
    };

    void init(const Config& config) {
        config_ = config;
        calibrated_offset_ms_ = config.extra_prediction_ms;
    }

    float calibratedOffsetMs() const { return calibrated_offset_ms_; }
    void setCalibrationOutput(std::atomic<float>* out) { calibration_out_ = out; }

    ActionIntent update(const WorldSnapshot& snapshot) override;

private:
    int selectTrackedTarget(const WorldSnapshot& snap, float crosshair_x, float crosshair_y, int class_filter) const;
    int selectDetectionTarget(const WorldSnapshot& snap, float crosshair_x, float crosshair_y, int class_filter) const;

    void processCalibrationFeedback(const WorldSnapshot& snapshot);

    Config  config_;
    bool    fired_         = false;  // prevents re-firing while key held
    bool    click_pending_ = false;  // move sent, waiting to click after delay
    int64_t move_qpc_      = 0;      // QPC timestamp when move was sent

    // Auto-calibration state
    float calibrated_offset_ms_ = 0.0f;

    struct PendingObservation {
        uint32_t track_id;
        float predicted_x, predicted_y;
        float vx, vy;
        bool active = false;
    };
    PendingObservation pending_obs_;
    std::atomic<float>* calibration_out_ = nullptr;
};

} // namespace sd
