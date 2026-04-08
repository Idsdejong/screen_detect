#pragma once

#include <vector>
#include <cstdint>

namespace sd {

class Predictor {
public:
    struct Config {
        int   history_length    = 10;
        float ema_alpha         = 0.3f;   // higher = more weight to recent
        float mouse_sensitivity = 0.0f;   // px shift per unit of mouse delta; 0 = disabled
    };

    struct PositionSample {
        float   cx, cy;
        int64_t qpc;
    };

    void init(const Config& config);

    // Add new observation with ego-motion delta since last update (raw mouse units).
    void addObservation(float cx, float cy, int64_t qpc, float ego_dx, float ego_dy);

    // Get current velocity estimate (px/ms).
    void velocity(float& vx, float& vy) const { vx = vx_; vy = vy_; }

    // Predict future position at last_pos + velocity * lookahead_ms.
    void predict(float lookahead_ms, float& pred_cx, float& pred_cy) const;

    // Coast: no observation this frame; velocity persists.
    void coast() {}

    // Reset velocity (used after SETTLING re-association).
    void resetVelocity() { vx_ = 0; vy_ = 0; has_velocity_ = false; }

    // Latest observed position.
    void lastPosition(float& cx, float& cy) const;

    int sampleCount() const { return sample_count_; }

private:
    Config config_;

    std::vector<PositionSample> history_;
    int ring_head_    = 0;
    int sample_count_ = 0;

    float vx_ = 0.0f, vy_ = 0.0f;
    bool  has_velocity_ = false;
};

} // namespace sd
