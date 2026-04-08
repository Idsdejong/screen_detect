#include "tracker/predictor.h"
#include "core/timing.h"

#include <algorithm>

namespace sd {

void Predictor::init(const Config& config) {
    config_ = config;
    history_.resize(config_.history_length);
    ring_head_    = 0;
    sample_count_ = 0;
    vx_ = 0; vy_ = 0;
    has_velocity_ = false;
}

void Predictor::addObservation(float cx, float cy, int64_t qpc,
                                float ego_dx, float ego_dy) {
    if (sample_count_ > 0) {
        // Previous sample
        int prev_idx = (ring_head_ - 1 + config_.history_length) % config_.history_length;
        const auto& prev = history_[prev_idx];

        float dt_ms = static_cast<float>(qpcToMs(qpc - prev.qpc));
        if (dt_ms > 0.1f) {  // guard against zero/tiny dt
            // Raw displacement
            float raw_dx = cx - prev.cx;
            float raw_dy = cy - prev.cy;

            // Subtract ego-motion (camera rotation from our mouse input)
            if (config_.mouse_sensitivity > 0.0f) {
                raw_dx -= ego_dx * config_.mouse_sensitivity;
                raw_dy -= ego_dy * config_.mouse_sensitivity;
            }

            // Instantaneous velocity (px/ms)
            float inst_vx = raw_dx / dt_ms;
            float inst_vy = raw_dy / dt_ms;

            // EMA update
            if (has_velocity_) {
                float a = config_.ema_alpha;
                vx_ = a * inst_vx + (1.0f - a) * vx_;
                vy_ = a * inst_vy + (1.0f - a) * vy_;
            } else {
                vx_ = inst_vx;
                vy_ = inst_vy;
                has_velocity_ = true;
            }
        }
    }

    // Write to ring buffer
    history_[ring_head_] = {cx, cy, qpc};
    ring_head_ = (ring_head_ + 1) % config_.history_length;
    if (sample_count_ < config_.history_length)
        sample_count_++;
}

void Predictor::predict(float lookahead_ms, float& pred_cx, float& pred_cy) const {
    float cx, cy;
    lastPosition(cx, cy);
    pred_cx = cx + vx_ * lookahead_ms;
    pred_cy = cy + vy_ * lookahead_ms;
}

void Predictor::lastPosition(float& cx, float& cy) const {
    if (sample_count_ == 0) {
        cx = 0; cy = 0;
        return;
    }
    int idx = (ring_head_ - 1 + config_.history_length) % config_.history_length;
    cx = history_[idx].cx;
    cy = history_[idx].cy;
}

} // namespace sd
