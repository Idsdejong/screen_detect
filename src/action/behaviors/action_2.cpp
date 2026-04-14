#include "action/behaviors/action_2.h"

#include <cmath>
#include <algorithm>

namespace sd {

ActionIntent ActionTwo::update(const WorldSnapshot& snapshot) {
    ActionIntent intent{};

    // Only active while activation key is held
    if (!snapshot.input.keys[config_.activation_key]) {
        ema_dx_ = 0;
        ema_dy_ = 0;
        return intent;
    }

    // Crosshair = center of detection region on screen
    float crosshair_x = static_cast<float>(snapshot.geometry.region_x + snapshot.geometry.region_w / 2);
    float crosshair_y = static_cast<float>(snapshot.geometry.region_y + snapshot.geometry.region_h / 2);

    // Target selection: prefer tracked objects (with prediction), fall back to raw detections
    float aim_x, aim_y;
    bool has_target = false;

    if (snapshot.tracked_count > 0) {
        int idx = selectTrackedTarget(snapshot, crosshair_x, crosshair_y);
        if (idx >= 0) {
            const auto& t = snapshot.tracked_objects[idx];
            // Horizontal: center of bbox + horizontal prediction offset
            aim_x = (t.x1 + t.x2) * 0.5f + (t.pred_cx - t.cx);
            // Vertical: configurable aim point within bbox + vertical prediction offset
            aim_y = t.y1 + (t.y2 - t.y1) * config_.aim_point_y + (t.pred_cy - t.cy);
            has_target = true;
        }
    } else if (snapshot.detection_count > 0) {
        int idx = selectDetectionTarget(snapshot, crosshair_x, crosshair_y);
        if (idx >= 0) {
            const auto& d = snapshot.detections[idx];
            aim_x = (d.x1 + d.x2) * 0.5f;
            aim_y = d.y1 + (d.y2 - d.y1) * config_.aim_point_y;
            has_target = true;
        }
    }

    if (!has_target) {
        ema_dx_ = 0;
        ema_dy_ = 0;
        return intent;
    }

    // Raw delta from crosshair to aim point
    float raw_dx = aim_x - crosshair_x;
    float raw_dy = aim_y - crosshair_y;
    float dist = std::sqrt(raw_dx * raw_dx + raw_dy * raw_dy);

    // Deadzone
    if (dist < config_.min_distance) {
        ema_dx_ *= (1.0f - config_.smoothing);  // decay toward zero
        ema_dy_ *= (1.0f - config_.smoothing);
        return intent;
    }

    // Scale by sensitivity (proportional correction: stronger far, gentle close)
    float scaled_dx = raw_dx * config_.sensitivity;
    float scaled_dy = raw_dy * config_.sensitivity;

    // Clamp per-cycle delta
    scaled_dx = std::clamp(scaled_dx, -config_.max_delta_per_cycle, config_.max_delta_per_cycle);
    scaled_dy = std::clamp(scaled_dy, -config_.max_delta_per_cycle, config_.max_delta_per_cycle);

    // Only apply position correction on new tracker frames.
    // Between frames, just track target velocity to avoid re-sending
    // the full correction 50-165x on the same stale data (= oscillation).
    if (snapshot.tracker_frame_new) {
        float a = config_.smoothing;
        ema_dx_ = a * scaled_dx + (1.0f - a) * ema_dx_;
        ema_dy_ = a * scaled_dy + (1.0f - a) * ema_dy_;
    } else if (snapshot.tracked_count > 0) {
        // Velocity tracking between frames: keep cursor moving with target
        int idx = selectTrackedTarget(snapshot, crosshair_x, crosshair_y);
        if (idx >= 0) {
            const auto& t = snapshot.tracked_objects[idx];
            // vx/vy are px/ms, we run ~every 0.2ms
            ema_dx_ = t.vx * 0.2f * config_.sensitivity;
            ema_dy_ = t.vy * 0.2f * config_.sensitivity;
        } else {
            ema_dx_ *= 0.9f;
            ema_dy_ *= 0.9f;
        }
    } else {
        ema_dx_ *= 0.9f;
        ema_dy_ *= 0.9f;
    }

    intent.has_mouse_delta     = true;
    intent.mouse_dx            = ema_dx_;
    intent.mouse_dy            = ema_dy_;
    intent.mouse_move_priority = 1.0f;
    return intent;
}

int ActionTwo::selectTrackedTarget(const WorldSnapshot& snap,
                                    float crosshair_x, float crosshair_y) const {
    int best_idx = -1;
    float best_dist_sq = 1e18f;

    for (int i = 0; i < snap.tracked_count; ++i) {
        const auto& t = snap.tracked_objects[i];
        if (t.confidence < config_.confidence_threshold) continue;
        if (t.lost_count > 0) continue;  // only target actively matched tracks

        float dx = t.pred_cx - crosshair_x;
        float dy = t.pred_cy - crosshair_y;
        float dist_sq = dx * dx + dy * dy;
        if (dist_sq < best_dist_sq) {
            best_dist_sq = dist_sq;
            best_idx = i;
        }
    }
    return best_idx;
}

int ActionTwo::selectDetectionTarget(const WorldSnapshot& snap,
                                      float crosshair_x, float crosshair_y) const {
    int best_idx = -1;
    float best_dist_sq = 1e18f;

    for (int i = 0; i < snap.detection_count; ++i) {
        const auto& d = snap.detections[i];
        if (d.confidence < config_.confidence_threshold) continue;

        float cx = (d.x1 + d.x2) * 0.5f;
        float cy = (d.y1 + d.y2) * 0.5f;
        float dx = cx - crosshair_x;
        float dy = cy - crosshair_y;
        float dist_sq = dx * dx + dy * dy;
        if (dist_sq < best_dist_sq) {
            best_dist_sq = dist_sq;
            best_idx = i;
        }
    }
    return best_idx;
}

} // namespace sd
