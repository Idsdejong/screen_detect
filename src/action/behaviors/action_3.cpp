#include "action/behaviors/action_3.h"

#include "core/timing.h"
#include <cmath>
#include <algorithm>

namespace sd {

void ActionThree::processCalibrationFeedback(const WorldSnapshot& snapshot) {
    if (!pending_obs_.active)
        return;

    // Look for the same tracked object we flicked at
    for (int i = 0; i < snapshot.tracked_count; ++i) {
        const auto& t = snapshot.tracked_objects[i];
        if (t.track_id != pending_obs_.track_id) continue;
        if (t.lost_count > 0) break;  // lost — discard

        // Need meaningful velocity to compute time error
        float speed_sq = pending_obs_.vx * pending_obs_.vx
                       + pending_obs_.vy * pending_obs_.vy;
        constexpr float MIN_SPEED_SQ = 0.001f * 0.001f;  // 0.001 px/ms
        if (speed_sq < MIN_SPEED_SQ) break;  // stationary — discard

        // Actual position of target now
        float actual_x = t.cx;
        float actual_y = t.cy;

        // Error: how far off our prediction was
        float err_x = actual_x - pending_obs_.predicted_x;
        float err_y = actual_y - pending_obs_.predicted_y;

        // Project error onto velocity direction → signed time error
        float speed = std::sqrt(speed_sq);
        float vel_dir_x = pending_obs_.vx / speed;
        float vel_dir_y = pending_obs_.vy / speed;
        float error_along_vel = err_x * vel_dir_x + err_y * vel_dir_y;
        float time_error_ms = error_along_vel / speed;

        // Update calibrated offset with EMA
        calibrated_offset_ms_ += config_.calibration_ema_alpha * time_error_ms;
        calibrated_offset_ms_ = std::clamp(calibrated_offset_ms_,
                                            0.0f, config_.max_prediction_ms);
        if (calibration_out_)
            calibration_out_->store(calibrated_offset_ms_, std::memory_order_relaxed);
        break;
    }

    pending_obs_.active = false;
}

ActionIntent ActionThree::update(const WorldSnapshot& snapshot) {
    ActionIntent intent{};

    // Process calibration feedback from previous flick
    processCalibrationFeedback(snapshot);

    bool key_down = snapshot.input.keys[config_.activation_key];

    // Pending click: move was sent, waiting for click_delay_ms before clicking
    if (click_pending_) {
        if (qpcElapsedMs(move_qpc_) >= static_cast<double>(config_.click_delay_ms)) {
            click_pending_ = false;
            if (!key_down) fired_ = false;

            intent.mouse_click          = ActionIntent::ClickType::LEFT;
            intent.click_duration_ms    = 1.0f;
            intent.mouse_click_priority = 2.0f;
            return intent;
        }
        return intent;
    }

    // Only fire once per key press
    if (!key_down) {
        fired_ = false;
        return intent;
    }
    if (fired_)
        return intent;

    // Crosshair = center of detection region on screen
    float crosshair_x = static_cast<float>(snapshot.geometry.region_x + snapshot.geometry.region_w / 2);
    float crosshair_y = static_cast<float>(snapshot.geometry.region_y + snapshot.geometry.region_h / 2);

    // Target selection: iterate class priority (highest prio first), stop on first hit
    float aim_x, aim_y;
    bool has_target = false;
    uint32_t target_track_id = 0;
    float target_vx = 0, target_vy = 0;

    float lookahead = static_cast<float>(snapshot.timing.frame_age_ms)
                    + calibrated_offset_ms_;

    for (int p = 0; p < config_.target_priority_count && !has_target; ++p) {
        int cls = config_.target_priority[p];
        float aim_y_frac = (cls < config_.class_count) ? config_.class_aim_point_y[cls] : 0.35f;

        if (snapshot.tracked_count > 0) {
            int idx = selectTrackedTarget(snapshot, crosshair_x, crosshair_y, cls);
            if (idx >= 0) {
                const auto& t = snapshot.tracked_objects[idx];
                // Direct velocity extrapolation with calibrated lookahead
                aim_x = (t.x1 + t.x2) * 0.5f + t.vx * lookahead;
                aim_y = t.y1 + (t.y2 - t.y1) * aim_y_frac + t.vy * lookahead;
                target_track_id = t.track_id;
                target_vx = t.vx;
                target_vy = t.vy;
                has_target = true;
            }
        } else if (snapshot.detection_count > 0) {
            int idx = selectDetectionTarget(snapshot, crosshair_x, crosshair_y, cls);
            if (idx >= 0) {
                const auto& d = snapshot.detections[idx];
                aim_x = (d.x1 + d.x2) * 0.5f;
                aim_y = d.y1 + (d.y2 - d.y1) * aim_y_frac;
                has_target = true;
            }
        }
    }

    if (!has_target)
        return intent;

    // Pixel distance from crosshair to aim point
    float dx_px = aim_x - crosshair_x;
    float dy_px = aim_y - crosshair_y;

    float mouse_dx, mouse_dy;

    if (config_.is_scoped) {
        float pixels_per_degree      = static_cast<float>(config_.monitor_height) / config_.actual_fov;
        float scoped_ppd             = pixels_per_degree / 3.0f * 4.0f;
        float scoped_actual_fov      = config_.actual_fov / 3.0f * 4.0f;
        float scoped_weapon_fov      = config_.scoped_fov / 3.0f * 4.0f;
        float used_sensitivity       = (config_.scoped_fov / config_.fov)
                                       * config_.sensitivity * config_.zoom_sensitivity;

        float degrees_x = (dx_px / scoped_ppd / scoped_actual_fov) * scoped_weapon_fov;
        float degrees_y = (dy_px / scoped_ppd / scoped_actual_fov) * scoped_weapon_fov;

        mouse_dx = degrees_x / (used_sensitivity * config_.yaw);
        mouse_dy = degrees_y / (used_sensitivity * config_.pitch);
    } else {
        float pixels_per_degree = static_cast<float>(config_.monitor_height) / config_.actual_fov;
        float degrees_x = dx_px / pixels_per_degree;
        float degrees_y = dy_px / pixels_per_degree;

        mouse_dx = degrees_x / (config_.sensitivity * config_.yaw);
        mouse_dy = degrees_y / (config_.sensitivity * config_.pitch);
    }

    fired_ = true;

    // Record observation for calibration feedback (only for tracked targets)
    if (target_track_id != 0) {
        pending_obs_.track_id    = target_track_id;
        pending_obs_.predicted_x = aim_x;
        pending_obs_.predicted_y = aim_y;
        pending_obs_.vx          = target_vx;
        pending_obs_.vy          = target_vy;
        pending_obs_.active      = true;
    }

    intent.has_mouse_delta     = true;
    intent.mouse_dx            = mouse_dx;
    intent.mouse_dy            = mouse_dy;
    intent.mouse_move_priority = 2.0f;

    if (config_.do_click) {
        if (config_.click_delay_ms <= 0.0f) {
            intent.mouse_click          = ActionIntent::ClickType::LEFT;
            intent.click_duration_ms    = 1.0f;
            intent.mouse_click_priority = 2.0f;
        } else {
            click_pending_ = true;
            move_qpc_      = qpcNow();
        }
    }

    return intent;
}

int ActionThree::selectTrackedTarget(const WorldSnapshot& snap,
                                      float crosshair_x, float crosshair_y,
                                      int class_filter) const {
    int best_idx = -1;
    float best_dist_sq = 1e18f;

    for (int i = 0; i < snap.tracked_count; ++i) {
        const auto& t = snap.tracked_objects[i];
        if (t.class_id != class_filter) continue;
        if (t.confidence < config_.confidence_threshold) continue;
        if (t.lost_count > 0) continue;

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

int ActionThree::selectDetectionTarget(const WorldSnapshot& snap,
                                        float crosshair_x, float crosshair_y,
                                        int class_filter) const {
    int best_idx = -1;
    float best_dist_sq = 1e18f;

    for (int i = 0; i < snap.detection_count; ++i) {
        const auto& d = snap.detections[i];
        if (d.class_id != class_filter) continue;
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
