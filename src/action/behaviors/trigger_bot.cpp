#include "action/behaviors/trigger_bot.h"
#include <cstdlib>

namespace sd {

static float randFloat() {
    return static_cast<float>(std::rand()) / static_cast<float>(RAND_MAX);
}

ActionIntent TriggerBot::update(const WorldSnapshot& snapshot) {
    ActionIntent intent{};

    // Only fire in IDLE with activation key held
    if (snapshot.action_state != ActionState::IDLE ||
        !snapshot.input.keys[config_.activation_key]) {
        targeting_ = false;
        return intent;
    }

    // Check if cursor overlaps any detection box
    int cx = snapshot.input.cursor_x;
    int cy = snapshot.input.cursor_y;
    bool in_box = false;

    for (int i = 0; i < snapshot.detection_count; ++i) {
        const auto& d = snapshot.detections[i];
        if (d.confidence >= config_.confidence_threshold &&
            cx >= d.x1 && cx <= d.x2 &&
            cy >= d.y1 && cy <= d.y2) {
            in_box = true;
            break;
        }
    }

    if (!in_box) {
        targeting_ = false;
        return intent;
    }

    // Start tracking a new target
    if (!targeting_) {
        targeting_ = true;
        target_start_qpc_ = qpcNow();
        float delay = config_.fire_delay_ms + (randFloat() - 0.5f) * 2.0f * config_.fire_jitter_ms;
        target_delay_ms_ = delay > 0.0f ? delay : 0.0f;
    }

    // Wait for fire delay (human reaction time)
    if (qpcElapsedMs(target_start_qpc_) < target_delay_ms_)
        return intent;

    // Fire!
    intent.mouse_click          = ActionIntent::ClickType::LEFT;
    float dur = config_.click_duration_ms + (randFloat() - 0.5f) * 2.0f * config_.click_jitter_ms;
    intent.click_duration_ms    = dur > 10.0f ? dur : 10.0f;
    intent.mouse_click_priority = 1.0f;
    targeting_ = false;
    return intent;
}

} // namespace sd
