#include "action/action_controller.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <algorithm>
#include <cstdio>

namespace sd {

void ActionController::init(const Config& config, InputBackend* backend) {
    config_  = config;
    backend_ = backend;
    state_   = ActionState::IDLE;
}

void ActionController::pollInput() {
    POINT pt;
    GetCursorPos(&pt);
    input_.cursor_x = pt.x;
    input_.cursor_y = pt.y;

    for (int i = 0; i < 256; ++i)
        input_.keys[i] = (GetAsyncKeyState(i) & 0x8000) != 0;
}

void ActionController::transitionTo(ActionState s) {
    state_ = s;
}

MouseButton ActionController::clickTypeToButton(ActionIntent::ClickType t) {
    switch (t) {
        case ActionIntent::ClickType::RIGHT:  return MouseButton::RIGHT;
        case ActionIntent::ClickType::MIDDLE: return MouseButton::MIDDLE;
        default:                              return MouseButton::LEFT;
    }
}

void ActionController::update(SharedState& shared) {
    // Read latest detections
    if (shared.detections.consume()) {
        const auto& r = shared.detections.readBuffer();
        latest_dets_ = r;
    }

    pollInput();

    switch (state_) {

    case ActionState::IDLE: {
        // Build snapshot
        WorldSnapshot snap;
        snap.detections      = latest_dets_.detections;
        snap.detection_count = latest_dets_.count;
        snap.input           = input_;
        snap.action_state    = ActionState::IDLE;
        snap.timing.inference_latency_ms = latest_dets_.inference_ms;
        snap.timing.frame_age_ms = qpcToMs(qpcNow() - latest_dets_.frame_qpc);
        snap.geometry.screen_width  = config_.screen_width;
        snap.geometry.screen_height = config_.screen_height;
        snap.geometry.region_x      = config_.region_x;
        snap.geometry.region_y      = config_.region_y;
        snap.geometry.region_w      = config_.region_w;
        snap.geometry.region_h      = config_.region_h;

        // Collect intents from all behaviors
        ActionIntent best_click{};

        for (auto* b : behaviors_) {
            ActionIntent intent = b->update(snap);

            // Per-channel conflict resolution: highest priority wins
            if (intent.mouse_click != ActionIntent::ClickType::NONE &&
                intent.mouse_click_priority > best_click.mouse_click_priority) {
                best_click = intent;
            }
        }

        // Execute winning click intent
        if (best_click.mouse_click != ActionIntent::ClickType::NONE && backend_) {
            if (!config_.dry_run)
                backend_->mouseDown(clickTypeToButton(best_click.mouse_click));

            click_active_      = true;
            click_type_        = best_click.mouse_click;
            click_start_qpc_   = qpcNow();
            click_duration_ms_ = best_click.click_duration_ms;

            transitionTo(ActionState::ACTING);
            trigger_count_.fetch_add(1, std::memory_order_relaxed);
        }
        break;
    }

    case ActionState::ACTING: {
        // Check if click duration has elapsed
        if (click_active_ && qpcElapsedMs(click_start_qpc_) >= click_duration_ms_) {
            if (!config_.dry_run)
                backend_->mouseUp(clickTypeToButton(click_type_));

            click_active_   = false;
            completion_qpc_ = qpcNow();
            transitionTo(ActionState::COOLDOWN);
        }
        break;
    }

    case ActionState::COOLDOWN: {
        // Wait for a detection result from a frame captured AFTER we finished acting
        if (latest_dets_.frame_qpc > completion_qpc_) {
            cooldown_entry_qpc_ = qpcNow();
            transitionTo(ActionState::SETTLING);
        }
        break;
    }

    case ActionState::SETTLING: {
        // Wait for inference to complete on a frame captured after entering cooldown
        if (latest_dets_.frame_qpc > cooldown_entry_qpc_) {
            transitionTo(ActionState::IDLE);
        }
        break;
    }

    } // switch

    // Publish action state
    auto& as              = shared.action_state.writeBuffer();
    as.state              = state_;
    as.completion_qpc     = completion_qpc_;
    as.transition_qpc     = qpcNow();
    shared.action_state.publish();
}

} // namespace sd
