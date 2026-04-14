#include "action/action_controller.h"
#include "gui/gui_state.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <algorithm>
#include <cstdio>
#include <cmath>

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
    // ── 1. Consume latest data (unconditional) ──────────────────────
    if (shared.detections.consume()) {
        latest_dets_ = shared.detections.readBuffer();
    }
    bool tracker_new = false;
    if (shared.tracker.consume()) {
        latest_tracker_ = shared.tracker.readBuffer();
        if (latest_tracker_.seq != last_tracker_seq_) {
            tracker_new = true;
            last_tracker_seq_ = latest_tracker_.seq;
        }
    }

    // Seq-lock write for GUI (non-blocking, ~0.2us)
    if (gui_state_) {
        auto& snap = gui_state_->detection_snap;
        uint32_t seq = snap.sequence.load(std::memory_order_relaxed);
        snap.sequence.store(seq + 1, std::memory_order_release);  // odd = writing
        snap.detections = latest_dets_;
        snap.tracker    = latest_tracker_;
        snap.sequence.store(seq + 2, std::memory_order_release);  // even = done
    }

    pollInput();

    // ── 2. Build WorldSnapshot (unconditional) ──────────────────────
    WorldSnapshot snap;
    snap.detections      = latest_dets_.detections;
    snap.detection_count = latest_dets_.count;
    snap.tracked_objects = latest_tracker_.tracks;
    snap.tracked_count   = latest_tracker_.count;
    snap.input           = input_;
    snap.action_state    = state_;
    snap.tracker_frame_new = tracker_new;
    snap.timing.inference_latency_ms = latest_dets_.inference_ms;
    snap.timing.frame_age_ms = qpcToMs(qpcNow() - latest_dets_.frame_qpc);
    snap.timing.action_latency_ms = 1.0;  // conservative estimate
    snap.geometry.screen_width  = config_.screen_width;
    snap.geometry.screen_height = config_.screen_height;
    snap.geometry.region_x      = config_.region_x;
    snap.geometry.region_y      = config_.region_y;
    snap.geometry.region_w      = config_.region_w;
    snap.geometry.region_h      = config_.region_h;

    // ── 3. Collect intents from all behaviors (unconditional) ───────
    ActionIntent best_click{};
    ActionIntent best_move{};

    for (auto* b : behaviors_) {
        ActionIntent intent = b->update(snap);

        if (intent.mouse_click != ActionIntent::ClickType::NONE &&
            intent.mouse_click_priority > best_click.mouse_click_priority) {
            best_click = intent;
        }
        if (intent.has_mouse_delta &&
            intent.mouse_move_priority > best_move.mouse_move_priority) {
            best_move = intent;
        }
    }

    // ── 4. Execute mouse move (unconditional — aim works in any state)
    if (best_move.has_mouse_delta && backend_) {
        int dx = static_cast<int>(std::round(best_move.mouse_dx));
        int dy = static_cast<int>(std::round(best_move.mouse_dy));
        if ((dx != 0 || dy != 0) && !config_.dry_run) {
            backend_->moveMouseRelative(dx, dy);
        }
        shared.mouse_delta.add(static_cast<float>(dx), static_cast<float>(dy));
    }

    // ── 5. State machine (click channel gated by state) ─────────────
    switch (state_) {

    case ActionState::IDLE: {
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
        if (latest_dets_.frame_qpc > completion_qpc_) {
            cooldown_entry_qpc_ = qpcNow();
            transitionTo(ActionState::SETTLING);
        }
        break;
    }

    case ActionState::SETTLING: {
        if (latest_dets_.frame_qpc > cooldown_entry_qpc_) {
            transitionTo(ActionState::IDLE);
        }
        break;
    }

    } // switch

    // ── 6. Publish action state ─────────────────────────────────────
    auto& as              = shared.action_state.writeBuffer();
    as.state              = state_;
    as.completion_qpc     = completion_qpc_;
    as.transition_qpc     = qpcNow();
    shared.action_state.publish();

    shared.current_action_state.store(static_cast<uint8_t>(state_), std::memory_order_relaxed);
}

} // namespace sd
