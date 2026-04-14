#pragma once

#include <vector>
#include <atomic>
#include <cstdint>

#include "core/shared_state.h"
#include "core/timing.h"
#include "action/input_backend.h"
#include "action/behaviors/behavior.h"

namespace sd {

struct GuiState;

class ActionController {
public:
    struct Config {
        int screen_width  = 0, screen_height = 0;
        int region_x = 0, region_y = 0, region_w = 0, region_h = 0;
        bool dry_run = false;
    };

    void init(const Config& config, InputBackend* backend);
    void addBehavior(Behavior* b) { behaviors_.push_back(b); }
    void setGuiState(GuiState* gs) { gui_state_ = gs; }

    // Called every cycle from the action thread.
    void update(SharedState& shared);

    ActionState currentState() const { return state_; }
    int triggerCount() const { return trigger_count_.load(std::memory_order_relaxed); }

private:
    void pollInput();
    void transitionTo(ActionState s);
    MouseButton clickTypeToButton(ActionIntent::ClickType t);

    Config                  config_{};
    InputBackend*           backend_ = nullptr;
    std::vector<Behavior*>  behaviors_;

    // State machine
    ActionState state_              = ActionState::IDLE;
    int64_t     completion_qpc_     = 0;
    int64_t     cooldown_entry_qpc_ = 0;

    // Pending click (mouse down sent, waiting for duration to send mouse up)
    bool                   click_active_   = false;
    ActionIntent::ClickType click_type_    = ActionIntent::ClickType::NONE;
    int64_t                click_start_qpc_ = 0;
    float                  click_duration_ms_ = 0;

    // Latest data
    DetectionResult latest_dets_{};
    TrackerResult   latest_tracker_{};
    InputState      input_{};
    uint64_t        last_tracker_seq_ = 0;

    std::atomic<int> trigger_count_{0};

    GuiState* gui_state_ = nullptr;
};

} // namespace sd
