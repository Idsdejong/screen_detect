#pragma once

#include <cstdint>
#include "core/shared_state.h"
#include "core/detection.h"

namespace sd {

// ── Input state (polled each action cycle) ────────────────────────

struct InputState {
    int  cursor_x = 0, cursor_y = 0;
    bool keys[256] = {};   // GetAsyncKeyState snapshot
};

// ── WorldSnapshot (architecture §7.1) ─────────────────────────────

struct WorldSnapshot {
    const Detection* detections     = nullptr;
    int              detection_count = 0;
    const TrackedObject* tracked_objects = nullptr;
    int              tracked_count   = 0;
    InputState       input;
    ActionState      action_state   = ActionState::IDLE;
    bool             tracker_frame_new = false;  // true when fresh tracker data this cycle

    struct {
        double inference_latency_ms;
        double frame_age_ms;
        double action_latency_ms;
    } timing{};

    struct {
        int screen_width, screen_height;
        int region_x, region_y, region_w, region_h;
    } geometry{};
};

// ── ActionIntent (architecture §7.2) ──────────────────────────────

struct ActionIntent {
    bool  has_mouse_delta = false;
    float mouse_dx = 0, mouse_dy = 0;

    enum class ClickType : uint8_t { NONE, LEFT, RIGHT, MIDDLE };
    ClickType mouse_click      = ClickType::NONE;
    float     click_duration_ms = 0;

    uint16_t key_press       = 0;
    float    key_duration_ms = 0;

    float mouse_move_priority  = 0;
    float mouse_click_priority = 0;
    float key_press_priority   = 0;
};

// ── Behavior module interface ─────────────────────────────────────

class Behavior {
public:
    virtual ~Behavior() = default;
    virtual ActionIntent update(const WorldSnapshot& snapshot) = 0;
};

} // namespace sd
