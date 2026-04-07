#pragma once

#include <atomic>
#include <cstdint>

#include "core/triple_buffer.h"
#include "core/detection.h"

namespace sd {

// ── Action state machine (architecture §7.3) ──────────────────────

enum class ActionState : uint8_t {
    IDLE,       // No action in progress, detections trusted
    ACTING,     // Input events being sent
    COOLDOWN,   // Waiting for post-action frame
    SETTLING    // Waiting for inference on post-action frame
};

inline const char* actionStateName(ActionState s) {
    switch (s) {
        case ActionState::IDLE:      return "IDLE";
        case ActionState::ACTING:    return "ACTING";
        case ActionState::COOLDOWN:  return "COOLDOWN";
        case ActionState::SETTLING:  return "SETTLING";
    }
    return "?";
}

// ── Triple-buffered detection results ─────────────────────────────

struct DetectionResult {
    static constexpr int MAX_DETECTIONS = 100;
    Detection detections[MAX_DETECTIONS];
    int     count        = 0;
    int64_t frame_qpc    = 0;
    double  inference_ms = 0;
};

// ── Triple-buffered action state ──────────────────────────────────

struct ActionStateData {
    ActionState state          = ActionState::IDLE;
    int64_t     completion_qpc = 0;  // when last input event was sent
    int64_t     transition_qpc = 0;  // when current state was entered
};

// ── Shared state between all pipeline threads ─────────────────────

struct SharedState {
    TripleBuffer<DetectionResult> detections;
    TripleBuffer<ActionStateData> action_state;
    std::atomic<bool> running{true};
};

} // namespace sd
