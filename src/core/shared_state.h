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

// ── Tracked object (architecture §12) ────────────────────────────

struct TrackedObject {
    uint32_t track_id;
    float cx, cy;               // current bbox center (screen coords)
    float vx, vy;               // velocity: px/ms
    float pred_cx, pred_cy;     // predicted future position
    float x1, y1, x2, y2;      // bounding box (screen coords)
    float confidence;
    int   class_id;
    int   lost_count;           // consecutive frames unmatched (0 = matched this frame)
};

struct TrackerResult {
    static constexpr int MAX_TRACKS = 100;
    TrackedObject tracks[MAX_TRACKS];
    int      count     = 0;
    int64_t  frame_qpc = 0;
    uint64_t seq       = 0;   // monotonic counter, incremented each publish
};

// ── Mouse delta accumulator (for ego-motion compensation) ────────

struct MouseDeltaAccumulator {
    std::atomic<float> dx{0.0f};
    std::atomic<float> dy{0.0f};

    void add(float ddx, float ddy) {
        float old_x = dx.load(std::memory_order_relaxed);
        while (!dx.compare_exchange_weak(old_x, old_x + ddx, std::memory_order_relaxed)) {}
        float old_y = dy.load(std::memory_order_relaxed);
        while (!dy.compare_exchange_weak(old_y, old_y + ddy, std::memory_order_relaxed)) {}
    }

    void consumeAndReset(float& out_dx, float& out_dy) {
        out_dx = dx.exchange(0.0f, std::memory_order_relaxed);
        out_dy = dy.exchange(0.0f, std::memory_order_relaxed);
    }
};

// ── Shared state between all pipeline threads ─────────────────────

struct SharedState {
    TripleBuffer<DetectionResult>  detections;
    TripleBuffer<ActionStateData>  action_state;
    TripleBuffer<TrackerResult>    tracker;
    MouseDeltaAccumulator          mouse_delta;
    std::atomic<uint8_t>           current_action_state{static_cast<uint8_t>(ActionState::IDLE)};
    std::atomic<bool>              running{true};
};

} // namespace sd
