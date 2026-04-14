#pragma once

#include "core/triple_buffer.h"
#include "core/shared_state.h"

#include <atomic>
#include <cstdint>
#include <string>

namespace sd {

struct PreviewFrame {
    static constexpr int WIDTH  = 320;
    static constexpr int HEIGHT = 320;
    static constexpr int STRIDE = WIDTH * 4;  // BGRA
    uint8_t pixels[HEIGHT * STRIDE]{};
    int64_t frame_qpc = 0;
};

struct GuiDetectionSnapshot {
    DetectionResult detections{};
    TrackerResult   tracker{};
    std::atomic<uint32_t> sequence{0};  // odd = writing, even = stable
};

struct GuiStats {
    std::atomic<uint32_t> capture_fps{0};
    std::atomic<uint32_t> infer_fps{0};
    std::atomic<float>    infer_ms{0};
    std::atomic<int>      det_count{0};
    std::atomic<uint8_t>  action_state{0};
    std::atomic<int>      trigger_count{0};
    std::atomic<int>      track_count{0};
};

struct GuiState {
    TripleBuffer<PreviewFrame> preview;        // capture thread -> GUI thread
    GuiDetectionSnapshot       detection_snap; // action thread -> GUI thread (seq-lock)
    GuiStats                   stats;          // main loop -> GUI render
    std::atomic<bool>          preview_enabled{true};
    std::atomic<float>         calibrated_prediction_ms{0.0f};
    // Set by GUI before Start; read by Application to switch active model.
    // Written and read on the main thread only — no atomic needed.
    std::string pending_model_name;
};

} // namespace sd
