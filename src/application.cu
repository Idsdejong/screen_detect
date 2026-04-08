#include "application.h"

#include <chrono>
#include <cstdio>
#include <filesystem>

namespace sd {

int Application::run() {
    std::printf("=== screen-detect ===\n\n");

    if (!loadConfig(config_)) {
        std::printf("[ERROR] No valid profile found. Place a profile in profiles/\n");
        return 1;
    }

    if (config_.models.empty()) {
        std::printf("[ERROR] No models defined in profile\n");
        return 1;
    }

    const auto& active = config_.activeModelEntry();
    if (active.onnx_path.empty() || !std::filesystem::exists(active.onnx_path)) {
        std::printf("[ERROR] ONNX model not found: %s\n", active.onnx_path.c_str());
        return 1;
    }

    std::printf("[Model] %s  (%s  %dx%d)\n",
                active.onnx_path.c_str(), active.name.c_str(),
                active.model_width, active.model_height);

    if (!device_.init())
        return 1;

    // Wire GUI state into pipeline
    pipeline_.setGuiState(&gui_state_);

    if (!pipeline_.init(config_, device_)) {
        device_.shutdown();
        return 1;
    }

    // Write back the computed region origin so the GUI overlay has correct coords
    config_.capture.region_x = pipeline_.region().x;
    config_.capture.region_y = pipeline_.region().y;

    // Try to init GUI; fall back to console if it fails
    if (!gui_.init(&gui_state_, &config_)) {
        std::printf("[WARN] GUI init failed, falling back to console\n");
        pipeline_.start();
        pipeline_.runStatsLoop();
        std::printf("\n[Shutdown] Stopping threads...\n");
        pipeline_.stop();
        device_.shutdown();
        return 0;
    }

    pipeline_.start();
    gui_.setPipelineRunning(true);

    // ── GUI message loop (replaces runStatsLoop) ──────────────────
    auto last_stat_time = std::chrono::steady_clock::now();
    uint32_t prev_cap = 0, prev_inf = 0;

    while (gui_.processEvents()) {
        // Update stats ~once per second
        auto now = std::chrono::steady_clock::now();
        if (now - last_stat_time >= std::chrono::seconds(1)) {
            uint32_t cap = pipeline_.captureCount();
            uint32_t inf = pipeline_.inferCount();
            gui_state_.stats.capture_fps.store(cap - prev_cap, std::memory_order_relaxed);
            gui_state_.stats.infer_fps.store(inf - prev_inf, std::memory_order_relaxed);
            gui_state_.stats.infer_ms.store(pipeline_.lastInferMs(), std::memory_order_relaxed);
            gui_state_.stats.det_count.store(pipeline_.lastDetCount(), std::memory_order_relaxed);
            gui_state_.stats.action_state.store(
                static_cast<uint8_t>(pipeline_.currentActionState()), std::memory_order_relaxed);
            gui_state_.stats.trigger_count.store(pipeline_.triggerCount(), std::memory_order_relaxed);
            prev_cap = cap;
            prev_inf = inf;
            last_stat_time = now;
        }

        // Handle start/stop requests from GUI
        if (gui_.wantsStop() && pipeline_.isRunning()) {
            pipeline_.stop();
            gui_.setPipelineRunning(false);
        }
        if (gui_.wantsStart() && !pipeline_.isRunning()) {
            // Apply pending model selection from GUI
            if (!gui_state_.pending_model_name.empty()) {
                config_.active_model = gui_state_.pending_model_name;
                gui_state_.pending_model_name.clear();
            }
            pipeline_.init(config_, device_);
            pipeline_.start();
            gui_.setPipelineRunning(true);
            prev_cap = 0;
            prev_inf = 0;
        }
        gui_.clearFlags();

        gui_.render();
    }

    // Cleanup
    if (pipeline_.isRunning())
        pipeline_.stop();
    gui_.shutdown();
    device_.shutdown();

    std::printf("\n=== Done ===\n");
    return 0;
}

} // namespace sd
