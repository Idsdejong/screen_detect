#include "application.h"

#include <cstdio>
#include <filesystem>

namespace sd {

int Application::run() {
    std::printf("=== screen-detect ===\n\n");

    if (!loadConfig(config_)) {
        std::printf("[ERROR] No valid profile found. Place a profile in profiles/\n");
        return 1;
    }

    if (config_.inference.onnx_path.empty() ||
        !std::filesystem::exists(config_.inference.onnx_path)) {
        std::printf("[ERROR] ONNX model not found: %s\n",
                    config_.inference.onnx_path.c_str());
        return 1;
    }

    std::printf("[Model] %s\n", config_.inference.onnx_path.c_str());

    if (!device_.init())
        return 1;

    if (!pipeline_.init(config_, device_)) {
        device_.shutdown();
        return 1;
    }

    pipeline_.start();
    pipeline_.runStatsLoop();

    std::printf("\n[Shutdown] Stopping threads...\n");
    pipeline_.stop();
    std::printf("[Shutdown] Total triggers: %d\n", pipeline_.triggerCount());

    device_.shutdown();

    std::printf("\n=== Done ===\n");
    return 0;
}

} // namespace sd
