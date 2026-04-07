#pragma once

#include <thread>
#include <atomic>
#include <cstdint>

#include "core/config.h"
#include "core/shared_state.h"
#include "core/coordinate_transform.h"
#include "capture/dxgi_capture.h"
#include "capture/frame_buffer.h"
#include "interop/d3d_cuda_interop.h"
#include "inference/tensorrt_engine.h"
#include "inference/postprocessor.h"
#include "action/action_controller.h"
#include "action/sendinput_backend.h"
#include "action/behaviors/trigger_bot.h"

namespace sd {

class GraphicsDevice;

class Pipeline {
public:
    ~Pipeline() { stop(); }

    bool init(const AppConfig& config, GraphicsDevice& device);
    bool start();
    void runStatsLoop();
    void stop();

    bool isRunning() const { return shared_.running.load(std::memory_order_relaxed); }
    ActionState currentActionState() const { return controller_.currentState(); }
    int triggerCount() const { return controller_.triggerCount(); }

private:
    void captureLoop();
    void inferenceLoop();
    void actionLoop();

    AppConfig config_;

    DxgiCapture       capture_;
    FrameBuffer       frame_buffer_;
    D3DCudaInterop    interop_;
    TensorrtEngine    engine_;
    Postprocessor     postprocessor_;
    SendInputBackend  send_backend_;
    TriggerBot        trigger_bot_;
    ActionController  controller_;

    SharedState shared_;

    CaptureRegion       region_{};
    CoordinateTransform transform_{};
    float*              d_input_ = nullptr;

    std::thread capture_thread_;
    std::thread inference_thread_;
    std::thread action_thread_;

    std::atomic<uint32_t> capture_count_{0};
    std::atomic<uint32_t> infer_count_{0};
    std::atomic<double>   last_infer_ms_{0};
    std::atomic<int>      last_det_count_{0};
};

} // namespace sd
