#pragma once

#include <thread>
#include <atomic>
#include <cstdint>
#include <memory>

#include "core/config.h"
#include "core/shared_state.h"
#include "core/coordinate_transform.h"
#include "gui/gui_state.h"
#include "capture/dxgi_capture.h"
#include "capture/frame_buffer.h"
#include "interop/d3d_cuda_interop.h"
#include "inference/tensorrt_engine.h"
#include "inference/ipostprocessor.h"
#include "tracker/object_tracker.h"
#include "action/action_controller.h"
#include "action/sendinput_backend.h"
#include "action/behaviors/action_1.h"
#include "action/behaviors/action_2.h"
#include "action/behaviors/action_3.h"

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

    void setGuiState(GuiState* gs) { gui_state_ = gs; }
    const CaptureRegion& region() const { return region_; }
    uint32_t captureCount() const { return capture_count_.load(std::memory_order_relaxed); }
    uint32_t inferCount()   const { return infer_count_.load(std::memory_order_relaxed); }
    float    lastInferMs()  const { return static_cast<float>(last_infer_ms_.load(std::memory_order_relaxed)); }
    int      lastDetCount() const { return last_det_count_.load(std::memory_order_relaxed); }

private:
    void captureLoop();
    void inferenceLoop();
    void actionLoop();

    AppConfig   config_;
    ModelEntry  active_model_entry_;  // snapshot of active model at init time

    DxgiCapture       capture_;
    FrameBuffer       frame_buffer_;
    D3DCudaInterop    interop_;
    TensorrtEngine    engine_;
    std::unique_ptr<IPostprocessor> postprocessor_;
    ObjectTracker     tracker_;
    SendInputBackend  send_backend_;
    ActionOne         action_1_;
    ActionTwo         action_2_;
    ActionThree       action_3_;
    ActionController  controller_;

    SharedState shared_;

    CaptureRegion       region_{};
    CoordinateTransform transform_{};
    float*              d_input_ = nullptr;
    bool                tracker_enabled_ = false;
    uint64_t            tracker_seq_     = 0;
    ID3D11DeviceContext* d3d_context_ = nullptr;

    std::thread capture_thread_;
    std::thread inference_thread_;
    std::thread action_thread_;

    std::atomic<uint32_t> capture_count_{0};
    std::atomic<uint32_t> infer_count_{0};
    std::atomic<double>   last_infer_ms_{0};
    std::atomic<int>      last_det_count_{0};

    GuiState* gui_state_ = nullptr;
};

} // namespace sd
