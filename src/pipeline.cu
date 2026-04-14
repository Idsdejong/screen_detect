#include "pipeline.h"
#include "core/graphics_device.h"
#include "core/timing.h"
#include "inference/preprocessor.h"
#include "inference/yolo26_postprocessor.h"
#include "inference/rfdetr_postprocessor.h"

#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <algorithm>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

namespace sd {

bool Pipeline::init(const AppConfig& config, GraphicsDevice& device) {
    config_              = config;
    active_model_entry_  = config.activeModelEntry();
    d3d_context_         = device.context();

    if (!capture_.init(device.device(), config_.capture.display_index))
        return false;

    uint32_t desktop_w = capture_.width();
    uint32_t desktop_h = capture_.height();
    uint32_t reg_w     = config_.capture.region_width;
    uint32_t reg_h     = config_.capture.region_height;

    if (config_.capture.center_on_screen)
        region_ = CaptureRegion::centered(desktop_w, desktop_h, reg_w, reg_h);
    else
        region_ = { config_.capture.region_x, config_.capture.region_y, reg_w, reg_h };

    config_.capture.region_x = region_.x;
    config_.capture.region_y = region_.y;

    if (!frame_buffer_.init(device.device(), reg_w, reg_h))
        return false;

    ID3D11Texture2D* tex_ptrs[FrameBuffer::BUFFER_COUNT];
    for (int i = 0; i < FrameBuffer::BUFFER_COUNT; ++i)
        tex_ptrs[i] = frame_buffer_.texture(i);

    if (!interop_.init(tex_ptrs, FrameBuffer::BUFFER_COUNT))
        return false;

    const auto& me = active_model_entry_;

    TensorrtEngine::Config eng_cfg;
    eng_cfg.onnx_path    = me.onnx_path;
    eng_cfg.model_width  = me.model_width;
    eng_cfg.model_height = me.model_height;
    eng_cfg.workspace_mb = config_.inference.workspace_mb;
    eng_cfg.fp16         = config_.inference.fp16;
    eng_cfg.int8         = config_.inference.int8;
    eng_cfg.calibration_images_dir = config_.inference.calibration_images_dir;
    eng_cfg.calibration_cache      = config_.inference.calibration_cache;
    std::memcpy(eng_cfg.preprocess_mean,    me.preprocess_mean, sizeof(eng_cfg.preprocess_mean));
    std::memcpy(eng_cfg.preprocess_std_dev, me.preprocess_std,  sizeof(eng_cfg.preprocess_std_dev));
    eng_cfg.preprocess_scale = me.preprocess_scale;

    std::printf("\n[Pipeline] Loading TensorRT engine  [%s  %dx%d]\n",
                me.name.c_str(), me.model_width, me.model_height);
    if (!engine_.init(eng_cfg))
        return false;

    cudaMalloc(&d_input_, 1 * 3 * me.model_height * me.model_width * sizeof(float));

    transform_.scale_x  = static_cast<float>(reg_w) / me.model_width;
    transform_.scale_y  = static_cast<float>(reg_h) / me.model_height;
    transform_.offset_x = static_cast<float>(region_.x);
    transform_.offset_y = static_cast<float>(region_.y);

    // Instantiate the correct postprocessor for the active architecture
    if (me.arch == ModelArch::YOLO26) {
        auto pp = std::make_unique<Yolo26Postprocessor>();
        pp->init(me.confidence_threshold, me.max_detections, transform_);
        postprocessor_ = std::move(pp);
    } else {
        auto pp = std::make_unique<RfDetrPostprocessor>();
        pp->setModelSize(me.model_width, me.model_height);
        pp->init(me.confidence_threshold, me.max_detections, transform_);
        postprocessor_ = std::move(pp);
    }

    // Tracker
    tracker_enabled_ = config_.tracker.enabled;
    if (tracker_enabled_) {
        ObjectTracker::Config tk_cfg;
        tk_cfg.max_lost_frames    = config_.tracker.max_lost_frames;
        tk_cfg.history_length     = config_.tracker.history_length;
        tk_cfg.iou_threshold      = config_.tracker.iou_threshold;
        tk_cfg.mouse_sensitivity  = config_.tracker.mouse_sensitivity;
        tk_cfg.velocity_ema_alpha = config_.tracker.velocity_ema_alpha;
        tracker_.init(tk_cfg);
    }

    const auto& behaviors = config_.active_behaviors;

    bool action_1_active = std::find(behaviors.begin(), behaviors.end(), "action_1") != behaviors.end();
    if (action_1_active) {
        ActionOne::Config tb_cfg;
        tb_cfg.activation_key       = config_.action_1.activation_key;
        tb_cfg.fire_delay_ms        = config_.action_1.fire_delay_ms;
        tb_cfg.fire_jitter_ms       = config_.action_1.fire_jitter_ms;
        tb_cfg.click_duration_ms    = config_.action_1.click_duration_ms;
        tb_cfg.click_jitter_ms      = config_.action_1.click_jitter_ms;
        tb_cfg.confidence_threshold = config_.action_1.confidence_threshold;
        action_1_.init(tb_cfg);
    }

    bool action_2_active = std::find(behaviors.begin(), behaviors.end(), "action_2") != behaviors.end();
    if (action_2_active) {
        ActionTwo::Config aa_cfg;
        aa_cfg.activation_key       = config_.action_2.activation_key;
        aa_cfg.sensitivity          = config_.action_2.sensitivity;
        aa_cfg.smoothing            = config_.action_2.smoothing;
        aa_cfg.aim_point_y          = config_.action_2.aim_point_y;
        aa_cfg.max_delta_per_cycle  = config_.action_2.max_delta_per_cycle;
        aa_cfg.min_distance         = config_.action_2.min_distance;
        aa_cfg.confidence_threshold = config_.action_2.confidence_threshold;
        action_2_.init(aa_cfg);
    }

    bool action_3_active = std::find(behaviors.begin(), behaviors.end(), "action_3") != behaviors.end();
    if (action_3_active) {
        ActionThree::Config a3_cfg;
        a3_cfg.activation_key       = config_.action_3.activation_key;
        a3_cfg.sensitivity          = config_.action_3.sensitivity;
        a3_cfg.zoom_sensitivity     = config_.action_3.zoom_sensitivity;
        a3_cfg.fov                  = config_.action_3.fov;
        a3_cfg.actual_fov           = config_.action_3.actual_fov;
        a3_cfg.scoped_fov           = config_.action_3.scoped_fov;
        a3_cfg.yaw                  = config_.action_3.yaw;
        a3_cfg.pitch                = config_.action_3.pitch;
        a3_cfg.target_priority_count = config_.action_3.target_priority_count;
        for (int i = 0; i < a3_cfg.target_priority_count; ++i)
            a3_cfg.target_priority[i] = config_.action_3.target_priority[i];
        a3_cfg.class_count = config_.action_3.class_count;
        for (int i = 0; i < a3_cfg.class_count; ++i)
            a3_cfg.class_aim_point_y[i] = config_.action_3.class_aim_point_y[i];
        a3_cfg.monitor_width        = config_.action_3.monitor_width;
        a3_cfg.monitor_height       = config_.action_3.monitor_height;
        a3_cfg.is_scoped            = config_.action_3.is_scoped;
        a3_cfg.confidence_threshold = config_.action_3.confidence_threshold;
        a3_cfg.do_click             = config_.action_3.do_click;
        a3_cfg.click_delay_ms       = config_.action_3.click_delay_ms;
        a3_cfg.extra_prediction_ms  = config_.action_3.extra_prediction_ms;
        a3_cfg.max_prediction_ms    = config_.action_3.max_prediction_ms;
        a3_cfg.calibration_ema_alpha = config_.action_3.calibration_ema_alpha;
        action_3_.init(a3_cfg);
        if (gui_state_)
            action_3_.setCalibrationOutput(&gui_state_->calibrated_prediction_ms);
    }

    ActionController::Config ac_cfg;
    ac_cfg.screen_width  = static_cast<int>(desktop_w);
    ac_cfg.screen_height = static_cast<int>(desktop_h);
    ac_cfg.region_x      = static_cast<int>(region_.x);
    ac_cfg.region_y      = static_cast<int>(region_.y);
    ac_cfg.region_w      = static_cast<int>(reg_w);
    ac_cfg.region_h      = static_cast<int>(reg_h);
    ac_cfg.dry_run       = config_.action.dry_run;
    controller_.init(ac_cfg, &send_backend_);
    if (gui_state_) controller_.setGuiState(gui_state_);
    if (action_1_active) controller_.addBehavior(&action_1_);
    if (action_2_active)  controller_.addBehavior(&action_2_);
    if (action_3_active)  controller_.addBehavior(&action_3_);

    if (gui_state_)
        frame_buffer_.initPreview(device.device(), reg_w, reg_h);

    std::printf("[Config] Region: %ux%u  Activation: 0x%02X  Mode: %s\n",
                reg_w, reg_h,
                config_.action_1.activation_key,
                config_.action.dry_run ? "DRY-RUN" : "LIVE");
    if (tracker_enabled_)
        std::printf("[Config] Tracker: ON  Sensitivity: %.1f\n", config_.tracker.mouse_sensitivity);
    std::printf("[Config] Behaviors:");
    for (const auto& b : behaviors) std::printf(" %s", b.c_str());
    std::printf("\n");

    return true;
}

bool Pipeline::start() {
    shared_.running = true;
    capture_count_ = 0;
    infer_count_   = 0;

    capture_thread_   = std::thread(&Pipeline::captureLoop, this);
    inference_thread_ = std::thread(&Pipeline::inferenceLoop, this);
    action_thread_    = std::thread(&Pipeline::actionLoop, this);

    return true;
}

void Pipeline::captureLoop() {
    while (shared_.running.load(std::memory_order_relaxed)) {
        if (!capture_.acquireFrame(16)) {
            if (capture_.needsReinit()) {
                shared_.running = false;
                break;
            }
            continue;
        }
        capture_.copyRegionTo(frame_buffer_.writeTexture(), region_);
        auto& meta = frame_buffer_.writeMetadata();
        meta.qpc_timestamp = capture_.frameTimestamp();
        meta.width  = config_.capture.region_width;
        meta.height = config_.capture.region_height;
        capture_.releaseFrame();

        if (gui_state_ && gui_state_->preview_enabled.load(std::memory_order_relaxed)) {
            auto& pf = gui_state_->preview.writeBuffer();
            if (frame_buffer_.generatePreview(d3d_context_, pf)) {
                pf.frame_qpc = meta.qpc_timestamp;
                gui_state_->preview.publish();
            }
        }

        frame_buffer_.publish();
        capture_count_.fetch_add(1, std::memory_order_relaxed);
    }
}

void Pipeline::inferenceLoop() {
    cudaSetDevice(0);
    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);

    const auto& me = active_model_entry_;

    while (shared_.running.load(std::memory_order_relaxed)) {
        if (!frame_buffer_.consume()) {
            std::this_thread::yield();
            continue;
        }

        int idx = frame_buffer_.readIndex();
        const auto& meta = frame_buffer_.readMetadata();

        if (!interop_.map(idx, stream))
            continue;

        int64_t t0 = qpcNow();
        preprocessFrame(
            interop_.surface(idx), d_input_,
            0, 0,
            config_.capture.region_width, config_.capture.region_height,
            me.model_width, me.model_height,
            me.preprocess_mean, me.preprocess_std,
            me.preprocess_scale, stream
        );
        interop_.unmap(idx, stream);

        if (me.use_cuda_graph)
            engine_.inferWithGraph(d_input_, stream);
        else
            engine_.infer(d_input_, stream);
        double infer_ms = qpcElapsedMs(t0);

        auto dets = postprocessor_->process(engine_.outputs());

        auto& result = shared_.detections.writeBuffer();
        int count = static_cast<int>(dets.size());
        result.count = count < DetectionResult::MAX_DETECTIONS ? count : DetectionResult::MAX_DETECTIONS;
        for (int i = 0; i < result.count; ++i)
            result.detections[i] = dets[i];
        result.frame_qpc    = meta.qpc_timestamp;
        result.inference_ms = infer_ms;
        shared_.detections.publish();

        if (tracker_enabled_) {
            float ego_dx = 0, ego_dy = 0;
            shared_.mouse_delta.consumeAndReset(ego_dx, ego_dy);
            auto act_state = static_cast<ActionState>(
                shared_.current_action_state.load(std::memory_order_relaxed));

            tracker_.update(result.detections, result.count, meta.qpc_timestamp,
                            ego_dx, ego_dy, act_state);

            auto& tr = shared_.tracker.writeBuffer();
            tracker_.fillResult(tr, infer_ms, 1.0);
            tr.frame_qpc = meta.qpc_timestamp;
            tr.seq       = ++tracker_seq_;
            shared_.tracker.publish();
        }

        infer_count_.fetch_add(1, std::memory_order_relaxed);
        last_infer_ms_.store(infer_ms, std::memory_order_relaxed);
        last_det_count_.store(result.count, std::memory_order_relaxed);
    }

    cudaStreamDestroy(stream);
}

void Pipeline::actionLoop() {
    auto interval = std::chrono::microseconds(config_.action.poll_interval_us);
    while (shared_.running.load(std::memory_order_relaxed)) {
        controller_.update(shared_);
        std::this_thread::sleep_for(interval);
    }
}

void Pipeline::runStatsLoop() {
    std::printf("\nPipeline running. ESC to quit.\n\n");
    std::printf("  %-7s | %7s | %7s | %7s | %4s | %-8s | %s\n",
                "Time", "CapFPS", "InfMS", "InfFPS", "Det", "State", "Triggers");
    std::printf("  --------+---------+---------+---------+------+----------+----------\n");

    auto start_time = std::chrono::steady_clock::now();
    uint32_t prev_cap = 0, prev_inf = 0;

    while (shared_.running.load(std::memory_order_relaxed)) {
        std::this_thread::sleep_for(std::chrono::seconds(1));

        if (GetAsyncKeyState(VK_ESCAPE) & 0x8000) {
            shared_.running = false;
            break;
        }

        uint32_t cap = capture_count_.load(std::memory_order_relaxed);
        uint32_t inf = infer_count_.load(std::memory_order_relaxed);
        uint32_t cap_fps = cap - prev_cap;
        uint32_t inf_fps = inf - prev_inf;
        prev_cap = cap;
        prev_inf = inf;

        auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::steady_clock::now() - start_time).count();
        int mm = static_cast<int>(elapsed / 60);
        int ss = static_cast<int>(elapsed % 60);

        std::printf("  %02d:%02d   | %5u   | %5.1f   | %5u   | %4d | %-8s | %d\n",
                    mm, ss,
                    cap_fps,
                    last_infer_ms_.load(std::memory_order_relaxed),
                    inf_fps,
                    last_det_count_.load(std::memory_order_relaxed),
                    actionStateName(controller_.currentState()),
                    controller_.triggerCount());
    }
}

void Pipeline::stop() {
    shared_.running = false;

    if (capture_thread_.joinable())   capture_thread_.join();
    if (inference_thread_.joinable()) inference_thread_.join();
    if (action_thread_.joinable())    action_thread_.join();

    postprocessor_.reset();
    if (d_input_) { cudaFree(d_input_); d_input_ = nullptr; }
    interop_.shutdown();
    frame_buffer_.shutdown();
    capture_.shutdown();
    engine_.shutdown();
}

} // namespace sd
