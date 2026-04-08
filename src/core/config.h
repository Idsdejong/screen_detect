#pragma once

#include <string>
#include <vector>
#include <cstdint>

namespace sd {

struct AppConfig {
    std::string profile_path;
    std::string profile_name;

    struct Capture {
        uint32_t region_width     = 640;
        uint32_t region_height    = 640;
        bool     center_on_screen = true;
        uint32_t region_x         = 0;
        uint32_t region_y         = 0;
        uint32_t display_index    = 0;
    } capture;

    struct Inference {
        std::string onnx_path;
        int    model_width  = 640;
        int    model_height = 640;
        size_t workspace_mb = 256;
        bool   fp16         = true;
        bool   int8         = false;
        std::string calibration_images_dir;
        std::string calibration_cache;
        bool   use_cuda_graph = true;
    } inference;

    struct Preprocess {
        float mean[3]    = {0.f, 0.f, 0.f};
        float std_dev[3] = {1.f, 1.f, 1.f};
        float scale      = 1.0f / 255.0f;
    } preprocess;

    struct Postprocess {
        std::string type           = "yolov8";
        float confidence_threshold = 0.25f;
        float nms_threshold        = 0.45f;
        int   max_detections       = 100;
        bool  use_gpu_nms          = false;
    } postprocess;

    struct Action {
        bool dry_run          = false;
        int  poll_interval_us = 200;
    } action;

    struct ActionOne {
        uint16_t activation_key       = 0x06;  // VK_XBUTTON2
        float    fire_delay_ms        = 50.0f;
        float    fire_jitter_ms       = 20.0f;
        float    click_duration_ms    = 40.0f;
        float    click_jitter_ms      = 15.0f;
        float    confidence_threshold = 0.40f;
    } action_1;

    struct Tracker {
        bool  enabled            = false;
        int   max_lost_frames    = 5;
        int   history_length     = 10;
        float iou_threshold      = 0.3f;
        float mouse_sensitivity  = 0.0f;   // px shift per unit of mouse delta; 0 = disabled
        float velocity_ema_alpha = 0.3f;
    } tracker;

    struct ActionTwo {
        uint16_t activation_key        = 0x06;  // VK_XBUTTON2
        float    sensitivity           = 1.0f;
        float    smoothing             = 0.15f; // EMA alpha (lower = smoother)
        float    aim_point_y           = 0.25f; // vertical fraction in bbox (0=top)
        float    max_delta_per_cycle   = 50.0f;
        float    min_distance          = 3.0f;  // deadzone px
        float    confidence_threshold  = 0.40f;
    } action_2;

    std::vector<std::string> active_behaviors = {"action_1"};
    std::vector<std::string> class_names      = {"target"};
};

std::string findDefaultProfile();
bool loadConfig(AppConfig& out);
bool loadConfig(const std::string& profile_path, AppConfig& out);

} // namespace sd
