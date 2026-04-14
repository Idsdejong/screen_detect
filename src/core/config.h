#pragma once

#include <string>
#include <vector>
#include <cstdint>

namespace sd {

enum class ModelArch { YOLO26, RFDETR };

// Per-model configuration — everything that differs between architectures.
struct ModelEntry {
    std::string name;                            // "yolo26" or "rfdetr"
    ModelArch   arch = ModelArch::YOLO26;
    std::string onnx_path;
    int         model_width  = 640;
    int         model_height = 640;
    float       confidence_threshold = 0.25f;
    int         max_detections       = 100;
    // Preprocessing: pixel → (pixel * scale - mean) / std
    float preprocess_mean[3]  = {};              // {0,0,0} for YOLO; ImageNet for RF-DETR
    float preprocess_std[3]   = {1.f, 1.f, 1.f};
    float preprocess_scale    = 1.f / 255.f;
    bool  use_cuda_graph      = true;
};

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

    // TRT engine build settings — not model-specific.
    struct Inference {
        size_t workspace_mb  = 256;
        bool   fp16          = true;
        bool   int8          = false;
        std::string calibration_images_dir;
        std::string calibration_cache;
    } inference;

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
        float mouse_sensitivity  = 0.0f;
        float velocity_ema_alpha = 0.3f;
    } tracker;

    struct ActionTwo {
        uint16_t activation_key        = 0x06;  // VK_XBUTTON2
        float    sensitivity           = 1.0f;
        float    smoothing             = 0.15f;
        float    aim_point_y           = 0.25f;
        float    max_delta_per_cycle   = 50.0f;
        float    min_distance          = 3.0f;
        float    confidence_threshold  = 0.40f;
    } action_2;

    struct ActionThree {
        static constexpr int MAX_CLASSES = 8;

        uint16_t activation_key        = 0x06;  // VK_XBUTTON2
        float    sensitivity           = 1.0f;
        float    zoom_sensitivity      = 1.0f;
        float    fov                   = 90.0f;
        float    actual_fov            = 85.0f;
        float    scoped_fov            = 10.0f;
        float    yaw                   = 0.022f;
        float    pitch                 = 0.022f;
        int      monitor_width         = 2560;
        int      monitor_height        = 1440;
        bool     is_scoped             = false;
        float    confidence_threshold  = 0.40f;
        bool     do_click              = true;
        float    click_delay_ms        = 0.0f;
        float    extra_prediction_ms   = 0.0f;
        float    max_prediction_ms     = 50.0f;
        float    calibration_ema_alpha = 0.15f;

        int   target_priority[MAX_CLASSES] = {0};
        int   target_priority_count        = 1;
        float class_aim_point_y[MAX_CLASSES] = {0.35f, 0.5f};
        int   class_count                    = 2;
    } action_3;

    // Available model architectures for this profile.
    std::vector<ModelEntry> models;
    std::string             active_model;  // matches a ModelEntry::name

    std::vector<std::string> active_behaviors = {"action_1"};
    std::vector<std::string> class_names      = {"target"};

    // Returns the active model entry. Caller must ensure models is non-empty.
    const ModelEntry& activeModelEntry() const {
        for (const auto& m : models)
            if (m.name == active_model)
                return m;
        return models.front();
    }
};

std::string findDefaultProfile();
bool loadConfig(AppConfig& out);
bool loadConfig(const std::string& profile_path, AppConfig& out);

} // namespace sd
