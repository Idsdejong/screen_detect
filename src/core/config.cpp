#include "core/config.h"

#include <filesystem>
#include <fstream>
#include <cstdio>
#include <nlohmann/json.hpp>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace sd {

static uint16_t parseVkName(const std::string& name) {
    if (name == "VK_XBUTTON2")  return 0x06;
    if (name == "VK_XBUTTON1")  return 0x05;
    if (name == "VK_LBUTTON")   return 0x01;
    if (name == "VK_RBUTTON")   return 0x02;
    if (name == "VK_MBUTTON")   return 0x04;
    if (name == "VK_SHIFT")     return 0x10;
    if (name == "VK_CONTROL")   return 0x11;
    if (name == "VK_MENU")      return 0x12;  // Alt
    if (name == "VK_CAPITAL")   return 0x14;
    if (name == "VK_SPACE")     return 0x20;
    // Numeric fallback
    try { return static_cast<uint16_t>(std::stoi(name, nullptr, 0)); }
    catch (...) {}
    return 0x06; // default
}

std::string findDefaultProfile() {
    for (const char* base : {"profiles", "../profiles", "../../profiles"}) {
        if (!fs::is_directory(base)) continue;
        for (auto& entry : fs::directory_iterator(base)) {
            if (!entry.is_directory()) continue;
            auto profile_json = entry.path() / "profile.json";
            if (fs::exists(profile_json))
                return fs::canonical(entry.path()).string();
        }
    }
    return {};
}

bool loadConfig(AppConfig& out) {
    std::string path = findDefaultProfile();
    if (path.empty()) {
        std::printf("[Config] No profile found in profiles/\n");
        return false;
    }
    return loadConfig(path, out);
}

bool loadConfig(const std::string& profile_path, AppConfig& out) {
    out.profile_path = profile_path;

    auto profile_json_path = fs::path(profile_path) / "profile.json";
    if (!fs::exists(profile_json_path)) {
        std::printf("[Config] Missing %s\n", profile_json_path.string().c_str());
        return false;
    }

    json j;
    try {
        std::ifstream f(profile_json_path);
        f >> j;
    } catch (const std::exception& e) {
        std::printf("[Config] Failed to parse %s: %s\n",
                    profile_json_path.string().c_str(), e.what());
        return false;
    }

    if (j.contains("name"))
        out.profile_name = j["name"].get<std::string>();

    // Inference
    if (j.contains("model")) {
        auto rel = j["model"].get<std::string>();
        auto abs = fs::path(profile_path) / rel;
        out.inference.onnx_path = fs::exists(abs) ? fs::canonical(abs).string() : abs.string();
    }
    if (j.contains("model_input_size") && j["model_input_size"].is_array()) {
        out.inference.model_width  = j["model_input_size"][0].get<int>();
        out.inference.model_height = j["model_input_size"][1].get<int>();
    }
    if (j.contains("fp16"))
        out.inference.fp16 = j["fp16"].get<bool>();
    if (j.contains("int8"))
        out.inference.int8 = j["int8"].get<bool>();
    if (j.contains("workspace_mb"))
        out.inference.workspace_mb = j["workspace_mb"].get<size_t>();
    if (j.contains("use_cuda_graph"))
        out.inference.use_cuda_graph = j["use_cuda_graph"].get<bool>();
    if (j.contains("calibration_images_dir")) {
        auto rel = j["calibration_images_dir"].get<std::string>();
        auto abs = fs::path(profile_path) / rel;
        out.inference.calibration_images_dir = fs::exists(abs) ? fs::canonical(abs).string() : abs.string();
    }
    if (j.contains("calibration_cache")) {
        auto rel = j["calibration_cache"].get<std::string>();
        auto abs = fs::path(profile_path) / rel;
        out.inference.calibration_cache = abs.string();
    }

    // Postprocessor
    if (j.contains("postprocessor"))
        out.postprocess.type = j["postprocessor"].get<std::string>();
    if (j.contains("use_gpu_nms"))
        out.postprocess.use_gpu_nms = j["use_gpu_nms"].get<bool>();

    // Detection region
    if (j.contains("detection_region")) {
        auto& dr = j["detection_region"];
        if (dr.contains("width"))            out.capture.region_width     = dr["width"].get<uint32_t>();
        if (dr.contains("height"))           out.capture.region_height    = dr["height"].get<uint32_t>();
        if (dr.contains("center_on_screen")) out.capture.center_on_screen = dr["center_on_screen"].get<bool>();
        if (dr.contains("x"))               out.capture.region_x = dr["x"].get<uint32_t>();
        if (dr.contains("y"))               out.capture.region_y = dr["y"].get<uint32_t>();
    }

    // Behaviors list
    if (j.contains("behaviors") && j["behaviors"].is_array())
        out.active_behaviors = j["behaviors"].get<std::vector<std::string>>();

    // Class names
    if (j.contains("class_names") && j["class_names"].is_array())
        out.class_names = j["class_names"].get<std::vector<std::string>>();

    // Load per-behavior JSON configs
    auto tb_json_path = fs::path(profile_path) / "behaviors" / "action_1.json";
    if (fs::exists(tb_json_path)) {
        try {
            json tb;
            std::ifstream f(tb_json_path);
            f >> tb;

            if (tb.contains("activation_key")) {
                auto& v = tb["activation_key"];
                if (v.is_string())
                    out.action_1.activation_key = parseVkName(v.get<std::string>());
                else
                    out.action_1.activation_key = v.get<uint16_t>();
            }
            if (tb.contains("fire_delay_ms"))
                out.action_1.fire_delay_ms = tb["fire_delay_ms"].get<float>();
            if (tb.contains("fire_delay_jitter_ms"))
                out.action_1.fire_jitter_ms = tb["fire_delay_jitter_ms"].get<float>();
            if (tb.contains("click_duration_ms"))
                out.action_1.click_duration_ms = tb["click_duration_ms"].get<float>();
            if (tb.contains("click_jitter_ms"))
                out.action_1.click_jitter_ms = tb["click_jitter_ms"].get<float>();
            if (tb.contains("confidence_threshold"))
                out.action_1.confidence_threshold = tb["confidence_threshold"].get<float>();
        } catch (const std::exception& e) {
            std::printf("[Config] Warning: failed to parse %s: %s\n",
                        tb_json_path.string().c_str(), e.what());
        }
    }

    // Tracker config
    if (j.contains("tracker")) {
        auto& t = j["tracker"];
        if (t.contains("enabled"))            out.tracker.enabled = t["enabled"].get<bool>();
        if (t.contains("max_lost_frames"))    out.tracker.max_lost_frames = t["max_lost_frames"].get<int>();
        if (t.contains("history_length"))     out.tracker.history_length = t["history_length"].get<int>();
        if (t.contains("iou_threshold"))      out.tracker.iou_threshold = t["iou_threshold"].get<float>();
        if (t.contains("mouse_sensitivity"))  out.tracker.mouse_sensitivity = t["mouse_sensitivity"].get<float>();
        if (t.contains("velocity_ema_alpha")) out.tracker.velocity_ema_alpha = t["velocity_ema_alpha"].get<float>();
    }

    // action 2 behavior config
    auto aa_json_path = fs::path(profile_path) / "behaviors" / "action_2.json";
    if (fs::exists(aa_json_path)) {
        try {
            json aa;
            std::ifstream f(aa_json_path);
            f >> aa;

            if (aa.contains("activation_key")) {
                auto& v = aa["activation_key"];
                out.action_2.activation_key = v.is_string()
                    ? parseVkName(v.get<std::string>()) : v.get<uint16_t>();
            }
            if (aa.contains("sensitivity"))
                out.action_2.sensitivity = aa["sensitivity"].get<float>();
            if (aa.contains("smoothing"))
                out.action_2.smoothing = aa["smoothing"].get<float>();
            if (aa.contains("aim_point_y"))
                out.action_2.aim_point_y = aa["aim_point_y"].get<float>();
            if (aa.contains("max_delta_per_cycle"))
                out.action_2.max_delta_per_cycle = aa["max_delta_per_cycle"].get<float>();
            if (aa.contains("min_distance"))
                out.action_2.min_distance = aa["min_distance"].get<float>();
            if (aa.contains("confidence_threshold"))
                out.action_2.confidence_threshold = aa["confidence_threshold"].get<float>();
        } catch (const std::exception& e) {
            std::printf("[Config] Warning: failed to parse %s: %s\n",
                        aa_json_path.string().c_str(), e.what());
        }
    }

    std::printf("[Config] Loaded profile: %s (%s)\n",
                out.profile_name.c_str(), out.profile_path.c_str());
    return true;
}

} // namespace sd
