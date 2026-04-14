#include "gui/gui_manager.h"
#include "gui/gui_state.h"
#include "core/config.h"
#include "core/shared_state.h"

#include "imgui.h"
#include "imgui_impl_win32.h"
#include "imgui_impl_dx11.h"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>

// Forward declare the ImGui Win32 WndProc handler
extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(HWND hWnd, UINT msg, WPARAM wParam, LPARAM lParam);

namespace sd {

// ── VK code to human-readable name ────────────────────────────────

static const char* vkName(uint16_t vk) {
    switch (vk) {
        case VK_LBUTTON:   return "LMB";
        case VK_RBUTTON:   return "RMB";
        case VK_MBUTTON:   return "MMB";
        case VK_XBUTTON1:  return "XBUTTON1";
        case VK_XBUTTON2:  return "XBUTTON2";
        case VK_LSHIFT:    return "LSHIFT";
        case VK_RSHIFT:    return "RSHIFT";
        case VK_LCONTROL:  return "LCTRL";
        case VK_RCONTROL:  return "RCTRL";
        case VK_LMENU:     return "LALT";
        case VK_RMENU:     return "RALT";
        case VK_SPACE:     return "SPACE";
        case VK_TAB:       return "TAB";
        case VK_CAPITAL:   return "CAPS";
        case VK_ESCAPE:    return "ESC";
        default: {
            static thread_local char buf[16];
            if (vk >= 0x30 && vk <= 0x39) { buf[0] = static_cast<char>(vk); buf[1] = 0; return buf; }
            if (vk >= 0x41 && vk <= 0x5A) { buf[0] = static_cast<char>(vk); buf[1] = 0; return buf; }
            snprintf(buf, sizeof(buf), "0x%02X", vk);
            return buf;
        }
    }
}

// ── WndProc ────────────────────────────────────────────────────────

LRESULT CALLBACK GuiManager::wndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    if (ImGui_ImplWin32_WndProcHandler(hwnd, msg, wParam, lParam))
        return true;

    auto* self = reinterpret_cast<GuiManager*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));

    switch (msg) {
        case WM_SIZE:
            if (wParam != SIZE_MINIMIZED && self && self->device_) {
                self->cleanupRenderTarget();
                self->swapchain_->ResizeBuffers(0,
                    static_cast<UINT>(LOWORD(lParam)),
                    static_cast<UINT>(HIWORD(lParam)),
                    DXGI_FORMAT_UNKNOWN, 0);
                self->createRenderTarget();
            }
            return 0;
        case WM_DESTROY:
            PostQuitMessage(0);
            return 0;
    }
    return DefWindowProcW(hwnd, msg, wParam, lParam);
}

// ── Window + D3D11 + ImGui init ───────────────────────────────────

bool GuiManager::createWindow() {
    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.style = CS_CLASSDC;
    wc.lpfnWndProc = wndProc;
    wc.hInstance = GetModuleHandleW(nullptr);
    wc.lpszClassName = L"SD_GuiWindow";
    RegisterClassExW(&wc);

    hwnd_ = CreateWindowExW(0, wc.lpszClassName, L"screen-detect",
                            WS_OVERLAPPEDWINDOW,
                            100, 100, 900, 700,
                            nullptr, nullptr, wc.hInstance, nullptr);
    if (!hwnd_) return false;

    SetWindowLongPtrW(hwnd_, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(this));
    ShowWindow(hwnd_, SW_SHOWDEFAULT);
    UpdateWindow(hwnd_);
    return true;
}

bool GuiManager::initD3D11() {
    DXGI_SWAP_CHAIN_DESC sd{};
    sd.BufferCount = 2;
    sd.BufferDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sd.OutputWindow = hwnd_;
    sd.SampleDesc.Count = 1;
    sd.Windowed = TRUE;
    sd.SwapEffect = DXGI_SWAP_EFFECT_DISCARD;

    HRESULT hr = D3D11CreateDeviceAndSwapChain(
        nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0,
        nullptr, 0, D3D11_SDK_VERSION,
        &sd, &swapchain_, &device_, nullptr, &context_);
    if (FAILED(hr)) {
        std::printf("[GUI] D3D11CreateDeviceAndSwapChain failed: 0x%08lX\n", hr);
        return false;
    }

    createRenderTarget();

    // Preview texture: 320x320 BGRA, USAGE_DEFAULT + BIND_SHADER_RESOURCE
    D3D11_TEXTURE2D_DESC tex_desc{};
    tex_desc.Width = 320;
    tex_desc.Height = 320;
    tex_desc.MipLevels = 1;
    tex_desc.ArraySize = 1;
    tex_desc.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    tex_desc.SampleDesc.Count = 1;
    tex_desc.Usage = D3D11_USAGE_DEFAULT;
    tex_desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;

    hr = device_->CreateTexture2D(&tex_desc, nullptr, &preview_tex_);
    if (FAILED(hr)) {
        std::printf("[GUI] Preview texture creation failed: 0x%08lX\n", hr);
        return false;
    }

    D3D11_SHADER_RESOURCE_VIEW_DESC srv_desc{};
    srv_desc.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    srv_desc.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
    srv_desc.Texture2D.MipLevels = 1;

    hr = device_->CreateShaderResourceView(preview_tex_, &srv_desc, &preview_srv_);
    if (FAILED(hr)) {
        std::printf("[GUI] Preview SRV creation failed: 0x%08lX\n", hr);
        return false;
    }

    return true;
}

void GuiManager::initImGui() {
    ImGui::CreateContext();
    ImGui::StyleColorsDark();

    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;

    ImGui_ImplWin32_Init(hwnd_);
    ImGui_ImplDX11_Init(device_, context_);
}

void GuiManager::createRenderTarget() {
    ID3D11Texture2D* back_buffer = nullptr;
    swapchain_->GetBuffer(0, IID_PPV_ARGS(&back_buffer));
    if (back_buffer) {
        device_->CreateRenderTargetView(back_buffer, nullptr, &rtv_);
        back_buffer->Release();
    }
}

void GuiManager::cleanupRenderTarget() {
    if (rtv_) { rtv_->Release(); rtv_ = nullptr; }
}

// ── Public API ─────────────────────────────────────────────────────

bool GuiManager::init(GuiState* state, AppConfig* config) {
    gui_state_ = state;
    config_    = config;

    pending_keys_[0] = config->action_1.activation_key;
    pending_keys_[1] = config->action_2.activation_key;
    pending_keys_[2] = config->action_3.activation_key;

    // Find the index of the active model in the models list
    selected_model_idx_ = 0;
    for (int i = 0; i < static_cast<int>(config->models.size()); ++i) {
        if (config->models[i].name == config->active_model) {
            selected_model_idx_ = i;
            break;
        }
    }

    if (!createWindow()) return false;
    if (!initD3D11())    return false;
    initImGui();

    std::printf("[GUI] Window ready (900x700)\n");
    return true;
}

void GuiManager::shutdown() {
    ImGui_ImplDX11_Shutdown();
    ImGui_ImplWin32_Shutdown();
    ImGui::DestroyContext();

    if (preview_srv_) { preview_srv_->Release(); preview_srv_ = nullptr; }
    if (preview_tex_) { preview_tex_->Release(); preview_tex_ = nullptr; }
    cleanupRenderTarget();
    if (swapchain_) { swapchain_->Release(); swapchain_ = nullptr; }
    if (context_)   { context_->Release();   context_   = nullptr; }
    if (device_)    { device_->Release();    device_    = nullptr; }

    if (hwnd_) { DestroyWindow(hwnd_); hwnd_ = nullptr; }
    UnregisterClassW(L"SD_GuiWindow", GetModuleHandleW(nullptr));
}

bool GuiManager::processEvents() {
    MSG msg;
    while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
        if (msg.message == WM_QUIT)
            return false;
    }
    return true;
}

void GuiManager::render() {
    ImGui_ImplDX11_NewFrame();
    ImGui_ImplWin32_NewFrame();
    ImGui::NewFrame();

    renderStatsPanel();
    renderControlPanel();
    renderAction3Panel();
    renderPreviewPanel();

    ImGui::Render();

    const float clear_color[4] = { 0.06f, 0.06f, 0.06f, 1.00f };
    context_->OMSetRenderTargets(1, &rtv_, nullptr);
    context_->ClearRenderTargetView(rtv_, clear_color);
    ImGui_ImplDX11_RenderDrawData(ImGui::GetDrawData());

    swapchain_->Present(1, 0);  // vsync
}

// ── Stats Panel ────────────────────────────────────────────────────

void GuiManager::renderStatsPanel() {
    ImGui::SetNextWindowPos(ImVec2(10, 10), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(260, 220), ImGuiCond_FirstUseEver);
    ImGui::Begin("Statistics");

    uint32_t cap_fps  = gui_state_->stats.capture_fps.load(std::memory_order_relaxed);
    uint32_t inf_fps  = gui_state_->stats.infer_fps.load(std::memory_order_relaxed);
    float    inf_ms   = gui_state_->stats.infer_ms.load(std::memory_order_relaxed);
    int      det      = gui_state_->stats.det_count.load(std::memory_order_relaxed);
    int      tracks   = gui_state_->stats.track_count.load(std::memory_order_relaxed);
    auto     a_state  = static_cast<ActionState>(gui_state_->stats.action_state.load(std::memory_order_relaxed));
    int      triggers = gui_state_->stats.trigger_count.load(std::memory_order_relaxed);

    ImGui::Text("Capture FPS:   %u", cap_fps);
    ImGui::Text("Inference FPS: %u", inf_fps);
    ImGui::Text("Inference MS:  %.1f", inf_ms);
    ImGui::Text("Detections:    %d", det);
    ImGui::Text("Tracks:        %d", tracks);

    // Color-code action state
    ImVec4 state_color;
    switch (a_state) {
        case ActionState::IDLE:      state_color = ImVec4(0, 1, 0, 1);    break;
        case ActionState::ACTING:    state_color = ImVec4(1, 1, 0, 1);    break;
        case ActionState::COOLDOWN:  state_color = ImVec4(1, 0.6f, 0, 1); break;
        case ActionState::SETTLING:  state_color = ImVec4(1, 0, 0, 1);    break;
    }
    ImGui::TextColored(state_color, "State:         %s", actionStateName(a_state));
    ImGui::Text("Triggers:      %d", triggers);

    ImGui::End();
}

// ── Control Panel ──────────────────────────────────────────────────

void GuiManager::renderControlPanel() {
    ImGui::SetNextWindowPos(ImVec2(10, 240), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(260, 260), ImGuiCond_FirstUseEver);
    ImGui::Begin("Controls");

    // Start / Stop
    if (pipeline_running_) {
        if (ImGui::Button("Stop Pipeline", ImVec2(200, 30)))
            wants_stop_ = true;
    } else {
        if (ImGui::Button("Start Pipeline", ImVec2(200, 30)))
            wants_start_ = true;
    }

    ImGui::Separator();

    // Model architecture selector — disabled while pipeline is running
    ImGui::Text("Model");
    ImGui::BeginDisabled(pipeline_running_);
    if (!config_->models.empty()) {
        // Build label for current selection
        const char* current_label = config_->models[selected_model_idx_].name.c_str();
        if (ImGui::BeginCombo("##model", current_label)) {
            for (int i = 0; i < static_cast<int>(config_->models.size()); ++i) {
                bool is_selected = (i == selected_model_idx_);
                if (ImGui::Selectable(config_->models[i].name.c_str(), is_selected)) {
                    selected_model_idx_ = i;
                    gui_state_->pending_model_name = config_->models[i].name;
                }
                if (is_selected) ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }
    }
    ImGui::EndDisabled();

    ImGui::Separator();

    // Keybinds
    ImGui::Text("Keybinds");

    const char* labels[3] = { "Action 1", "Action 2", "Action 3" };
    for (int i = 0; i < 3; ++i) {
        ImGui::PushID(i);
        ImGui::Text("%s: %s", labels[i], vkName(pending_keys_[i]));
        ImGui::SameLine();

        bool is_capturing = capturing_key_ && capture_target_ == i;

        if (is_capturing) {
            ImGui::TextColored(ImVec4(1, 1, 0, 1), "Press a key...");

            // Scan for key press (skip LMB/RMB to avoid accidental binds)
            for (int vk = 3; vk < 256; ++vk) {
                if (vk == VK_ESCAPE) {
                    if (GetAsyncKeyState(vk) & 0x8000) {
                        capturing_key_ = false;
                        break;
                    }
                    continue;
                }
                if (GetAsyncKeyState(vk) & 0x8000) {
                    pending_keys_[i] = static_cast<uint16_t>(vk);
                    saveKeybind(i, pending_keys_[i]);
                    capturing_key_ = false;
                    break;
                }
            }
        } else {
            bool disabled = pipeline_running_;
            if (disabled) ImGui::BeginDisabled();
            if (ImGui::SmallButton("Rebind")) {
                capturing_key_  = true;
                capture_target_ = i;
            }
            if (disabled) ImGui::EndDisabled();
        }

        ImGui::PopID();
    }

    ImGui::Separator();

    // Preview toggle
    bool preview_on = gui_state_->preview_enabled.load(std::memory_order_relaxed);
    if (ImGui::Checkbox("Show Preview", &preview_on))
        gui_state_->preview_enabled.store(preview_on, std::memory_order_relaxed);

    ImGui::End();
}

// ── Keybind persistence ───────────────────────────────────────────

static const char* vkToJsonName(uint16_t vk) {
    switch (vk) {
        case VK_LBUTTON:   return "VK_LBUTTON";
        case VK_RBUTTON:   return "VK_RBUTTON";
        case VK_MBUTTON:   return "VK_MBUTTON";
        case VK_XBUTTON1:  return "VK_XBUTTON1";
        case VK_XBUTTON2:  return "VK_XBUTTON2";
        case VK_LSHIFT:    return "VK_SHIFT";
        case VK_RSHIFT:    return "VK_SHIFT";
        case VK_LCONTROL:  return "VK_CONTROL";
        case VK_RCONTROL:  return "VK_CONTROL";
        case VK_LMENU:     return "VK_MENU";
        case VK_RMENU:     return "VK_MENU";
        case VK_CAPITAL:   return "VK_CAPITAL";
        case VK_SPACE:     return "VK_SPACE";
        default:           return nullptr;  // use numeric
    }
}

void GuiManager::saveKeybind(int slot, uint16_t vk) {
    // Update live config
    if (slot == 0)      config_->action_1.activation_key = vk;
    else if (slot == 1) config_->action_2.activation_key = vk;
    else                config_->action_3.activation_key = vk;

    // Write to behavior JSON
    const char* filenames[3] = { "action_1.json", "action_2.json", "action_3.json" };
    const char* filename = filenames[slot];
    auto path = std::filesystem::path(config_->profile_path) / "behaviors" / filename;

    nlohmann::json j;
    if (std::filesystem::exists(path)) {
        try {
            std::ifstream f(path);
            f >> j;
        } catch (...) {}
    }

    const char* name = vkToJsonName(vk);
    if (name)
        j["activation_key"] = name;
    else
        j["activation_key"] = vk;

    try {
        std::ofstream f(path);
        f << j.dump(4) << std::endl;
        std::printf("[GUI] Saved keybind for %s: %s\n", filename, vkName(vk));
    } catch (const std::exception& e) {
        std::printf("[GUI] Failed to save %s: %s\n", filename, e.what());
    }
}

// ── Action 3 Settings Panel ───────────────────────────────────────

void GuiManager::renderAction3Panel() {
    ImGui::SetNextWindowPos(ImVec2(10, 510), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(260, 420), ImGuiCond_FirstUseEver);
    ImGui::Begin("Action 3 - Flick");

    auto& a3 = config_->action_3;
    bool changed = false;

    changed |= ImGui::SliderFloat("Sensitivity", &a3.sensitivity, 0.1f, 10.0f, "%.2f");
    changed |= ImGui::SliderFloat("Zoom Sens", &a3.zoom_sensitivity, 0.1f, 10.0f, "%.2f");
    changed |= ImGui::SliderFloat("FOV", &a3.fov, 10.0f, 170.0f, "%.1f");
    changed |= ImGui::SliderFloat("Actual FOV", &a3.actual_fov, 10.0f, 170.0f, "%.1f");
    changed |= ImGui::SliderFloat("Scoped FOV", &a3.scoped_fov, 1.0f, 90.0f, "%.1f");
    changed |= ImGui::SliderFloat("Yaw", &a3.yaw, 0.001f, 0.1f, "%.4f");
    changed |= ImGui::SliderFloat("Pitch", &a3.pitch, 0.001f, 0.1f, "%.4f");

    ImGui::Separator();
    ImGui::Text("Class Targeting");

    // Target priority order (drag to reorder not trivial in imgui, use up/down)
    for (int i = 0; i < a3.target_priority_count; ++i) {
        ImGui::PushID(100 + i);
        char label[64];
        const char* cls_name = (a3.target_priority[i] >= 0 &&
                                a3.target_priority[i] < static_cast<int>(config_->class_names.size()))
                               ? config_->class_names[a3.target_priority[i]].c_str() : "?";
        snprintf(label, sizeof(label), "#%d: %s (class %d)", i + 1, cls_name, a3.target_priority[i]);
        ImGui::Text("%s", label);
        if (i > 0) {
            ImGui::SameLine();
            if (ImGui::SmallButton("Up")) {
                std::swap(a3.target_priority[i], a3.target_priority[i - 1]);
                changed = true;
            }
        }
        if (i < a3.target_priority_count - 1) {
            ImGui::SameLine();
            if (ImGui::SmallButton("Down")) {
                std::swap(a3.target_priority[i], a3.target_priority[i + 1]);
                changed = true;
            }
        }
        ImGui::PopID();
    }

    // Per-class aim point Y
    ImGui::Separator();
    ImGui::Text("Per-Class Aim Point Y");
    for (int i = 0; i < a3.class_count; ++i) {
        char label[64];
        const char* cls_name = (i < static_cast<int>(config_->class_names.size()))
                               ? config_->class_names[i].c_str() : "?";
        snprintf(label, sizeof(label), "Class %d (%s)", i, cls_name);
        changed |= ImGui::SliderFloat(label, &a3.class_aim_point_y[i], 0.0f, 1.0f, "%.2f");
    }

    ImGui::Separator();
    changed |= ImGui::InputInt("Monitor Width", &a3.monitor_width, 1, 100);
    changed |= ImGui::InputInt("Monitor Height", &a3.monitor_height, 1, 100);
    changed |= ImGui::Checkbox("Scoped", &a3.is_scoped);
    changed |= ImGui::SliderFloat("Confidence", &a3.confidence_threshold, 0.0f, 1.0f, "%.2f");
    changed |= ImGui::Checkbox("Click After Flick", &a3.do_click);
    if (a3.do_click)
        changed |= ImGui::SliderFloat("Click Delay (ms)", &a3.click_delay_ms, 0.0f, 200.0f, "%.1f ms");

    ImGui::Separator();
    ImGui::Text("Prediction");
    changed |= ImGui::SliderFloat("Extra Prediction (ms)", &a3.extra_prediction_ms, 0.0f, 50.0f, "%.1f");
    changed |= ImGui::SliderFloat("Max Prediction (ms)", &a3.max_prediction_ms, 5.0f, 100.0f, "%.1f");
    changed |= ImGui::SliderFloat("Calibration Rate", &a3.calibration_ema_alpha, 0.01f, 0.5f, "%.2f");
    if (gui_state_) {
        float cal = gui_state_->calibrated_prediction_ms.load(std::memory_order_relaxed);
        ImGui::Text("Calibrated: %.1f ms", cal);
    }

    if (changed) {
        // Save to action_3.json
        auto path = std::filesystem::path(config_->profile_path) / "behaviors" / "action_3.json";

        nlohmann::json j;
        if (std::filesystem::exists(path)) {
            try {
                std::ifstream f(path);
                f >> j;
            } catch (...) {}
        }

        const char* key_name = vkToJsonName(a3.activation_key);
        if (key_name) j["activation_key"] = key_name;
        else          j["activation_key"] = a3.activation_key;

        j["sensitivity"]          = a3.sensitivity;
        j["zoom_sensitivity"]     = a3.zoom_sensitivity;
        j["fov"]                  = a3.fov;
        j["actual_fov"]           = a3.actual_fov;
        j["scoped_fov"]           = a3.scoped_fov;
        j["yaw"]                  = a3.yaw;
        j["pitch"]                = a3.pitch;
        j["target_priority"] = nlohmann::json::array();
        for (int i = 0; i < a3.target_priority_count; ++i)
            j["target_priority"].push_back(a3.target_priority[i]);
        j["class_aim_points_y"] = nlohmann::json::array();
        for (int i = 0; i < a3.class_count; ++i)
            j["class_aim_points_y"].push_back(a3.class_aim_point_y[i]);
        j["monitor_width"]        = a3.monitor_width;
        j["monitor_height"]       = a3.monitor_height;
        j["is_scoped"]            = a3.is_scoped;
        j["confidence_threshold"] = a3.confidence_threshold;
        j["do_click"]             = a3.do_click;
        j["click_delay_ms"]       = a3.click_delay_ms;
        j["extra_prediction_ms"]  = a3.extra_prediction_ms;
        j["max_prediction_ms"]    = a3.max_prediction_ms;
        j["calibration_ema_alpha"] = a3.calibration_ema_alpha;

        try {
            std::ofstream f(path);
            f << j.dump(4) << std::endl;
        } catch (const std::exception& e) {
            std::printf("[GUI] Failed to save action_3.json: %s\n", e.what());
        }
    }

    ImGui::End();
}

// ── Preview Panel + Bounding Box Overlay ──────────────────────────

void GuiManager::renderPreviewPanel() {
    ImGui::SetNextWindowPos(ImVec2(280, 10), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(350, 400), ImGuiCond_FirstUseEver);
    ImGui::Begin("Preview");

    if (!gui_state_->preview_enabled.load(std::memory_order_relaxed)) {
        ImGui::TextDisabled("Preview disabled");
        ImGui::End();
        return;
    }

    // Consume preview frame from TripleBuffer (GUI is the sole consumer)
    if (gui_state_->preview.consume()) {
        const auto& pf = gui_state_->preview.readBuffer();
        context_->UpdateSubresource(preview_tex_, 0, nullptr,
                                    pf.pixels, PreviewFrame::STRIDE, 0);
    }

    // Display preview image
    ImVec2 preview_pos = ImGui::GetCursorScreenPos();
    ImGui::Image(reinterpret_cast<ImTextureID>(preview_srv_),
                 ImVec2(static_cast<float>(PreviewFrame::WIDTH),
                        static_cast<float>(PreviewFrame::HEIGHT)));

    // Read detection snapshot via seq-lock (non-blocking)
    {
        auto& snap = gui_state_->detection_snap;
        uint32_t seq1 = snap.sequence.load(std::memory_order_acquire);
        if (!(seq1 & 1)) {  // even = not writing
            DetectionResult dets = snap.detections;
            TrackerResult   trk  = snap.tracker;
            uint32_t seq2 = snap.sequence.load(std::memory_order_acquire);
            if (seq1 == seq2) {
                cached_dets_    = dets;
                cached_tracker_ = trk;
            }
        }
    }

    // Draw bounding box overlay on GUI thread
    if (config_) {
        float scale_x = static_cast<float>(PreviewFrame::WIDTH)  / config_->capture.region_width;
        float scale_y = static_cast<float>(PreviewFrame::HEIGHT) / config_->capture.region_height;
        ImDrawList* draw_list = ImGui::GetWindowDrawList();
        drawOverlay(draw_list, preview_pos.x, preview_pos.y,
                    scale_x, scale_y, cached_dets_, cached_tracker_);
    }

    ImGui::End();
}

void GuiManager::drawOverlay(ImDrawList* dl, float px, float py,
                              float sx, float sy,
                              const DetectionResult& dets,
                              const TrackerResult& trk) {
    // Detection boxes (green)
    for (int i = 0; i < dets.count; ++i) {
        const auto& d = dets.detections[i];
        float x1 = px + (d.x1 - config_->capture.region_x) * sx;
        float y1 = py + (d.y1 - config_->capture.region_y) * sy;
        float x2 = px + (d.x2 - config_->capture.region_x) * sx;
        float y2 = py + (d.y2 - config_->capture.region_y) * sy;

        ImU32 color = IM_COL32(0, 255, 0, 200);
        dl->AddRect(ImVec2(x1, y1), ImVec2(x2, y2), color, 0, 0, 2.0f);

        char label[64];
        int cls = d.class_id;
        const char* name = (cls >= 0 && cls < static_cast<int>(config_->class_names.size()))
                           ? config_->class_names[cls].c_str() : "?";
        snprintf(label, sizeof(label), "%s %.0f%%", name, d.confidence * 100);
        dl->AddText(ImVec2(x1, y1 - 14), color, label);
    }

    // Tracked object predictions (cyan dots)
    for (int i = 0; i < trk.count; ++i) {
        const auto& t = trk.tracks[i];
        float cx = px + (t.pred_cx - config_->capture.region_x) * sx;
        float cy = py + (t.pred_cy - config_->capture.region_y) * sy;
        dl->AddCircleFilled(ImVec2(cx, cy), 3.0f, IM_COL32(0, 255, 255, 200));

        char tid[16];
        snprintf(tid, sizeof(tid), "#%u", t.track_id);
        dl->AddText(ImVec2(cx + 5, cy - 7), IM_COL32(0, 255, 255, 180), tid);
    }
}

} // namespace sd
