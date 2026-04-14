#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d11.h>
#include <dxgi.h>
#include <cstdint>

#include "core/shared_state.h"

struct ImDrawList;

namespace sd {

struct GuiState;
struct AppConfig;

class GuiManager {
public:
    bool init(GuiState* state, AppConfig* config);
    void shutdown();
    bool processEvents();  // returns false if window closed
    void render();

    bool wantsStart() const { return wants_start_; }
    bool wantsStop()  const { return wants_stop_; }
    void clearFlags() { wants_start_ = wants_stop_ = false; }

    void setPipelineRunning(bool r) { pipeline_running_ = r; }

private:
    bool createWindow();
    bool initD3D11();
    void initImGui();
    void cleanupRenderTarget();
    void createRenderTarget();

    void renderStatsPanel();
    void renderControlPanel();
    void renderAction3Panel();
    void renderPreviewPanel();
    void drawOverlay(ImDrawList* draw_list, float preview_x, float preview_y,
                     float scale_x, float scale_y,
                     const DetectionResult& dets, const TrackerResult& trk);
    void saveKeybind(int slot, uint16_t vk);

    static LRESULT CALLBACK wndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam);

    GuiState*        gui_state_ = nullptr;
    AppConfig* config_    = nullptr;

    // Win32
    HWND hwnd_ = nullptr;

    // D3D11 (GUI's own device, separate from pipeline)
    ID3D11Device*            device_    = nullptr;
    ID3D11DeviceContext*     context_   = nullptr;
    IDXGISwapChain*          swapchain_ = nullptr;
    ID3D11RenderTargetView*  rtv_       = nullptr;

    // Preview texture (320x320 BGRA)
    ID3D11Texture2D*           preview_tex_ = nullptr;
    ID3D11ShaderResourceView*  preview_srv_ = nullptr;

    // GUI state
    bool pipeline_running_ = false;
    bool wants_start_      = false;
    bool wants_stop_       = false;
    int  selected_model_idx_ = 0;  // index into config_->models

    // Keybind capture
    bool     capturing_key_  = false;
    int      capture_target_ = -1;   // which keybind slot
    uint16_t pending_keys_[3] = {};  // [0]=action_1, [1]=action_2, [2]=action_3

    // Cached detection snapshot (GUI thread only)
    DetectionResult cached_dets_{};
    TrackerResult   cached_tracker_{};
};

} // namespace sd
