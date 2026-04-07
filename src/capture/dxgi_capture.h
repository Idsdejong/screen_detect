#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <d3d11.h>
#include <dxgi1_2.h>
#include <cstdint>
#include <string>

namespace sd {

// Region of interest within the desktop to capture.
struct CaptureRegion {
    uint32_t x = 0, y = 0;      // top-left corner in desktop pixels
    uint32_t width = 0, height = 0;

    // Convenience: create a centered region on the given desktop size.
    static CaptureRegion centered(uint32_t desktop_w, uint32_t desktop_h,
                                  uint32_t region_w, uint32_t region_h) {
        return {
            (desktop_w - region_w) / 2,
            (desktop_h - region_h) / 2,
            region_w, region_h
        };
    }

    // Full desktop.
    static CaptureRegion full(uint32_t w, uint32_t h) { return { 0, 0, w, h }; }
};

class DxgiCapture {
public:
    struct OutputInfo {
        std::wstring name;
        uint32_t width  = 0;
        uint32_t height = 0;
    };

    ~DxgiCapture() { shutdown(); }

    bool init(ID3D11Device* device, uint32_t output_index = 0);
    void shutdown();

    const OutputInfo& outputInfo() const { return output_info_; }
    uint32_t width()  const { return output_info_.width; }
    uint32_t height() const { return output_info_.height; }

    // Acquire the next desktop frame. timeout_ms=0 means non-blocking.
    bool acquireFrame(uint32_t timeout_ms = 100);
    void releaseFrame();

    // Copy the full acquired desktop texture to dest.
    void copyTo(ID3D11Texture2D* dest);

    // Copy only a sub-region of the desktop to dest.
    // dest must be sized to match region.width x region.height.
    void copyRegionTo(ID3D11Texture2D* dest, const CaptureRegion& region);

    int64_t frameTimestamp() const { return frame_timestamp_; }
    bool needsReinit() const { return needs_reinit_; }

private:
    ID3D11Device*           device_       = nullptr;
    ID3D11DeviceContext*    context_      = nullptr;
    IDXGIOutputDuplication* duplication_  = nullptr;
    ID3D11Texture2D*        acquired_tex_ = nullptr;

    OutputInfo output_info_{};
    int64_t    frame_timestamp_ = 0;
    bool       frame_acquired_  = false;
    bool       needs_reinit_    = false;
};

} // namespace sd
