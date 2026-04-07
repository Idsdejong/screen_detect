#include "capture/dxgi_capture.h"
#include <cstdio>

#pragma comment(lib, "dxgi.lib")

namespace sd {

bool DxgiCapture::init(ID3D11Device* device, uint32_t output_index) {
    device_ = device;
    device_->GetImmediateContext(&context_);

    IDXGIDevice* dxgi_device = nullptr;
    HRESULT hr = device_->QueryInterface(__uuidof(IDXGIDevice), reinterpret_cast<void**>(&dxgi_device));
    if (FAILED(hr)) {
        std::printf("[DxgiCapture] QueryInterface(IDXGIDevice) failed: 0x%08lX\n", hr);
        return false;
    }

    IDXGIAdapter* adapter = nullptr;
    hr = dxgi_device->GetAdapter(&adapter);
    dxgi_device->Release();
    if (FAILED(hr)) {
        std::printf("[DxgiCapture] GetAdapter failed: 0x%08lX\n", hr);
        return false;
    }

    IDXGIOutput* output = nullptr;
    hr = adapter->EnumOutputs(output_index, &output);
    adapter->Release();
    if (FAILED(hr)) {
        std::printf("[DxgiCapture] EnumOutputs(%u) failed: 0x%08lX\n", output_index, hr);
        return false;
    }

    DXGI_OUTPUT_DESC out_desc{};
    output->GetDesc(&out_desc);
    output_info_.name   = out_desc.DeviceName;
    output_info_.width  = static_cast<uint32_t>(out_desc.DesktopCoordinates.right  - out_desc.DesktopCoordinates.left);
    output_info_.height = static_cast<uint32_t>(out_desc.DesktopCoordinates.bottom - out_desc.DesktopCoordinates.top);

    IDXGIOutput1* output1 = nullptr;
    hr = output->QueryInterface(__uuidof(IDXGIOutput1), reinterpret_cast<void**>(&output1));
    output->Release();
    if (FAILED(hr)) {
        std::printf("[DxgiCapture] QueryInterface(IDXGIOutput1) failed: 0x%08lX\n", hr);
        return false;
    }

    hr = output1->DuplicateOutput(device_, &duplication_);
    output1->Release();
    if (FAILED(hr)) {
        std::printf("[DxgiCapture] DuplicateOutput failed: 0x%08lX\n", hr);
        return false;
    }

    std::printf("[DxgiCapture] Initialized on %ls (%ux%u)\n",
                output_info_.name.c_str(), output_info_.width, output_info_.height);
    return true;
}

void DxgiCapture::shutdown() {
    if (frame_acquired_) releaseFrame();
    if (duplication_) { duplication_->Release(); duplication_ = nullptr; }
    if (context_)     { context_->Release();     context_     = nullptr; }
    device_ = nullptr;
    needs_reinit_ = false;
}

bool DxgiCapture::acquireFrame(uint32_t timeout_ms) {
    if (!duplication_) return false;
    if (frame_acquired_) releaseFrame();

    IDXGIResource* resource = nullptr;
    DXGI_OUTDUPL_FRAME_INFO frame_info{};
    HRESULT hr = duplication_->AcquireNextFrame(timeout_ms, &frame_info, &resource);

    if (hr == DXGI_ERROR_WAIT_TIMEOUT) return false;

    if (hr == DXGI_ERROR_ACCESS_LOST) {
        std::printf("[DxgiCapture] Access lost\n");
        needs_reinit_ = true;
        return false;
    }

    if (FAILED(hr)) {
        std::printf("[DxgiCapture] AcquireNextFrame failed: 0x%08lX\n", hr);
        return false;
    }

    hr = resource->QueryInterface(__uuidof(ID3D11Texture2D),
                                  reinterpret_cast<void**>(&acquired_tex_));
    resource->Release();
    if (FAILED(hr)) {
        std::printf("[DxgiCapture] QI to ID3D11Texture2D failed: 0x%08lX\n", hr);
        duplication_->ReleaseFrame();
        return false;
    }

    if (frame_info.LastPresentTime.QuadPart != 0)
        frame_timestamp_ = frame_info.LastPresentTime.QuadPart;

    frame_acquired_ = true;
    return true;
}

void DxgiCapture::releaseFrame() {
    if (!frame_acquired_) return;
    if (acquired_tex_) { acquired_tex_->Release(); acquired_tex_ = nullptr; }
    if (duplication_)    duplication_->ReleaseFrame();
    frame_acquired_ = false;
}

void DxgiCapture::copyTo(ID3D11Texture2D* dest) {
    if (!frame_acquired_ || !acquired_tex_ || !context_) return;
    context_->CopyResource(dest, acquired_tex_);
}

void DxgiCapture::copyRegionTo(ID3D11Texture2D* dest, const CaptureRegion& region) {
    if (!frame_acquired_ || !acquired_tex_ || !context_) return;

    D3D11_BOX box{};
    box.left   = region.x;
    box.top    = region.y;
    box.front  = 0;
    box.right  = region.x + region.width;
    box.bottom = region.y + region.height;
    box.back   = 1;

    context_->CopySubresourceRegion(dest, 0, 0, 0, 0, acquired_tex_, 0, &box);
}

} // namespace sd
