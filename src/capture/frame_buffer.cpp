#include "capture/frame_buffer.h"
#include "gui/gui_state.h"
#include <cstdio>
#include <cstring>

namespace sd {

bool FrameBuffer::init(ID3D11Device* device, uint32_t width, uint32_t height, DXGI_FORMAT format) {
    D3D11_TEXTURE2D_DESC desc{};
    desc.Width            = width;
    desc.Height           = height;
    desc.MipLevels        = 1;
    desc.ArraySize        = 1;
    desc.Format           = format;
    desc.SampleDesc.Count = 1;
    desc.Usage            = D3D11_USAGE_DEFAULT;
    desc.BindFlags        = 0;
    desc.CPUAccessFlags   = 0;
    desc.MiscFlags        = 0;

    for (int i = 0; i < BUFFER_COUNT; ++i) {
        HRESULT hr = device->CreateTexture2D(&desc, nullptr, &textures_[i]);
        if (FAILED(hr)) {
            std::printf("[FrameBuffer] CreateTexture2D[%d] failed: 0x%08lX\n", i, hr);
            shutdown();
            return false;
        }
    }

    std::printf("[FrameBuffer] Created %d textures (%ux%u)\n", BUFFER_COUNT, width, height);
    return true;
}

bool FrameBuffer::initPreview(ID3D11Device* device, uint32_t width, uint32_t height) {
    src_width_  = width;
    src_height_ = height;

    D3D11_TEXTURE2D_DESC desc{};
    desc.Width            = width;
    desc.Height           = height;
    desc.MipLevels        = 1;
    desc.ArraySize        = 1;
    desc.Format           = DXGI_FORMAT_B8G8R8A8_UNORM;
    desc.SampleDesc.Count = 1;
    desc.Usage            = D3D11_USAGE_STAGING;
    desc.CPUAccessFlags   = D3D11_CPU_ACCESS_READ;

    HRESULT hr = device->CreateTexture2D(&desc, nullptr, &staging_tex_);
    if (FAILED(hr)) {
        std::printf("[FrameBuffer] Staging texture failed: 0x%08lX\n", hr);
        return false;
    }
    std::printf("[FrameBuffer] Preview staging texture ready (%ux%u)\n", width, height);
    return true;
}

void FrameBuffer::shutdownPreview() {
    if (staging_tex_) { staging_tex_->Release(); staging_tex_ = nullptr; }
}

bool FrameBuffer::generatePreview(ID3D11DeviceContext* ctx, PreviewFrame& out) {
    if (!staging_tex_) return false;

    // Copy current write texture to staging
    ctx->CopyResource(staging_tex_, textures_[buffer_.writeIndex()]);

    D3D11_MAPPED_SUBRESOURCE mapped{};
    HRESULT hr = ctx->Map(staging_tex_, 0, D3D11_MAP_READ, 0, &mapped);
    if (FAILED(hr)) return false;

    // CPU 2:1 nearest-neighbor downscale to 320x320
    const int dst_w = PreviewFrame::WIDTH;
    const int dst_h = PreviewFrame::HEIGHT;
    const int step_x = static_cast<int>(src_width_)  / dst_w;
    const int step_y = static_cast<int>(src_height_) / dst_h;
    const auto* src = static_cast<const uint8_t*>(mapped.pData);

    for (int dy = 0; dy < dst_h; ++dy) {
        const auto* src_row = src + static_cast<size_t>(dy * step_y) * mapped.RowPitch;
        auto* dst_row = out.pixels + dy * PreviewFrame::STRIDE;
        for (int dx = 0; dx < dst_w; ++dx) {
            std::memcpy(dst_row + dx * 4, src_row + dx * step_x * 4, 4);
        }
    }

    ctx->Unmap(staging_tex_, 0);
    return true;
}

void FrameBuffer::shutdown() {
    shutdownPreview();
    for (int i = 0; i < BUFFER_COUNT; ++i) {
        if (textures_[i]) { textures_[i]->Release(); textures_[i] = nullptr; }
    }
    sequence_counter_ = 0;
}

} // namespace sd
