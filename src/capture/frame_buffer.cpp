#include "capture/frame_buffer.h"
#include <cstdio>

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

void FrameBuffer::shutdown() {
    for (int i = 0; i < BUFFER_COUNT; ++i) {
        if (textures_[i]) { textures_[i]->Release(); textures_[i] = nullptr; }
    }
    sequence_counter_ = 0;
}

} // namespace sd
