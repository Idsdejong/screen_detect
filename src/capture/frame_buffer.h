#pragma once

#include <d3d11.h>
#include <dxgi.h>
#include <cstdint>

#include "core/triple_buffer.h"

namespace sd {

struct PreviewFrame;

struct FrameMetadata {
    int64_t  qpc_timestamp = 0;
    uint32_t width         = 0;
    uint32_t height        = 0;
    uint32_t sequence      = 0;  // monotonic counter, incremented on each publish
};

// Triple-buffered ring of GPU textures for the capture pipeline.
// The producer (capture thread) writes into writeTexture(), then calls publish().
// The consumer (inference thread) calls consume(), then reads readTexture().
class FrameBuffer {
public:
    static constexpr int BUFFER_COUNT = 3;

    ~FrameBuffer() { shutdown(); }

    bool init(ID3D11Device* device, uint32_t width, uint32_t height,
              DXGI_FORMAT format = DXGI_FORMAT_B8G8R8A8_UNORM);
    void shutdown();

    // --- Producer side ---
    ID3D11Texture2D* writeTexture()   { return textures_[buffer_.writeIndex()]; }
    FrameMetadata&   writeMetadata()  { return buffer_.writeBuffer(); }
    void publish() {
        buffer_.writeBuffer().sequence = ++sequence_counter_;
        buffer_.publish();
    }

    // --- Consumer side ---
    bool                   consume()      { return buffer_.consume(); }
    ID3D11Texture2D*       readTexture()  { return textures_[buffer_.readIndex()]; }
    const FrameMetadata&   readMetadata() const { return buffer_.readBuffer(); }
    int                    readIndex()    const { return buffer_.readIndex(); }

    // Direct texture access by slot index (for CUDA registration at startup).
    ID3D11Texture2D* texture(int index) const { return textures_[index]; }

    // --- Preview (GUI) ---
    bool initPreview(ID3D11Device* device, uint32_t width, uint32_t height);
    void shutdownPreview();
    bool generatePreview(ID3D11DeviceContext* ctx, PreviewFrame& out);

private:
    ID3D11Texture2D*        textures_[BUFFER_COUNT] = {};
    TripleBuffer<FrameMetadata> buffer_;
    uint32_t                sequence_counter_ = 0;

    // Staging texture for CPU readback (GUI preview)
    ID3D11Texture2D* staging_tex_ = nullptr;
    uint32_t         src_width_   = 0;
    uint32_t         src_height_  = 0;
};

} // namespace sd
