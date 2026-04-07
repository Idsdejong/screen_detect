#pragma once

#include <d3d11.h>
#include <d3d11_4.h>
#include <dxgi.h>

namespace sd {

class GraphicsDevice {
public:
    ~GraphicsDevice() { shutdown(); }

    bool init();
    void shutdown();

    ID3D11Device*        device()  const { return device_; }
    ID3D11DeviceContext* context() const { return context_; }

private:
    ID3D11Device*        device_  = nullptr;
    ID3D11DeviceContext* context_ = nullptr;
    IDXGIAdapter*        adapter_ = nullptr;
};

} // namespace sd
