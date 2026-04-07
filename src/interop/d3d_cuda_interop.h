#pragma once

#include <cuda_runtime.h>
#include <cuda_d3d11_interop.h>
#include <d3d11.h>
#include <cstdint>

namespace sd {

// Registers D3D11 textures with CUDA and manages per-frame map/unmap.
// Textures are registered once at init; mapped/unmapped each frame.
class D3DCudaInterop {
public:
    static constexpr int MAX_RESOURCES = 4;

    ~D3DCudaInterop() { shutdown(); }

    // Register textures with CUDA. The D3D11 device must be on the same
    // physical GPU as the active CUDA device.
    bool init(ID3D11Texture2D** textures, int count);
    void shutdown();

    int resourceCount() const { return count_; }

    // Map a registered texture for CUDA access. Must unmap before D3D11 uses it.
    bool map(int index, cudaStream_t stream = nullptr);
    void unmap(int index, cudaStream_t stream = nullptr);

    // Surface object for the currently mapped texture. Only valid between map/unmap.
    cudaSurfaceObject_t surface(int index) const { return registrations_[index].surface_object; }
    cudaArray_t         array(int index)   const { return registrations_[index].mapped_array; }

    // Run a trivial kernel that reads from the surface to prove CUDA interop works.
    // Returns the BGRA value of the center pixel. Surface must be mapped.
    struct PixelBGRA { uint8_t b, g, r, a; };
    static bool verify(cudaSurfaceObject_t surf, uint32_t width, uint32_t height,
                       PixelBGRA& out_center, float& out_avg_brightness,
                       cudaStream_t stream = nullptr);

private:
    struct Registration {
        cudaGraphicsResource_t resource       = nullptr;
        cudaArray_t            mapped_array   = nullptr;
        cudaSurfaceObject_t    surface_object = 0;
        bool                   is_mapped      = false;
    };

    Registration registrations_[MAX_RESOURCES] = {};
    int count_ = 0;
};

} // namespace sd
