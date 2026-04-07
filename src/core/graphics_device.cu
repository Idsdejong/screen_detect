#include "core/graphics_device.h"

#include <cuda_runtime.h>
#include <cuda_d3d11_interop.h>
#include <d3d11_4.h>
#include <cstdio>

#pragma comment(lib, "d3d11.lib")
#pragma comment(lib, "dxgi.lib")

namespace sd {

bool GraphicsDevice::init() {
    D3D_FEATURE_LEVEL requested[] = { D3D_FEATURE_LEVEL_11_0 };
    D3D_FEATURE_LEVEL obtained{};
    HRESULT hr = D3D11CreateDevice(
        nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0,
        requested, 1, D3D11_SDK_VERSION,
        &device_, &obtained, &context_
    );
    if (FAILED(hr)) {
        std::printf("[ERROR] D3D11CreateDevice failed (0x%08lX)\n", hr);
        return false;
    }

    // Enable thread-safe access to the D3D11 immediate context.
    // Required because DXGI Desktop Duplication (capture thread) and
    // CUDA interop (inference thread) both use the context concurrently.
    ID3D11Multithread* multithread = nullptr;
    hr = device_->QueryInterface(__uuidof(ID3D11Multithread),
                                 reinterpret_cast<void**>(&multithread));
    if (SUCCEEDED(hr)) {
        multithread->SetMultithreadProtected(TRUE);
        multithread->Release();
    }

    IDXGIDevice* dxgi = nullptr;
    device_->QueryInterface(__uuidof(IDXGIDevice), reinterpret_cast<void**>(&dxgi));
    dxgi->GetAdapter(&adapter_);
    dxgi->Release();

    DXGI_ADAPTER_DESC desc{};
    adapter_->GetDesc(&desc);
    std::printf("[D3D11] Device: %ls  VRAM: %zu MB\n",
                desc.Description, desc.DedicatedVideoMemory / (1024 * 1024));

    int cuda_device = -1;
    cudaError_t err = cudaD3D11GetDevice(&cuda_device, adapter_);
    if (err != cudaSuccess) {
        std::printf("[ERROR] cudaD3D11GetDevice: %s\n", cudaGetErrorString(err));
        return false;
    }
    err = cudaSetDevice(cuda_device);
    if (err != cudaSuccess) {
        std::printf("[ERROR] cudaSetDevice: %s\n", cudaGetErrorString(err));
        return false;
    }

    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, cuda_device);
    std::printf("[CUDA]  Device %d: %s  SM %d.%d  %d SMs  %zu MB\n",
                cuda_device, prop.name, prop.major, prop.minor,
                prop.multiProcessorCount, prop.totalGlobalMem / (1024 * 1024));

    return true;
}

void GraphicsDevice::shutdown() {
    if (adapter_) { adapter_->Release(); adapter_ = nullptr; }
    if (context_) { context_->Release(); context_ = nullptr; }
    if (device_)  { device_->Release();  device_  = nullptr; }
}

} // namespace sd
