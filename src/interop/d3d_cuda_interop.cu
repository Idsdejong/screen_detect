#include "interop/d3d_cuda_interop.h"
#include <cstdio>
#include <surface_indirect_functions.h>

namespace sd {

// ── Verification kernel ────────────────────────────────────────────
// Reads center pixel + computes average brightness of a 32x32 region.
__global__ void verifyInteropKernel(
    cudaSurfaceObject_t surface,
    int width, int height,
    uint8_t* out_bgra,     // 4 bytes: center pixel B,G,R,A
    float*   out_avg       // average brightness [0,1]
) {
    int cx = width  / 2;
    int cy = height / 2;

    // Thread 0: read center pixel
    if (threadIdx.x == 0) {
        uchar4 px;
        surf2Dread(&px, surface, cx * 4, cy);  // x in bytes
        out_bgra[0] = px.x;  // B
        out_bgra[1] = px.y;  // G
        out_bgra[2] = px.z;  // R
        out_bgra[3] = px.w;  // A
    }

    // All 256 threads sample a 16x16 grid around center
    const int GRID = 16;
    int tid = threadIdx.x;
    if (tid >= GRID * GRID) return;

    int sx = cx - GRID / 2 + (tid % GRID);
    int sy = cy - GRID / 2 + (tid / GRID);
    sx = max(0, min(sx, width  - 1));
    sy = max(0, min(sy, height - 1));

    uchar4 px;
    surf2Dread(&px, surface, sx * 4, sy);  // BGRA
    float brightness = (static_cast<float>(px.x) + px.y + px.z) / (3.0f * 255.0f);

    // Shared memory reduction
    __shared__ float sdata[256];
    sdata[tid] = brightness;
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && tid + s < GRID * GRID)
            sdata[tid] += sdata[tid + s];
        __syncthreads();
    }

    if (tid == 0)
        *out_avg = sdata[0] / static_cast<float>(GRID * GRID);
}

// ── D3DCudaInterop implementation ──────────────────────────────────

bool D3DCudaInterop::init(ID3D11Texture2D** textures, int count) {
    if (count > MAX_RESOURCES) {
        std::printf("[D3DCudaInterop] count %d exceeds MAX_RESOURCES %d\n", count, MAX_RESOURCES);
        return false;
    }

    count_ = count;
    for (int i = 0; i < count; ++i) {
        cudaError_t err = cudaGraphicsD3D11RegisterResource(
            &registrations_[i].resource,
            textures[i],
            cudaGraphicsRegisterFlagsNone
        );
        if (err != cudaSuccess) {
            std::printf("[D3DCudaInterop] Register texture[%d] failed: %s\n",
                        i, cudaGetErrorString(err));
            shutdown();
            return false;
        }
    }

    std::printf("[D3DCudaInterop] Registered %d textures with CUDA\n", count);
    return true;
}

void D3DCudaInterop::shutdown() {
    for (int i = 0; i < count_; ++i) {
        if (registrations_[i].is_mapped) unmap(i);
        if (registrations_[i].resource) {
            cudaGraphicsUnregisterResource(registrations_[i].resource);
            registrations_[i].resource = nullptr;
        }
    }
    count_ = 0;
}

bool D3DCudaInterop::map(int index, cudaStream_t stream) {
    auto& reg = registrations_[index];
    if (reg.is_mapped) return true;

    cudaError_t err = cudaGraphicsMapResources(1, &reg.resource, stream);
    if (err != cudaSuccess) {
        std::printf("[D3DCudaInterop] MapResources[%d] failed: %s\n",
                    index, cudaGetErrorString(err));
        return false;
    }

    err = cudaGraphicsSubResourceGetMappedArray(&reg.mapped_array, reg.resource, 0, 0);
    if (err != cudaSuccess) {
        std::printf("[D3DCudaInterop] GetMappedArray[%d] failed: %s\n",
                    index, cudaGetErrorString(err));
        cudaGraphicsUnmapResources(1, &reg.resource, stream);
        return false;
    }

    // Create surface object from the mapped array
    cudaResourceDesc res_desc{};
    res_desc.resType = cudaResourceTypeArray;
    res_desc.res.array.array = reg.mapped_array;

    err = cudaCreateSurfaceObject(&reg.surface_object, &res_desc);
    if (err != cudaSuccess) {
        std::printf("[D3DCudaInterop] CreateSurfaceObject[%d] failed: %s\n",
                    index, cudaGetErrorString(err));
        cudaGraphicsUnmapResources(1, &reg.resource, stream);
        return false;
    }

    reg.is_mapped = true;
    return true;
}

void D3DCudaInterop::unmap(int index, cudaStream_t stream) {
    auto& reg = registrations_[index];
    if (!reg.is_mapped) return;

    if (reg.surface_object) {
        cudaDestroySurfaceObject(reg.surface_object);
        reg.surface_object = 0;
    }
    reg.mapped_array = nullptr;

    cudaGraphicsUnmapResources(1, &reg.resource, stream);
    reg.is_mapped = false;
}

bool D3DCudaInterop::verify(cudaSurfaceObject_t surf, uint32_t width, uint32_t height,
                             PixelBGRA& out_center, float& out_avg_brightness,
                             cudaStream_t stream) {
    uint8_t* d_bgra = nullptr;
    float*   d_avg  = nullptr;

    cudaMalloc(&d_bgra, 4);
    cudaMalloc(&d_avg, sizeof(float));

    verifyInteropKernel<<<1, 256, 0, stream>>>(surf, width, height, d_bgra, d_avg);

    uint8_t h_bgra[4];
    float h_avg = 0.0f;

    cudaMemcpyAsync(h_bgra, d_bgra, 4, cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(&h_avg, d_avg, sizeof(float), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    cudaFree(d_bgra);
    cudaFree(d_avg);

    out_center = { h_bgra[0], h_bgra[1], h_bgra[2], h_bgra[3] };
    out_avg_brightness = h_avg;
    return true;
}

} // namespace sd
