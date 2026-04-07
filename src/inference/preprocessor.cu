#include "inference/preprocessor.h"
#include <surface_indirect_functions.h>

namespace sd {

__global__ void preprocessKernel(
    cudaSurfaceObject_t input,
    float* __restrict__ output,
    int src_x, int src_y,
    int src_w, int src_h,
    int dst_w, int dst_h,
    float scale,
    float mean_r, float mean_g, float mean_b,
    float inv_std_r, float inv_std_g, float inv_std_b
) {
    int out_x = blockIdx.x * blockDim.x + threadIdx.x;
    int out_y = blockIdx.y * blockDim.y + threadIdx.y;
    if (out_x >= dst_w || out_y >= dst_h) return;

    // Map output pixel to source coordinates (bilinear)
    float sx = src_x + (out_x + 0.5f) * (static_cast<float>(src_w) / dst_w);
    float sy = src_y + (out_y + 0.5f) * (static_cast<float>(src_h) / dst_h);

    int x0 = max(0, static_cast<int>(floorf(sx - 0.5f)));
    int y0 = max(0, static_cast<int>(floorf(sy - 0.5f)));
    int x1 = min(x0 + 1, src_x + src_w - 1);
    int y1 = min(y0 + 1, src_y + src_h - 1);

    float fx = (sx - 0.5f) - floorf(sx - 0.5f);
    float fy = (sy - 0.5f) - floorf(sy - 0.5f);

    // Read 4 neighboring BGRA pixels
    uchar4 p00, p01, p10, p11;
    surf2Dread(&p00, input, x0 * 4, y0);
    surf2Dread(&p01, input, x1 * 4, y0);
    surf2Dread(&p10, input, x0 * 4, y1);
    surf2Dread(&p11, input, x1 * 4, y1);

    // Bilinear interpolation per channel (BGRA: .x=B, .y=G, .z=R)
    float w00 = (1.0f - fx) * (1.0f - fy);
    float w01 = fx * (1.0f - fy);
    float w10 = (1.0f - fx) * fy;
    float w11 = fx * fy;

    float r = w00 * p00.z + w01 * p01.z + w10 * p10.z + w11 * p11.z;
    float g = w00 * p00.y + w01 * p01.y + w10 * p10.y + w11 * p11.y;
    float b = w00 * p00.x + w01 * p01.x + w10 * p10.x + w11 * p11.x;

    // Normalize: out = (pixel * scale - mean) / std
    int plane_size = dst_w * dst_h;
    int idx = out_y * dst_w + out_x;
    output[0 * plane_size + idx] = (r * scale - mean_r) * inv_std_r;
    output[1 * plane_size + idx] = (g * scale - mean_g) * inv_std_g;
    output[2 * plane_size + idx] = (b * scale - mean_b) * inv_std_b;
}

void preprocessFrame(
    cudaSurfaceObject_t input,
    float* output,
    int src_x, int src_y,
    int src_w, int src_h,
    int dst_w, int dst_h,
    const float mean[3],
    const float std_dev[3],
    float scale,
    cudaStream_t stream
) {
    // Pre-compute inverse std for division -> multiplication
    float inv_std_r = 1.0f / (std_dev[0] > 0.0f ? std_dev[0] : 1.0f);
    float inv_std_g = 1.0f / (std_dev[1] > 0.0f ? std_dev[1] : 1.0f);
    float inv_std_b = 1.0f / (std_dev[2] > 0.0f ? std_dev[2] : 1.0f);

    dim3 block(16, 16);
    dim3 grid((dst_w + block.x - 1) / block.x, (dst_h + block.y - 1) / block.y);

    preprocessKernel<<<grid, block, 0, stream>>>(
        input, output,
        src_x, src_y, src_w, src_h,
        dst_w, dst_h,
        scale,
        mean[0], mean[1], mean[2],
        inv_std_r, inv_std_g, inv_std_b
    );
}

} // namespace sd
