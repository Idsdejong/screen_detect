#pragma once

#include <cuda_runtime.h>

namespace sd {

// Crop + resize + BGRA->RGB planar + normalize in a single kernel.
// See architecture.md section 8.
//
// Since we already crop the detection region via CopySubresourceRegion,
// src_x/src_y are typically 0 and src_w/src_h match the texture size.
// The kernel still resizes if the model input dims differ from the region.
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
);

} // namespace sd
