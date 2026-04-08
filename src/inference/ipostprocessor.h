#pragma once

#include <vector>
#include "core/detection.h"
#include "core/coordinate_transform.h"
#include "inference/tensorrt_engine.h"

namespace sd {

struct IPostprocessor {
    virtual ~IPostprocessor() = default;
    virtual bool init(float confidence_threshold, int max_detections,
                      const CoordinateTransform& transform) = 0;
    virtual std::vector<Detection> process(
        const std::vector<TensorrtEngine::TensorInfo>& outputs) = 0;
};

} // namespace sd
