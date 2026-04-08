#pragma once

#include "inference/ipostprocessor.h"

namespace sd {

// Decodes NMS-free YOLO26 (and YOLOv10) TRT output.
// Expected output tensor: "output0"  shape [1, N, 6]
//   row = [x1, y1, x2, y2, confidence, class_id]  (model pixel coords, xyxy)
// No NMS required — the one-to-one head guarantees at most one box per object.
class Yolo26Postprocessor : public IPostprocessor {
public:
    bool init(float confidence_threshold, int max_detections,
              const CoordinateTransform& transform) override;
    std::vector<Detection> process(
        const std::vector<TensorrtEngine::TensorInfo>& outputs) override;

private:
    float               conf_thresh_{0.25f};
    int                 max_det_{100};
    CoordinateTransform transform_{};
};

} // namespace sd
