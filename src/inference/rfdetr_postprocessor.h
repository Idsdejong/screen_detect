#pragma once

#include "inference/ipostprocessor.h"

namespace sd {

// Decodes RF-DETR TRT output.
// Expected output tensors:
//   "dets"    shape [1, 300, 4]   float32 — normalized cxcywh in [0,1]
//   "labels"  shape [1, 300, nc]  float32 — raw class logits (sigmoid applied here)
// No NMS required — DETR uses bipartite matching during training.
class RfDetrPostprocessor : public IPostprocessor {
public:
    bool init(float confidence_threshold, int max_detections,
              const CoordinateTransform& transform) override;
    // Must be called before process(). Model input dimensions for denormalization.
    void setModelSize(int w, int h) { model_w_ = w; model_h_ = h; }
    std::vector<Detection> process(
        const std::vector<TensorrtEngine::TensorInfo>& outputs) override;

private:
    float               conf_thresh_{0.25f};
    int                 max_det_{100};
    int                 model_w_{512};
    int                 model_h_{512};
    CoordinateTransform transform_{};
};

} // namespace sd
