#include "inference/yolo26_postprocessor.h"
#include <cstdio>

namespace sd {

bool Yolo26Postprocessor::init(float conf, int max_det, const CoordinateTransform& t) {
    conf_thresh_ = conf;
    max_det_     = max_det;
    transform_   = t;
    return true;
}

std::vector<Detection> Yolo26Postprocessor::process(
    const std::vector<TensorrtEngine::TensorInfo>& outputs)
{
    const TensorrtEngine::TensorInfo* out = nullptr;
    for (const auto& t : outputs)
        if (t.name == "output0") { out = &t; break; }

    if (!out || !out->host_ptr) {
        std::printf("[YOLO26] output0 tensor not found\n");
        return {};
    }
    if (out->shape.size() < 3) {
        std::printf("[YOLO26] unexpected output0 shape rank %zu\n", out->shape.size());
        return {};
    }

    int N = out->shape[1];  // max_det (300 by default at export)
    std::vector<Detection> dets;
    dets.reserve(N);

    for (int i = 0; i < N; ++i) {
        const float* row = out->host_ptr + i * 6;
        if (row[4] < conf_thresh_) continue;

        // row = [x1, y1, x2, y2, conf, class_id] in model pixel coords (xyxy)
        Detection d;
        d.x1        = row[0];
        d.y1        = row[1];
        d.x2        = row[2];
        d.y2        = row[3];
        d.confidence = row[4];
        d.class_id   = static_cast<int>(row[5]);

        // Model pixel coords → screen coords
        float sx1, sy1, sx2, sy2;
        transform_.apply(d.x1, d.y1, sx1, sy1);
        transform_.apply(d.x2, d.y2, sx2, sy2);
        d.x1 = sx1; d.y1 = sy1;
        d.x2 = sx2; d.y2 = sy2;

        dets.push_back(d);
        if (static_cast<int>(dets.size()) >= max_det_) break;
    }
    return dets;
}

} // namespace sd
