#include "inference/postprocessor.h"
#include <algorithm>
#include <cmath>
#include <cstdio>

namespace sd {

void Postprocessor::init(const Config& config, const CoordinateTransform& transform) {
    config_    = config;
    transform_ = transform;
}

std::vector<Detection> Postprocessor::process(
    const std::vector<TensorrtEngine::TensorInfo>& outputs
) {
    if (outputs.empty() || !outputs[0].host_ptr) return {};

    const auto& out = outputs[0];

    std::vector<Detection> dets;
    if (config_.type == "yolov8") {
        dets = decodeYolov8(out.host_ptr, out.shape);
    }
    // TODO: rt-detr decoder

    // NMS
    nms(dets, config_.nms_threshold);

    // Limit count
    if (static_cast<int>(dets.size()) > config_.max_detections)
        dets.resize(config_.max_detections);

    // Apply coordinate transform (model space -> screen space)
    for (auto& d : dets) {
        float sx1, sy1, sx2, sy2;
        transform_.apply(d.x1, d.y1, sx1, sy1);
        transform_.apply(d.x2, d.y2, sx2, sy2);
        d.x1 = sx1; d.y1 = sy1;
        d.x2 = sx2; d.y2 = sy2;
    }

    return dets;
}

// YOLOv8 raw output: [1, 4+num_classes, num_candidates]
// or transposed: [1, num_candidates, 4+num_classes]
// Rows 0-3: cx, cy, w, h (model input coords)
// Rows 4+: per-class confidence scores
std::vector<Detection> Postprocessor::decodeYolov8(
    const float* data,
    const std::vector<int>& shape
) {
    if (shape.size() < 3) return {};

    int dim1 = shape[1];
    int dim2 = shape[2];

    // Determine orientation: num_features < num_candidates
    int num_features, num_candidates;
    bool transposed;
    if (dim1 < dim2) {
        // [1, features, candidates] — standard ultralytics export
        num_features   = dim1;
        num_candidates = dim2;
        transposed     = false;
    } else {
        // [1, candidates, features]
        num_features   = dim2;
        num_candidates = dim1;
        transposed     = true;
    }

    int nc = num_features - 4;
    if (nc <= 0) return {};
    num_classes_ = nc;

    std::vector<Detection> dets;
    dets.reserve(512);

    for (int i = 0; i < num_candidates; ++i) {
        // Read features for candidate i
        float cx, cy, w, h;
        const float* scores_ptr;

        if (!transposed) {
            // data layout: [feature][candidate]
            cx = data[0 * num_candidates + i];
            cy = data[1 * num_candidates + i];
            w  = data[2 * num_candidates + i];
            h  = data[3 * num_candidates + i];
            // Class scores: data[(4+c) * num_candidates + i]
            // We'll scan below
        } else {
            // data layout: [candidate][feature]
            const float* row = data + i * num_features;
            cx = row[0]; cy = row[1]; w = row[2]; h = row[3];
        }

        // Find best class
        float max_score = -1.0f;
        int max_class = -1;
        for (int c = 0; c < nc; ++c) {
            float score;
            if (!transposed)
                score = data[(4 + c) * num_candidates + i];
            else
                score = data[i * num_features + 4 + c];

            if (score > max_score) {
                max_score = score;
                max_class = c;
            }
        }

        if (max_score < config_.confidence_threshold) continue;

        // Convert cx,cy,w,h to x1,y1,x2,y2 (still in model input coords)
        Detection det;
        det.x1 = cx - w * 0.5f;
        det.y1 = cy - h * 0.5f;
        det.x2 = cx + w * 0.5f;
        det.y2 = cy + h * 0.5f;
        det.confidence = max_score;
        det.class_id   = max_class;
        dets.push_back(det);
    }

    return dets;
}

void Postprocessor::nms(std::vector<Detection>& dets, float threshold) {
    std::sort(dets.begin(), dets.end(),
              [](const Detection& a, const Detection& b) { return a.confidence > b.confidence; });

    std::vector<bool> suppressed(dets.size(), false);
    for (size_t i = 0; i < dets.size(); ++i) {
        if (suppressed[i]) continue;
        for (size_t j = i + 1; j < dets.size(); ++j) {
            if (suppressed[j]) continue;
            if (dets[i].class_id == dets[j].class_id && iou(dets[i], dets[j]) > threshold)
                suppressed[j] = true;
        }
    }

    size_t write = 0;
    for (size_t i = 0; i < dets.size(); ++i) {
        if (!suppressed[i])
            dets[write++] = dets[i];
    }
    dets.resize(write);
}

float Postprocessor::iou(const Detection& a, const Detection& b) {
    float ix1 = std::max(a.x1, b.x1);
    float iy1 = std::max(a.y1, b.y1);
    float ix2 = std::min(a.x2, b.x2);
    float iy2 = std::min(a.y2, b.y2);
    float inter = std::max(0.0f, ix2 - ix1) * std::max(0.0f, iy2 - iy1);
    float area_a = (a.x2 - a.x1) * (a.y2 - a.y1);
    float area_b = (b.x2 - b.x1) * (b.y2 - b.y1);
    return inter / (area_a + area_b - inter + 1e-6f);
}

} // namespace sd
