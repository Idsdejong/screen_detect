#include "inference/rfdetr_postprocessor.h"
#include <algorithm>
#include <cmath>
#include <cstdio>

namespace sd {

bool RfDetrPostprocessor::init(float conf, int max_det, const CoordinateTransform& t) {
    conf_thresh_ = conf;
    max_det_     = max_det;
    transform_   = t;
    return true;
}

std::vector<Detection> RfDetrPostprocessor::process(
    const std::vector<TensorrtEngine::TensorInfo>& outputs)
{
    const float* dets_ptr   = nullptr;
    const float* labels_ptr = nullptr;
    int n  = 300;
    int nc = 1;

    for (const auto& t : outputs) {
        if (t.name == "dets"   && t.host_ptr) { dets_ptr   = t.host_ptr; n  = t.shape[1]; }
        if (t.name == "labels" && t.host_ptr) { labels_ptr = t.host_ptr; nc = t.shape[2]; }
    }

    if (!dets_ptr || !labels_ptr) {
        std::printf("[RF-DETR] expected 'dets' and 'labels' tensors not found\n");
        return {};
    }

    const float mw = static_cast<float>(model_w_);
    const float mh = static_cast<float>(model_h_);

    std::vector<Detection> dets;
    dets.reserve(n);

    const int fg = nc - 1;  // foreground class count (last logit is background/no-object)

    for (int i = 0; i < n; ++i) {
        // Sigmoid per-class (RF-DETR uses sigmoid focal loss, not softmax).
        // Pick the highest-scoring foreground class, ignoring background at index nc-1.
        const float* logits = labels_ptr + i * nc;

        int   best_c = 0;
        float best_p = 0.f;
        for (int c = 0; c < fg; ++c) {
            float p = 1.f / (1.f + std::expf(-logits[c]));
            if (p > best_p) { best_p = p; best_c = c; }
        }

        if (best_p < conf_thresh_) continue;

        // Denormalize cxcywh [0,1] → xyxy in model pixel coords
        const float* b  = dets_ptr + i * 4;
        float cx = b[0] * mw, cy = b[1] * mh, w = b[2] * mw, h = b[3] * mh;

        Detection d;
        d.x1        = cx - w * 0.5f;
        d.y1        = cy - h * 0.5f;
        d.x2        = cx + w * 0.5f;
        d.y2        = cy + h * 0.5f;
        d.confidence = best_p;
        d.class_id   = best_c;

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
