#pragma once

#include <vector>
#include <string>

#include "core/detection.h"
#include "core/coordinate_transform.h"
#include "inference/tensorrt_engine.h"

namespace sd {

class Postprocessor {
public:
    struct Config {
        std::string type = "yolov8";      // "yolov8" or "rt-detr"
        float confidence_threshold = 0.25f;
        float nms_threshold        = 0.45f;
        int   max_detections       = 100;
        bool  use_gpu_nms          = false;
    };

    void init(const Config& config, const CoordinateTransform& transform);

    // Decode detections from TensorRT output tensors.
    // Returns screen-space detections after NMS + coordinate transform.
    std::vector<Detection> process(const std::vector<TensorrtEngine::TensorInfo>& outputs);

    int numClasses() const { return num_classes_; }

private:
    std::vector<Detection> decodeYolov8(const float* data, const std::vector<int>& shape);
    std::vector<Detection> decodeEfficientNMS(const std::vector<TensorrtEngine::TensorInfo>& outputs);
    static void nms(std::vector<Detection>& dets, float threshold);
    static float iou(const Detection& a, const Detection& b);

    Config              config_{};
    CoordinateTransform transform_{};
    int                 num_classes_ = 0;
};

} // namespace sd
