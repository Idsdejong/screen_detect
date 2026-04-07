#pragma once

#include <NvInfer.h>
#include <string>
#include <vector>

namespace sd {

class Int8Calibrator : public nvinfer1::IInt8EntropyCalibrator2 {
public:
    struct Config {
        std::string images_dir;
        std::string cache_file;
        int model_width  = 640;
        int model_height = 640;
        float mean[3]    = {0.f, 0.f, 0.f};
        float std_dev[3] = {1.f, 1.f, 1.f};
        float scale      = 1.0f / 255.0f;
    };

    bool init(const Config& config);
    void shutdown();

    // IInt8EntropyCalibrator2 interface
    int         getBatchSize() const noexcept override { return 1; }
    bool        getBatch(void* bindings[], const char* names[], int nbBindings) noexcept override;
    const void* readCalibrationCache(size_t& length) noexcept override;
    void        writeCalibrationCache(const void* cache, size_t length) noexcept override;

private:
    bool preprocessImage(const std::string& path, float* output);

    Config config_{};
    std::vector<std::string> image_paths_;
    int current_index_ = 0;

    float* d_input_ = nullptr;
    size_t input_size_ = 0;

    std::vector<char> calibration_cache_;
};

} // namespace sd
