#include "inference/int8_calibrator.h"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <algorithm>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_ONLY_BMP
#include <stb/stb_image.h>

namespace fs = std::filesystem;

namespace sd {

bool Int8Calibrator::init(const Config& config) {
    config_ = config;
    current_index_ = 0;

    // Scan directory for images
    if (!fs::is_directory(config_.images_dir)) {
        std::printf("[INT8Cal] Not a directory: %s\n", config_.images_dir.c_str());
        return false;
    }

    for (auto& entry : fs::directory_iterator(config_.images_dir)) {
        if (!entry.is_regular_file()) continue;
        auto ext = entry.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        if (ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".bmp")
            image_paths_.push_back(entry.path().string());
    }

    std::sort(image_paths_.begin(), image_paths_.end());

    if (image_paths_.empty()) {
        std::printf("[INT8Cal] No images found in %s\n", config_.images_dir.c_str());
        return false;
    }

    std::printf("[INT8Cal] Found %zu calibration images\n", image_paths_.size());

    // Allocate device buffer for one image: [1, 3, H, W]
    input_size_ = 1 * 3 * config_.model_height * config_.model_width * sizeof(float);
    cudaMalloc(&d_input_, input_size_);

    return true;
}

void Int8Calibrator::shutdown() {
    if (d_input_) { cudaFree(d_input_); d_input_ = nullptr; }
    image_paths_.clear();
    calibration_cache_.clear();
}

bool Int8Calibrator::preprocessImage(const std::string& path, float* output) {
    int w, h, channels;
    unsigned char* data = stbi_load(path.c_str(), &w, &h, &channels, 3); // force RGB
    if (!data) {
        std::printf("[INT8Cal] Failed to load: %s\n", path.c_str());
        return false;
    }

    int model_w = config_.model_width;
    int model_h = config_.model_height;

    // Bilinear resize + normalize + CHW layout (matches GPU preprocessing kernel)
    float x_ratio = static_cast<float>(w) / model_w;
    float y_ratio = static_cast<float>(h) / model_h;

    for (int y = 0; y < model_h; ++y) {
        for (int x = 0; x < model_w; ++x) {
            float src_x = (x + 0.5f) * x_ratio - 0.5f;
            float src_y = (y + 0.5f) * y_ratio - 0.5f;

            int x0 = static_cast<int>(src_x);
            int y0 = static_cast<int>(src_y);
            int x1 = x0 + 1;
            int y1 = y0 + 1;

            x0 = std::max(0, std::min(x0, w - 1));
            y0 = std::max(0, std::min(y0, h - 1));
            x1 = std::max(0, std::min(x1, w - 1));
            y1 = std::max(0, std::min(y1, h - 1));

            float xd = src_x - static_cast<int>(src_x);
            float yd = src_y - static_cast<int>(src_y);
            xd = std::max(0.f, std::min(1.f, xd));
            yd = std::max(0.f, std::min(1.f, yd));

            for (int c = 0; c < 3; ++c) {
                float p00 = data[(y0 * w + x0) * 3 + c];
                float p01 = data[(y0 * w + x1) * 3 + c];
                float p10 = data[(y1 * w + x0) * 3 + c];
                float p11 = data[(y1 * w + x1) * 3 + c];

                float val = (1 - xd) * (1 - yd) * p00
                          + xd * (1 - yd) * p01
                          + (1 - xd) * yd * p10
                          + xd * yd * p11;

                // Normalize: (pixel * scale - mean) / std
                val = (val * config_.scale - config_.mean[c]) / config_.std_dev[c];

                // CHW layout
                output[c * model_h * model_w + y * model_w + x] = val;
            }
        }
    }

    stbi_image_free(data);
    return true;
}

bool Int8Calibrator::getBatch(void* bindings[], const char* /*names*/[], int /*nbBindings*/) noexcept {
    if (current_index_ >= static_cast<int>(image_paths_.size()))
        return false;

    // Allocate host buffer
    size_t num_floats = 3 * config_.model_height * config_.model_width;
    std::vector<float> host_buf(num_floats);

    if (!preprocessImage(image_paths_[current_index_], host_buf.data())) {
        current_index_++;
        return false;
    }

    cudaMemcpy(d_input_, host_buf.data(), input_size_, cudaMemcpyHostToDevice);
    bindings[0] = d_input_;

    if ((current_index_ + 1) % 50 == 0 || current_index_ == 0)
        std::printf("[INT8Cal] Calibrating batch %d / %zu\n",
                    current_index_ + 1, image_paths_.size());

    current_index_++;
    return true;
}

const void* Int8Calibrator::readCalibrationCache(size_t& length) noexcept {
    calibration_cache_.clear();

    if (config_.cache_file.empty()) {
        length = 0;
        return nullptr;
    }

    std::ifstream f(config_.cache_file, std::ios::binary | std::ios::ate);
    if (!f) {
        length = 0;
        return nullptr;
    }

    size_t size = f.tellg();
    f.seekg(0);
    calibration_cache_.resize(size);
    f.read(calibration_cache_.data(), size);

    length = calibration_cache_.size();
    std::printf("[INT8Cal] Read calibration cache: %s (%zu bytes)\n",
                config_.cache_file.c_str(), length);
    return calibration_cache_.data();
}

void Int8Calibrator::writeCalibrationCache(const void* cache, size_t length) noexcept {
    if (config_.cache_file.empty()) return;

    // Ensure parent directory exists
    auto parent = fs::path(config_.cache_file).parent_path();
    if (!parent.empty()) fs::create_directories(parent);

    std::ofstream f(config_.cache_file, std::ios::binary);
    f.write(static_cast<const char*>(cache), length);
    std::printf("[INT8Cal] Wrote calibration cache: %s (%zu bytes)\n",
                config_.cache_file.c_str(), length);
}

} // namespace sd
