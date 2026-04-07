#pragma once

#include <string>
#include <vector>
#include <cstdint>
#include <cuda_runtime.h>

// Forward declarations — avoids pulling NvInfer.h into every translation unit
namespace nvinfer1 {
    class IRuntime;
    class ICudaEngine;
    class IExecutionContext;
    class ILogger;
}

namespace sd {

class TensorrtEngine {
public:
    struct Config {
        std::string onnx_path;
        std::string cache_dir;    // defaults to same dir as ONNX if empty
        int    model_width  = 640;
        int    model_height = 640;
        size_t workspace_mb = 256;
        bool   fp16         = true;
    };

    struct TensorInfo {
        std::string      name;
        std::vector<int> shape;
        float*           device_ptr  = nullptr;
        float*           host_ptr    = nullptr;
        size_t           byte_size   = 0;
    };

    ~TensorrtEngine() { shutdown(); }

    // Build or load a cached TensorRT engine from an ONNX model.
    bool init(const Config& config);
    void shutdown();

    // Run inference. input_device is a device pointer [1,3,H,W] float.
    bool infer(float* input_device, cudaStream_t stream = nullptr);

    // After infer(), output tensors have been copied to host.
    const std::vector<TensorInfo>& outputs() const { return outputs_; }

    int modelWidth()  const { return model_width_; }
    int modelHeight() const { return model_height_; }

private:
    // Engine build / cache helpers
    std::string buildCacheKey(const std::string& onnx_path) const;
    bool        buildFromOnnx(const std::string& onnx_path, const std::string& engine_path);
    bool        loadSerialized(const std::string& engine_path);
    bool        setupIO();

    // TensorRT objects (opaque, cleaned up in shutdown)
    nvinfer1::IRuntime*          runtime_ = nullptr;
    nvinfer1::ICudaEngine*       engine_  = nullptr;
    nvinfer1::IExecutionContext* context_ = nullptr;

    // I/O
    std::string input_name_;
    float*      input_device_ = nullptr;  // not owned — set per infer()
    std::vector<TensorInfo> outputs_;

    int    model_width_  = 0;
    int    model_height_ = 0;
    size_t workspace_bytes_ = 0;
    bool   fp16_ = true;
};

} // namespace sd
