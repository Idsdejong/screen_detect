#include "inference/tensorrt_engine.h"
#include "inference/int8_calibrator.h"

#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <algorithm>
#include <filesystem>

namespace fs = std::filesystem;

namespace sd {

// ── TensorRT logger ────────────────────────────────────────────────

class TrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING)
            std::printf("[TensorRT %s] %s\n", severityStr(severity), msg);
    }
private:
    static const char* severityStr(Severity s) {
        switch (s) {
            case Severity::kINTERNAL_ERROR: return "FATAL";
            case Severity::kERROR:          return "ERROR";
            case Severity::kWARNING:        return "WARN ";
            default:                        return "INFO ";
        }
    }
};

static TrtLogger& globalLogger() {
    static TrtLogger logger;
    return logger;
}

// ── Helpers ────────────────────────────────────────────────────────

static uint64_t hashFile(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return 0;
    uint64_t hash = 14695981039346656037ULL; // FNV-1a offset basis
    char buf[4096];
    while (f.read(buf, sizeof(buf)) || f.gcount() > 0) {
        for (std::streamsize i = 0; i < f.gcount(); ++i) {
            hash ^= static_cast<uint8_t>(buf[i]);
            hash *= 1099511628211ULL;
        }
    }
    return hash;
}

static size_t volume(const nvinfer1::Dims& d) {
    size_t v = 1;
    for (int i = 0; i < d.nbDims; ++i)
        v *= static_cast<size_t>(d.d[i]);
    return v;
}

static std::vector<int> dimsToVec(const nvinfer1::Dims& d) {
    std::vector<int> v(d.nbDims);
    for (int i = 0; i < d.nbDims; ++i) v[i] = d.d[i];
    return v;
}

// ── TensorrtEngine implementation ──────────────────────────────────

TensorrtEngine::~TensorrtEngine() { shutdown(); }

std::string TensorrtEngine::buildCacheKey(const std::string& onnx_path) const {
    uint64_t hash = hashFile(onnx_path);

    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::string gpu(prop.name);
    std::replace(gpu.begin(), gpu.end(), ' ', '_');

    int trt_major = NV_TENSORRT_MAJOR;
    int trt_minor = NV_TENSORRT_MINOR;
    int trt_patch = NV_TENSORRT_PATCH;

    char key[256];
    const char* precision = int8_ ? "int8" : (fp16_ ? "fp16" : "fp32");
    std::snprintf(key, sizeof(key), "%08x_%s_%d%d_%d.%d.%d_%s.engine",
                  static_cast<uint32_t>(hash), gpu.c_str(),
                  prop.major, prop.minor,
                  trt_major, trt_minor, trt_patch,
                  precision);

    // Place next to the ONNX file
    fs::path dir = fs::path(onnx_path).parent_path();
    return (dir / key).string();
}

bool TensorrtEngine::buildFromOnnx(const std::string& onnx_path, const std::string& engine_path,
                                   const Config& cfg) {
    std::printf("[TRT] Building engine from %s (this may take minutes)...\n", onnx_path.c_str());

    auto builder = nvinfer1::createInferBuilder(globalLogger());
    if (!builder) { std::printf("[TRT] createInferBuilder failed\n"); return false; }

    const uint32_t explicit_batch = 1U << static_cast<uint32_t>(
        nvinfer1::NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
    auto network = builder->createNetworkV2(explicit_batch);
    if (!network) { delete builder; return false; }

    auto parser = nvonnxparser::createParser(*network, globalLogger());
    if (!parser->parseFromFile(onnx_path.c_str(),
                               static_cast<int>(nvinfer1::ILogger::Severity::kWARNING))) {
        std::printf("[TRT] ONNX parse failed\n");
        delete parser; delete network; delete builder;
        return false;
    }

    auto config = builder->createBuilderConfig();
    config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, workspace_bytes_);
    if (fp16_ && builder->platformHasFastFp16())
        config->setFlag(nvinfer1::BuilderFlag::kFP16);

    // INT8 quantization
    if (int8_ && builder->platformHasFastInt8()) {
        config->setFlag(nvinfer1::BuilderFlag::kINT8);
        // Keep FP16 for layers that don't quantize well
        if (fp16_ && builder->platformHasFastFp16())
            config->setFlag(nvinfer1::BuilderFlag::kFP16);

        if (!cfg.calibration_images_dir.empty()) {
            calibrator_ = new Int8Calibrator();
            Int8Calibrator::Config cal_cfg;
            cal_cfg.images_dir  = cfg.calibration_images_dir;
            cal_cfg.cache_file  = cfg.calibration_cache;
            cal_cfg.model_width  = model_width_;
            cal_cfg.model_height = model_height_;
            std::memcpy(cal_cfg.mean, cfg.preprocess_mean, sizeof(cal_cfg.mean));
            std::memcpy(cal_cfg.std_dev, cfg.preprocess_std_dev, sizeof(cal_cfg.std_dev));
            cal_cfg.scale = cfg.preprocess_scale;

            if (!calibrator_->init(cal_cfg)) {
                std::printf("[TRT] INT8 calibrator init failed, falling back to FP16\n");
                config->clearFlag(nvinfer1::BuilderFlag::kINT8);
                delete calibrator_; calibrator_ = nullptr;
            } else {
                config->setInt8Calibrator(calibrator_);
                std::printf("[TRT] INT8 quantization enabled with %s calibrator\n",
                            cfg.calibration_cache.empty() ? "no cache" : "cached");
            }
        } else {
            std::printf("[TRT] INT8 requested but no calibration_images_dir set, using FP16\n");
            config->clearFlag(nvinfer1::BuilderFlag::kINT8);
        }
    }

    // Optimization profile for the input (handles dynamic batch dimension)
    auto profile = builder->createOptimizationProfile();
    const char* input_name = network->getInput(0)->getName();
    nvinfer1::Dims input_dims = network->getInput(0)->getDimensions();

    // Replace any -1 (dynamic) dims with fixed values
    nvinfer1::Dims fixed = input_dims;
    if (fixed.d[0] < 0) fixed.d[0] = 1;  // batch

    profile->setDimensions(input_name, nvinfer1::OptProfileSelector::kMIN, fixed);
    profile->setDimensions(input_name, nvinfer1::OptProfileSelector::kOPT, fixed);
    profile->setDimensions(input_name, nvinfer1::OptProfileSelector::kMAX, fixed);
    config->addOptimizationProfile(profile);

    auto serialized = builder->buildSerializedNetwork(*network, *config);
    if (!serialized) {
        std::printf("[TRT] buildSerializedNetwork failed\n");
        delete config; delete parser; delete network; delete builder;
        return false;
    }

    // Save to disk
    std::ofstream out(engine_path, std::ios::binary);
    out.write(static_cast<const char*>(serialized->data()), serialized->size());
    out.close();
    std::printf("[TRT] Engine saved to %s (%zu bytes)\n", engine_path.c_str(), serialized->size());

    delete serialized;
    delete config;
    delete parser;
    delete network;
    delete builder;
    return true;
}

bool TensorrtEngine::loadSerialized(const std::string& engine_path) {
    std::ifstream f(engine_path, std::ios::binary | std::ios::ate);
    if (!f) return false;

    size_t size = f.tellg();
    f.seekg(0);
    std::vector<char> data(size);
    f.read(data.data(), size);
    f.close();

    runtime_ = nvinfer1::createInferRuntime(globalLogger());
    if (!runtime_) { std::printf("[TRT] createInferRuntime failed\n"); return false; }

    engine_ = runtime_->deserializeCudaEngine(data.data(), size);
    if (!engine_) { std::printf("[TRT] deserializeCudaEngine failed\n"); return false; }

    context_ = engine_->createExecutionContext();
    if (!context_) { std::printf("[TRT] createExecutionContext failed\n"); return false; }

    std::printf("[TRT] Engine loaded from %s (%zu bytes)\n", engine_path.c_str(), size);
    return true;
}

bool TensorrtEngine::setupIO() {
    int num_io = engine_->getNbIOTensors();

    for (int i = 0; i < num_io; ++i) {
        const char* name = engine_->getIOTensorName(i);
        auto mode = engine_->getTensorIOMode(name);
        nvinfer1::Dims dims = engine_->getTensorShape(name);

        // Fix dynamic batch dim to 1
        if (dims.d[0] == -1) {
            dims.d[0] = 1;
            context_->setInputShape(name, dims);
        }

        if (mode == nvinfer1::TensorIOMode::kINPUT) {
            input_name_ = name;
            std::printf("[TRT] Input  '%s': [", name);
            for (int d = 0; d < dims.nbDims; ++d)
                std::printf("%s%lld", d ? "," : "", static_cast<long long>(dims.d[d]));
            std::printf("]\n");

        } else {
            TensorInfo ti;
            ti.name      = name;
            ti.shape     = dimsToVec(dims);
            ti.byte_size = volume(dims) * sizeof(float);

            cudaMalloc(&ti.device_ptr, ti.byte_size);
            cudaMallocHost(&ti.host_ptr, ti.byte_size);

            outputs_.push_back(std::move(ti));

            std::printf("[TRT] Output '%s': [", name);
            for (int d = 0; d < dims.nbDims; ++d)
                std::printf("%s%lld", d ? "," : "", static_cast<long long>(dims.d[d]));
            std::printf("] (%zu bytes)\n", outputs_.back().byte_size);
        }
    }

    return !input_name_.empty();
}

bool TensorrtEngine::init(const Config& config) {
    model_width_    = config.model_width;
    model_height_   = config.model_height;
    workspace_bytes_ = config.workspace_mb * 1024ULL * 1024ULL;
    fp16_           = config.fp16;
    int8_           = config.int8;

    std::string engine_path = config.cache_dir.empty()
        ? buildCacheKey(config.onnx_path)
        : (fs::path(config.cache_dir) / fs::path(buildCacheKey(config.onnx_path)).filename()).string();

    // Try loading cached engine
    if (fs::exists(engine_path)) {
        if (!loadSerialized(engine_path)) return false;
    } else {
        // Build from ONNX
        if (!buildFromOnnx(config.onnx_path, engine_path, config)) return false;
        if (!loadSerialized(engine_path)) return false;
    }

    return setupIO();
}

bool TensorrtEngine::infer(float* input_device, cudaStream_t stream) {
    context_->setTensorAddress(input_name_.c_str(), input_device);

    for (auto& out : outputs_)
        context_->setTensorAddress(out.name.c_str(), out.device_ptr);

    if (!context_->enqueueV3(stream)) {
        std::printf("[TRT] enqueueV3 failed\n");
        return false;
    }

    // Copy outputs device → host
    for (auto& out : outputs_) {
        cudaMemcpyAsync(out.host_ptr, out.device_ptr, out.byte_size,
                        cudaMemcpyDeviceToHost, stream);
    }
    cudaStreamSynchronize(stream);

    return true;
}

bool TensorrtEngine::inferWithGraph(float* input_device, cudaStream_t stream) {
    // Set tensor addresses (must be stable for graph replay)
    context_->setTensorAddress(input_name_.c_str(), input_device);
    for (auto& out : outputs_)
        context_->setTensorAddress(out.name.c_str(), out.device_ptr);

    // Warmup phase — run without graph to let TRT settle internal state
    if (warmup_frames_ < WARMUP_COUNT) {
        warmup_frames_++;
        return infer(input_device, stream);
    }

    // Capture phase — record the graph on first post-warmup frame
    if (!graph_captured_) {
        cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);

        if (!context_->enqueueV3(stream)) {
            cudaStreamEndCapture(stream, &graph_);
            std::printf("[TRT] enqueueV3 failed during graph capture\n");
            return false;
        }

        for (auto& out : outputs_) {
            cudaMemcpyAsync(out.host_ptr, out.device_ptr, out.byte_size,
                            cudaMemcpyDeviceToHost, stream);
        }

        cudaStreamEndCapture(stream, &graph_);
        cudaGraphInstantiate(&graph_exec_, graph_, nullptr, nullptr, 0);
        graph_captured_ = true;
        std::printf("[TRT] CUDA graph captured and instantiated\n");

        // Launch the captured graph for this frame
        cudaGraphLaunch(graph_exec_, stream);
        cudaStreamSynchronize(stream);
        return true;
    }

    // Replay phase — single CPU call replays entire inference + D2H pipeline
    cudaGraphLaunch(graph_exec_, stream);
    cudaStreamSynchronize(stream);
    return true;
}

void TensorrtEngine::shutdown() {
    for (auto& out : outputs_) {
        if (out.device_ptr) { cudaFree(out.device_ptr); out.device_ptr = nullptr; }
        if (out.host_ptr) { cudaFreeHost(out.host_ptr); out.host_ptr = nullptr; }
    }
    outputs_.clear();

    if (context_) { delete context_; context_ = nullptr; }
    if (engine_)  { delete engine_;  engine_  = nullptr; }
    if (runtime_) { delete runtime_; runtime_ = nullptr; }

    if (calibrator_) {
        calibrator_->shutdown();
        delete calibrator_;
        calibrator_ = nullptr;
    }

    if (graph_exec_) { cudaGraphExecDestroy(graph_exec_); graph_exec_ = nullptr; }
    if (graph_)      { cudaGraphDestroy(graph_);          graph_      = nullptr; }
    graph_captured_ = false;
    warmup_frames_  = 0;
}

} // namespace sd
