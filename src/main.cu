#include <cstdio>
#include <cstdlib>
#include <string>
#include <filesystem>

#include <cuda_runtime.h>
#include <cuda_d3d11_interop.h>
#include <d3d11.h>
#include <dxgi.h>

#include "core/timing.h"
#include "core/detection.h"
#include "core/coordinate_transform.h"
#include "capture/dxgi_capture.h"
#include "capture/frame_buffer.h"
#include "interop/d3d_cuda_interop.h"
#include "inference/preprocessor.h"
#include "inference/tensorrt_engine.h"
#include "inference/postprocessor.h"

#pragma comment(lib, "d3d11.lib")
#pragma comment(lib, "dxgi.lib")

namespace fs = std::filesystem;

// ── D3D11 / CUDA init ─────────────────────────────────────────────

struct D3D11State {
    ID3D11Device*        device  = nullptr;
    ID3D11DeviceContext* context = nullptr;
    IDXGIAdapter*        adapter = nullptr;
};

static bool createD3D11Device(D3D11State& out) {
    D3D_FEATURE_LEVEL requested[] = { D3D_FEATURE_LEVEL_11_0 };
    D3D_FEATURE_LEVEL obtained{};
    HRESULT hr = D3D11CreateDevice(
        nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0,
        requested, 1, D3D11_SDK_VERSION,
        &out.device, &obtained, &out.context
    );
    if (FAILED(hr)) { std::printf("[ERROR] D3D11CreateDevice failed (0x%08lX)\n", hr); return false; }

    IDXGIDevice* dxgi = nullptr;
    out.device->QueryInterface(__uuidof(IDXGIDevice), reinterpret_cast<void**>(&dxgi));
    dxgi->GetAdapter(&out.adapter);
    dxgi->Release();

    DXGI_ADAPTER_DESC desc{};
    out.adapter->GetDesc(&desc);
    std::printf("[D3D11] Device: %ls  VRAM: %zu MB\n",
                desc.Description, desc.DedicatedVideoMemory / (1024 * 1024));
    return true;
}

static void releaseD3D11(D3D11State& s) {
    if (s.adapter) s.adapter->Release();
    if (s.context) s.context->Release();
    if (s.device)  s.device->Release();
    s = {};
}

static bool initCudaForD3D11(IDXGIAdapter* adapter) {
    int cuda_device = -1;
    cudaError_t err = cudaD3D11GetDevice(&cuda_device, adapter);
    if (err != cudaSuccess) { std::printf("[ERROR] cudaD3D11GetDevice: %s\n", cudaGetErrorString(err)); return false; }
    err = cudaSetDevice(cuda_device);
    if (err != cudaSuccess) { std::printf("[ERROR] cudaSetDevice: %s\n", cudaGetErrorString(err)); return false; }

    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, cuda_device);
    std::printf("[CUDA]  Device %d: %s  SM %d.%d  %d SMs  %zu MB\n",
                cuda_device, prop.name, prop.major, prop.minor,
                prop.multiProcessorCount, prop.totalGlobalMem / (1024 * 1024));
    return true;
}

// ── Phase 3: end-to-end inference pipeline ─────────────────────────

static bool runInferencePipeline(D3D11State& d3d, const std::string& onnx_path) {
    using namespace sd;

    // ── Capture setup ──────────────────────────────────────────────
    DxgiCapture capture;
    if (!capture.init(d3d.device, 0)) return false;

    uint32_t desktop_w = capture.width();
    uint32_t desktop_h = capture.height();

    const uint32_t REGION_W = 640;
    const uint32_t REGION_H = 640;
    CaptureRegion region = CaptureRegion::centered(desktop_w, desktop_h, REGION_W, REGION_H);

    FrameBuffer frame_buffer;
    if (!frame_buffer.init(d3d.device, REGION_W, REGION_H)) return false;

    ID3D11Texture2D* tex_ptrs[FrameBuffer::BUFFER_COUNT];
    for (int i = 0; i < FrameBuffer::BUFFER_COUNT; ++i)
        tex_ptrs[i] = frame_buffer.texture(i);

    D3DCudaInterop interop;
    if (!interop.init(tex_ptrs, FrameBuffer::BUFFER_COUNT)) return false;

    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);

    // ── TensorRT engine ────────────────────────────────────────────
    const int MODEL_W = 640;
    const int MODEL_H = 640;

    TensorrtEngine engine;
    TensorrtEngine::Config eng_cfg;
    eng_cfg.onnx_path    = onnx_path;
    eng_cfg.model_width  = MODEL_W;
    eng_cfg.model_height = MODEL_H;
    eng_cfg.workspace_mb = 256;
    eng_cfg.fp16         = true;

    std::printf("\n[Pipeline] Loading TensorRT engine...\n");
    if (!engine.init(eng_cfg)) return false;

    // ── Preprocessor input buffer ──────────────────────────────────
    size_t input_bytes = 1 * 3 * MODEL_H * MODEL_W * sizeof(float);
    float* d_input = nullptr;
    cudaMalloc(&d_input, input_bytes);

    // YOLO normalization: pixel / 255.0, mean=0, std=1
    float mean[3]    = { 0.0f, 0.0f, 0.0f };
    float std_dev[3] = { 1.0f, 1.0f, 1.0f };
    float scale      = 1.0f / 255.0f;

    // ── Postprocessor ──────────────────────────────────────────────
    CoordinateTransform transform;
    transform.scale_x  = static_cast<float>(REGION_W) / MODEL_W;
    transform.scale_y  = static_cast<float>(REGION_H) / MODEL_H;
    transform.offset_x = static_cast<float>(region.x);
    transform.offset_y = static_cast<float>(region.y);

    Postprocessor postproc;
    Postprocessor::Config pp_cfg;
    pp_cfg.type                 = "yolov8";
    pp_cfg.confidence_threshold = 0.25f;
    pp_cfg.nms_threshold        = 0.45f;
    pp_cfg.max_detections       = 100;
    postproc.init(pp_cfg, transform);

    // ── Pipeline loop ──────────────────────────────────────────────
    const int TARGET_FRAMES = 30;
    int frames = 0, attempts = 0;
    double total_preprocess_ms = 0;
    double total_infer_ms      = 0;
    double total_postproc_ms   = 0;
    int    total_detections    = 0;

    std::printf("\n[Pipeline] Running %d frames: capture -> preprocess -> infer -> postprocess\n\n",
                TARGET_FRAMES);

    while (frames < TARGET_FRAMES && attempts < TARGET_FRAMES * 20) {
        ++attempts;

        // 1. Capture
        if (!capture.acquireFrame(100)) {
            if (capture.needsReinit()) break;
            continue;
        }
        capture.copyRegionTo(frame_buffer.writeTexture(), region);
        auto& meta = frame_buffer.writeMetadata();
        meta.qpc_timestamp = capture.frameTimestamp();
        meta.width = REGION_W;
        meta.height = REGION_H;
        capture.releaseFrame();
        frame_buffer.publish();
        frame_buffer.consume();

        // 2. Map to CUDA
        int read_idx = frame_buffer.readIndex();
        interop.map(read_idx, stream);

        // 3. Preprocess
        int64_t t_pre = qpcNow();
        preprocessFrame(
            interop.surface(read_idx), d_input,
            0, 0, REGION_W, REGION_H,
            MODEL_W, MODEL_H,
            mean, std_dev, scale, stream
        );
        cudaStreamSynchronize(stream);
        double preprocess_ms = qpcElapsedMs(t_pre);

        interop.unmap(read_idx, stream);

        // 4. Inference
        int64_t t_infer = qpcNow();
        engine.infer(d_input, stream);
        double infer_ms = qpcElapsedMs(t_infer);

        // 5. Postprocess
        int64_t t_post = qpcNow();
        auto detections = postproc.process(engine.outputs());
        double postproc_ms = qpcElapsedMs(t_post);

        ++frames;
        total_preprocess_ms += preprocess_ms;
        total_infer_ms      += infer_ms;
        total_postproc_ms   += postproc_ms;
        total_detections    += static_cast<int>(detections.size());

        double frame_age_ms = qpcToMs(qpcNow() - meta.qpc_timestamp);

        if (frames <= 3 || frames == TARGET_FRAMES) {
            std::printf("  Frame %2d: pre=%.2fms  infer=%.2fms  post=%.2fms  "
                        "age=%.1fms  detections=%zu\n",
                        frames, preprocess_ms, infer_ms, postproc_ms,
                        frame_age_ms, detections.size());

            // Print first few detections
            for (size_t d = 0; d < std::min(detections.size(), size_t(5)); ++d) {
                const auto& det = detections[d];
                std::printf("    [%d] class=%d  conf=%.2f  box=(%.0f,%.0f)-(%.0f,%.0f)\n",
                            static_cast<int>(d), det.class_id, det.confidence,
                            det.x1, det.y1, det.x2, det.y2);
            }
            if (detections.size() > 5)
                std::printf("    ... +%zu more\n", detections.size() - 5);

        } else if (frames == 4) {
            std::printf("  ...\n");
        }
    }

    // ── Summary ────────────────────────────────────────────────────
    if (frames > 0) {
        double n = frames;
        double avg_pipe = (total_preprocess_ms + total_infer_ms + total_postproc_ms) / n;
        std::printf("\n[Pipeline] %d frames completed\n", frames);
        std::printf("  Avg preprocess: %.2fms\n", total_preprocess_ms / n);
        std::printf("  Avg inference:  %.2fms\n", total_infer_ms / n);
        std::printf("  Avg postproc:   %.2fms\n", total_postproc_ms / n);
        std::printf("  Avg pipeline:   %.2fms  (%.0f FPS potential)\n", avg_pipe, 1000.0 / avg_pipe);
        std::printf("  Avg detections: %.1f per frame\n", total_detections / n);
    }

    // Cleanup
    cudaFree(d_input);
    cudaStreamDestroy(stream);
    interop.shutdown();
    frame_buffer.shutdown();
    capture.shutdown();
    engine.shutdown();

    return frames > 0;
}

// ── Entry point ────────────────────────────────────────────────────

int main(int argc, char* argv[]) {
    std::printf("=== screen-detect  Phase 3: Inference Pipeline ===\n\n");

    // Accept ONNX model path as argument
    std::string onnx_path;
    if (argc >= 2) {
        onnx_path = argv[1];
    } else {
        // Look for any .onnx in profiles/ — try both relative and project root
        for (const char* base : { "profiles", "../profiles", "../../profiles" }) {
            if (!fs::is_directory(base)) continue;
            for (auto& entry : fs::recursive_directory_iterator(base)) {
                if (entry.path().extension() == ".onnx") {
                    onnx_path = fs::canonical(entry.path()).string();
                    break;
                }
            }
            if (!onnx_path.empty()) break;
        }
    }

    if (onnx_path.empty() || !fs::exists(onnx_path)) {
        std::printf("[ERROR] No ONNX model found.\n");
        std::printf("  Usage: screen-detect.exe <path/to/model.onnx>\n");
        std::printf("  Or place a .onnx file in profiles/\n\n");
        std::printf("  Download YOLOv8n for testing:\n");
        std::printf("    curl -L -o profiles/example/models/yolov8n.onnx "
                     "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.onnx\n");
        return 1;
    }

    std::printf("[Model] %s\n\n", onnx_path.c_str());

    D3D11State d3d;
    if (!createD3D11Device(d3d)) return 1;
    if (!initCudaForD3D11(d3d.adapter)) { releaseD3D11(d3d); return 1; }

    bool ok = runInferencePipeline(d3d, onnx_path);

    releaseD3D11(d3d);
    std::printf("\n=== Phase 3 %s ===\n", ok ? "OK" : "FAILED");
    return ok ? 0 : 1;
}
