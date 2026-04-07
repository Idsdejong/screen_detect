# screen-detect — Architecture Document (Final)

## 1. What This Is

A real-time screen capture and object recognition framework for games. It captures a region of the screen, runs inference on the GPU, tracks detected objects across frames, and executes configurable actions (aim assist, trigger bot, game-specific bots). The entire hot path — from pixel capture to detection result — stays on the GPU with zero CPU-GPU copies.

## 2. Hardware & Constraints

- GPU: NVIDIA RTX 3070 (8GB VRAM, compute capability 8.6, Ampere)
- Monitor: 2560×1440
- Detection region: configurable, typically 320×320 or 640×640 centered on screen
- OS: Windows 10/11
- NVIDIA-only. No AMD/Intel portability required.

## 3. Dependency Versions & Compatibility

| Dependency | Minimum Version | How Managed | Notes |
|---|---|---|---|
| CUDA Toolkit | 12.x | System install, CMake `enable_language(CUDA)` | Pin to exact minor version once known. |
| TensorRT | 10.x | System install, custom `FindTensorRT.cmake` | This document targets the TensorRT 10.x API. The builder API, `IExecutionContext` lifecycle, and plugin interfaces changed significantly from 8.x → 10.x. Code written against this spec will not compile against TensorRT 8.x without modification. |
| cuDNN | 9.x (matching TensorRT) | System install, found via TensorRT | TensorRT 10.x requires cuDNN 9.x. Version mismatch causes silent inference errors. |
| Windows SDK | 10.0.19041+ | Always available | Link `d3d11.lib`, `dxgi.lib`, `user32.lib`. |
| Dear ImGui | v1.91.x (pinned tag) | Vendored in `third_party/imgui/` | 4 core source files + D3D11 backend files. |
| nlohmann/json | v3.11.x (pinned tag) | Single header in `third_party/` | Config file parsing. |

TensorRT engines are not portable across TensorRT major versions, CUDA major versions, or GPU architectures. The engine cache (§9) encodes all three in its filename to prevent stale engine loading.

All dependency versions must be recorded in a `VERSIONS.md` at the project root once the development environment is set up. The CMakeLists.txt will enforce minimum versions via `find_package` version arguments and `cmake_minimum_required`.

## 4. Pipeline Overview

The system is a concurrent pipeline with four threads and a feedback loop:

```
┌─────────────┐    ┌──────────────────┐    ┌─────────────┐    ┌──────────────────┐
│   Capture    │───▶│   Inference      │───▶│   Tracker   │───▶│  Action          │
│   Thread     │    │   Thread         │    │  (optional)  │    │  Controller      │
│              │    │                  │    │             │    │  Thread          │
│  DXGI Desktop│    │  CUDA preprocess │    │  Per-object  │    │                  │
│  Duplication │    │  + TensorRT      │    │  velocity &  │    │  Behavior modules│
│              │    │  forward pass    │    │  prediction  │    │  + input backend │
└─────────────┘    └──────────────────┘    └─────────────┘    └──────────────────┘
       ▲                                                                │
       │                                                                │
       └──────────── action state feedback (IDLE/ACTING/COOLDOWN/       │
                     SETTLING) + QPC timestamps ────────────────────────┘

┌─────────────┐
│  GUI Thread  │  Reads shared state snapshots. Never blocks the pipeline.
│  (ImGui)     │  Separate D3D11 device context. Optional live preview.
└─────────────┘
```

## 5. Threading Model

### 5.1 Capture Thread (highest priority)

Runs the DXGI Desktop Duplication loop. Calls `AcquireNextFrame` on the selected monitor output, receives the full desktop as `ID3D11Texture2D`. This thread must never be blocked by any other thread.

The full desktop texture is captured every frame. The DXGI Desktop Duplication API does not support subregion capture — `AcquireNextFrame` always returns the complete output surface. Cropping to the detection region happens later in the CUDA preprocessing kernel (§8), which reads only the relevant pixel coordinates from the full texture. This costs nothing extra because it is simply different memory offsets in an already-mapped GPU surface.

Writes to a **triple buffer** of GPU textures (§6). Uses an atomic index to publish which buffer holds the latest frame. The inference thread reads the latest; if it is still busy, intermediate frames are silently dropped. This is intentional — we always want the freshest frame, not every frame.

Each published frame includes metadata:
- **QPC timestamp**: taken from `DXGI_OUTDUPL_FRAME_INFO::LastPresentTime`, which is a `QueryPerformanceCounter` value. This is the authoritative timestamp for the frame and is used throughout the pipeline for latency calculation and action state transitions (§7.3).
- Frame dimensions.
- Dirty rects from DXGI (available for future optimization, not used in v1).

### 5.2 Inference Thread

Waits for a new frame to be published (spin-check on atomic index with brief yield). Grabs the latest frame index, skipping any that arrived while it was busy.

Processing steps, all on GPU:
1. Map the D3D11 texture as a CUDA surface via `cudaGraphicsD3D11RegisterResource` (registered once at startup, mapped/unmapped per frame).
2. CUDA preprocessing kernel (§8): crop to detection region, resize to model input dimensions, convert BGRA→RGB planar, normalize to float. Single kernel pass.
3. TensorRT engine forward pass. Input is the preprocessed tensor already in GPU memory.
4. Postprocessing: for YOLO, decode boxes + NMS via the EfficientNMS TensorRT plugin (runs on GPU, avoids CPU-side NMS). For RT-DETR, boxes come out final — no NMS needed.
5. Copy detection results to CPU. This is the only GPU→CPU transfer in the hot path. The data is small: per detection, 6 floats (x1, y1, x2, y2, confidence, class_id) × at most ~100 detections = under 2.4 KB.
6. Map bounding box coordinates from model output space to screen space via the coordinate transform chain (§10).
7. Publish results to the shared state triple buffer (§6) with the originating frame's QPC timestamp.

### 5.3 Action Controller Thread

Reads latest detection results from shared state. Polls input state (`GetAsyncKeyState`) for activation keys and current mouse position.

Passes a `WorldSnapshot` to the currently active behavior module(s). Each module returns an `ActionIntent`. The action controller resolves conflicts (§7.4), applies humanization (§11.1), and executes through the input backend (§11).

Manages the action state machine (§7.3). Records all state transitions with QPC timestamps and publishes the current state to shared state so all other threads can read it.

### 5.4 GUI Thread

Runs Dear ImGui with its own D3D11 swapchain in a separate window. Uses a **separate D3D11 device** to avoid any contention with the capture pipeline's D3D11 device. The two devices are fully independent.

Reads from shared state only (never writes to pipeline state):
- Latest detection results (for drawing bounding boxes on preview).
- Timing stats (per-stage latency, FPS, frame age).
- Tracker state (object IDs, velocities, predictions).
- Action state (IDLE/ACTING/COOLDOWN/SETTLING).
- A downscaled preview frame (if live preview is enabled).

The live preview is optional and toggled in the GUI. When enabled, the inference thread writes a low-resolution copy of the preprocessed frame into a dedicated shared preview buffer at inference rate. If the GUI renders slower than inference, it displays a stale preview — no pipeline stall. The preview buffer is separate from the detection results buffer.

Configuration changes (only when the detection loop is stopped):
- Monitor selection.
- Detection region (position, size).
- Model / dataset selection (loads a different TensorRT engine).
- Active game profile (determines available behavior modules and their parameter defaults).
- Behavior module parameters (sensitivity, activation keys, etc.).

## 6. Synchronization: Triple Buffer Pattern

All shared data between threads uses the same lock-free triple buffer pattern.

Three slots exist. An atomic integer encodes which slot has which role:

- **Write slot**: the producer is currently writing here.
- **Latest slot**: the most recently completed write, ready for the consumer.
- **Read slot**: the consumer is currently reading here.

The producer writes to the write slot, then atomically swaps the write and latest indices. The consumer atomically swaps the latest and read indices, then reads from its new read slot. No mutex, no blocking, no contention. The only synchronization primitive is `std::atomic<uint64_t>` with a packed index encoding.

Worst case: the consumer reads data that is one producer cycle stale. For detection results, this means one inference cycle old — imperceptible.

Triple buffer instances in the system:

| Producer | Consumer(s) | Data |
|---|---|---|
| Capture thread | Inference thread | GPU texture index + frame metadata (QPC timestamp, dimensions) |
| Inference thread | Action controller, GUI | Detection results (boxes, classes, confidences, screen-space coords, frame QPC timestamp) |
| Inference thread | GUI | Downscaled preview frame (optional, only when preview enabled) |
| Action controller | Inference thread, Tracker, GUI | Action state (enum + QPC timestamp of last transition) |

The triple buffer is implemented as a generic `TripleBuffer<T>` template in `core/triple_buffer.h`. For GPU texture indices, `T` is a small struct (index + metadata). For detection results, `T` is a fixed-capacity array of detections. For the preview frame, `T` is a CPU-side pixel buffer.

## 7. Behavior Modules & Action System

### 7.1 WorldSnapshot (Input to Behavior Modules)

Every action cycle, the action controller assembles a snapshot and passes it to all active behavior modules:

```cpp
struct WorldSnapshot {
    // Detections from latest inference, in screen coordinates
    std::span<const Detection> detections;

    // Tracked objects (if tracker enabled): includes ID, velocity, predicted position
    std::span<const TrackedObject> tracked_objects;

    // Current keyboard and mouse button state
    InputState input_state;

    // Timing information
    struct {
        double inference_latency_ms;   // last inference cycle duration
        double frame_age_ms;           // QPC now minus frame's QPC timestamp
        double action_latency_ms;      // estimated time from intent to input event delivery
    } timing;

    // Current action state machine state
    ActionState action_state;

    // Screen geometry
    struct {
        int screen_width, screen_height;     // monitor resolution
        int region_x, region_y;              // detection region origin
        int region_w, region_h;              // detection region size
    } geometry;
};
```

### 7.2 ActionIntent (Output from Behavior Modules)

Each behavior module returns:

```cpp
struct ActionIntent {
    // Mouse movement intent. Ignored if has_mouse_delta is false.
    bool has_mouse_delta;
    float mouse_dx, mouse_dy;

    // Mouse click intent.
    enum class ClickType { NONE, LEFT, RIGHT, MIDDLE };
    ClickType mouse_click;
    float click_duration_ms;  // 0 = single frame press

    // Key press intent.
    uint16_t key_press;       // virtual key code, 0 = none
    float key_duration_ms;

    // Priority per output channel (higher wins).
    float mouse_move_priority;
    float mouse_click_priority;
    float key_press_priority;
};
```

### 7.3 Action State Machine

Four states, with transitions governed by QPC timestamps:

```
         action initiated
IDLE ──────────────────────▶ ACTING
  ▲                              │
  │                              │ last input event sent
  │                              │ (record completion_qpc)
  │                              ▼
  │                          COOLDOWN
  │                              │
  │                              │ new frame received with
  │                              │ PresentTime > completion_qpc
  │                              ▼
  │                          SETTLING
  │                              │
  │                              │ inference completes on a frame
  │                              │ captured after COOLDOWN entry
  │                              ▼
  └──────────────────────────────┘
```

**IDLE**: No action in progress. Detections are fully trusted. Behavior modules can issue new intents.

**ACTING**: Input events are being sent (mouse movement in progress, key held down). The screen is actively changing due to our input. Detections from frames captured before ACTING began are stale. The tracker coasts on predictions with ego-motion compensation (§7.6).

**COOLDOWN**: All input events for this action have been sent. `completion_qpc` is recorded via `QueryPerformanceCounter` at the moment the last input event is dispatched. The game has not yet rendered a frame reflecting our input. We wait until the capture thread delivers a frame whose `DXGI_OUTDUPL_FRAME_INFO::LastPresentTime` is greater than `completion_qpc`. This accounts for game render latency.

**SETTLING**: A post-action frame has been captured, but inference has not yet run on it. We wait for one complete inference cycle on a frame captured after the COOLDOWN→SETTLING transition. Once that inference completes, detections are trusted again and we transition to IDLE.

The action state (enum value + `completion_qpc` timestamp + transition timestamps) is published to the shared state triple buffer so all threads can read it.

### 7.4 Conflict Resolution Protocol

When multiple behavior modules are active simultaneously, the action controller resolves conflicts **per output channel independently**:

1. Collect all `ActionIntent` results from active modules.
2. For mouse movement: among all intents with `has_mouse_delta == true`, the one with the highest `mouse_move_priority` wins. Its delta is used; all others are discarded.
3. For mouse click: among all intents with `mouse_click != NONE`, the highest `mouse_click_priority` wins.
4. For key press: among all intents with `key_press != 0`, the highest `key_press_priority` wins.

This means different modules can own different channels in the same cycle. Aim assist can control mouse movement while trigger bot controls mouse click. If two modules compete for the same channel, the higher priority wins with no blending.

Priority values are `float` and can change per cycle. A module that is "locked on" to a target might raise its priority dynamically. The resolution is deterministic: in case of exact tie, the module registered first wins (registration order is defined in the game profile).

### 7.5 Behavior Module Descriptions

**Aim Assist**: Continuous smooth correction toward a predicted target position. Not a snap aimbot. Target selection is game-specific (closest to crosshair, highest threat class, specific class priority). The aim point within the bounding box is configurable per game — for an FPS, typically the top 20–30% of the box (head region), offset based on the game's character model proportions. Uses tracker predictions compensated for total pipeline latency. Outputs a mouse delta that is proportional to distance (stronger far, gentle close), smoothed over time, and only active while the activation key is held.

**Trigger Bot**: Fires when the crosshair is within a valid hit region of a detected object. Smart logic: estimates actual character silhouette within the bounding box (game-specific, e.g. a standing humanoid fills ~60–70% of box width), compensates for inference latency by estimating where the crosshair is *now* based on input history, adjusts the valid region based on target velocity × inference time, and adds configurable fire delay with randomization. Only active while the activation key is held.

**Game-Specific Bots**: Each game gets its own module with entirely custom logic. Flappy Bird: detect pipe gaps and bird position, compute click timing from trajectory prediction. Minesweeper: detect cell states, run constraint solver, click safe cells. These modules consume the same `WorldSnapshot` but their internal logic has nothing in common with aim assist or trigger bot.

### 7.6 Tracker: Ego-Motion Compensation

During ACTING, the camera is rotating because we are moving the mouse. Observed target movement in screen space is the sum of actual target movement and our camera motion. Without compensating, the tracker will attribute camera-induced pixel shifts to target velocity, producing incorrect predictions.

The action controller knows exactly how much mouse delta it is applying each cycle. This delta maps approximately to camera rotation, which maps to a pixel-space shift of all objects. The tracker subtracts the expected camera-induced shift from observed target displacement before updating velocity estimates.

The mapping from mouse delta to screen-space pixel shift depends on the game's mouse sensitivity setting. The game profile includes a `mouse_sensitivity` parameter (pixels of screen shift per unit of raw mouse delta). This does not need to be exact — even an approximate correction eliminates most of the ego-motion error. The user can calibrate it by moving the mouse a known amount and observing the screen shift, or by trial and error with the aim assist active.

When action state is ACTING or COOLDOWN:
- The tracker continues updating with ego-motion-compensated observations if new detections arrive.
- If no new trusted detections arrive, the tracker coasts on its last known velocity (after ego-motion subtraction), with increasing uncertainty over time.
- Tracks that cannot be re-associated after the viewpoint change (i.e., during SETTLING when new detections arrive but IoU with predicted positions is below threshold) are dropped and new tracks are started.

## 8. CUDA Preprocessing Kernel

The preprocessing kernel is the bridge between the captured DXGI texture and the TensorRT input tensor. It performs crop, resize, color conversion, and normalization in a single kernel launch.

### 8.1 Function Signature

```cpp
/**
 * Crops a region from the source BGRA surface, resizes it to the model input
 * dimensions, converts BGRA → RGB planar layout, and normalizes to float.
 *
 * @param input      CUDA surface object mapped from the D3D11 texture (BGRA8, full desktop)
 * @param output     Device pointer to TensorRT input buffer (float, RGB planar: [3, dst_h, dst_w])
 * @param src_x      Crop region left edge in source texture pixels
 * @param src_y      Crop region top edge in source texture pixels
 * @param src_w      Crop region width in source texture pixels
 * @param src_h      Crop region height in source texture pixels
 * @param dst_w      Model input width (e.g., 320 or 640)
 * @param dst_h      Model input height (e.g., 320 or 640)
 * @param mean       Per-channel normalization mean (RGB order), e.g., {0.0, 0.0, 0.0} for YOLO
 * @param std_dev    Per-channel normalization std  (RGB order), e.g., {1.0, 1.0, 1.0} for YOLO
 *                   (YOLO uses [0,1] range so mean=0 std=255; adjust per model)
 * @param scale      Pre-division scale factor applied before mean/std (typically 1.0/255.0)
 * @param stream     CUDA stream for async execution
 */
void preprocessFrame(
    cudaSurfaceObject_t input,
    float* output,
    int src_x, int src_y,
    int src_w, int src_h,
    int dst_w, int dst_h,
    const float mean[3],
    const float std_dev[3],
    float scale,
    cudaStream_t stream
);
```

### 8.2 Kernel Behavior

Each CUDA thread computes one output pixel at position `(out_x, out_y)`:
1. Map `(out_x, out_y)` to source coordinates via bilinear interpolation: `src_px = src_x + (out_x + 0.5) * (src_w / dst_w)`, `src_py = src_y + (out_y + 0.5) * (src_h / dst_h)`.
2. Read the source BGRA pixel from the CUDA surface using `surf2Dread`.
3. Convert BGRA → RGB (swap channels, drop alpha).
4. Normalize: `out = (pixel * scale - mean) / std_dev`.
5. Write to the output buffer in planar layout: R plane at offset `0`, G plane at offset `dst_w * dst_h`, B plane at offset `2 * dst_w * dst_h`.

The crop region parameters (`src_x`, `src_y`, `src_w`, `src_h`) are computed once when the detection region is configured and passed as kernel arguments each launch. If the detection region is centered on screen: `src_x = (screen_w - region_w) / 2`, `src_y = (screen_h - region_h) / 2`.

## 9. TensorRT Engine Lifecycle

### 9.1 Engine Building

TensorRT engines are GPU-architecture-specific and TensorRT-version-specific. An engine built on an RTX 3070 with TensorRT 10.2 will not run on an RTX 4080 or with TensorRT 10.4.

When a game profile is loaded and a model is selected:
1. Compute an engine cache key: `{model_hash}_{gpu_name}_{compute_capability}_{tensorrt_version}`. Example: `yolov8n_abc123_RTX3070_86_10.2.engine`.
2. Check if a cached engine file exists alongside the ONNX model.
3. If cached engine matches: deserialize and load. This takes ~1–2 seconds.
4. If no cache or mismatch: build from ONNX. This takes 30 seconds to several minutes depending on model size. The GUI shows a progress indicator. The built engine is saved to the cache path.

### 9.2 Engine Configuration

Build-time optimizations:
- FP16 precision enabled (Ampere supports it natively, roughly 2× throughput over FP32).
- Optimal batch size = 1 (single frame inference).
- Workspace size: 256MB (sufficient for YOLOv8 and RT-DETR variants on 8GB VRAM).
- Input dimensions fixed to the configured model input size (e.g., 320×320 or 640×640). Not dynamic — rebuilding the engine when the user changes model input size is acceptable since this only happens when the loop is stopped.

### 9.3 Model Compatibility

The inference module accepts any ONNX model that:
- Has a single image input tensor of shape `[1, 3, H, W]` (float32).
- Has output tensors decodable as object detections (bounding boxes + class scores).

Postprocessing (box decoding, NMS) is model-family-specific. The game profile specifies which postprocessor to use (`yolov8`, `rt-detr`, or `custom`). Adding a new model family requires implementing a new postprocessor — the rest of the pipeline is unchanged.

## 10. Coordinate Transform Chain

All behavior modules and the GUI work in screen coordinates. The transform from model output to screen space is applied once during inference postprocessing.

```
Model output coordinates
    (e.g., 0–640 in model input space, as emitted by the model)
    │
    │  scale_x = detection_region_w / model_input_w
    │  scale_y = detection_region_h / model_input_h
    ▼
Detection region coordinates
    (e.g., 0–320 in crop space, if region is 320×320)
    │
    │  offset_x = detection_region_origin_x  (screen-space x of crop top-left)
    │  offset_y = detection_region_origin_y  (screen-space y of crop top-left)
    ▼
Screen coordinates
    (absolute pixel position on the selected monitor)
    │
    │  For SendInput: further mapped to normalized 0–65535 range
    │  offset by monitor origin in virtual desktop space if needed
    ▼
Input coordinates
    (what the input backend expects)
```

The scale and offset values are computed once when the detection region is configured and stored in a `CoordinateTransform` struct:

```cpp
struct CoordinateTransform {
    float scale_x;   // detection_region_w / model_input_w
    float scale_y;   // detection_region_h / model_input_h
    float offset_x;  // detection_region_origin_x (screen pixels)
    float offset_y;  // detection_region_origin_y (screen pixels)
};

// Applied to each detection box:
// screen_x1 = model_x1 * scale_x + offset_x
// screen_y1 = model_y1 * scale_y + offset_y
```

This transform is applied in the inference postprocessor. All downstream consumers receive screen-space coordinates.

## 11. Input Backend

### 11.1 Interface

```cpp
class InputBackend {
public:
    virtual ~InputBackend() = default;
    virtual void moveMouseRelative(int dx, int dy) = 0;
    virtual void moveMouseAbsolute(int x, int y) = 0;
    virtual void mouseDown(MouseButton button) = 0;
    virtual void mouseUp(MouseButton button) = 0;
    virtual void keyDown(uint16_t vkCode) = 0;
    virtual void keyUp(uint16_t vkCode) = 0;
};
```

Initial implementation: `SendInputBackend` using the Windows `SendInput` API.

Future implementations: virtual HID driver, hardware USB HID (Arduino/Teensy). The behavior modules and action controller do not change — only the backend implementation is swapped via the game profile config.

### 11.2 Mouse Movement Humanization

Applied by the action controller between the behavior module's intent and the input backend call. The behavior module outputs a raw desired delta; humanization transforms it into a sequence of smaller input events spread over time.

- **Path interpolation**: The raw delta is converted into a Bézier curve (cubic, with slight random curvature). The curve is sampled at ~1ms intervals to produce a sequence of small relative moves.
- **Acceleration profile**: Fast initial movement, decelerating approach. Mimics human ballistic pointing (Fitts's Law dynamics).
- **Noise injection**: Gaussian noise added to each sample point. Amplitude is configurable per profile (higher = more human-looking, lower = more precise).
- **Micro-overshoot**: With configurable probability, the path overshoots the target by a small amount, then corrects. Overshoot distance is proportional to movement magnitude.
- **Timing jitter**: The intervals between input events vary slightly (±0.5ms) to avoid perfectly regular spacing.

Humanization intensity is configurable per behavior module. Aim assist uses moderate humanization (smooth but not robotic). A game bot that doesn't need to look human can disable it entirely.

### 11.3 Anti-Cheat Considerations

**Screen capture**: DXGI Desktop Duplication reads from the DWM compositor. No injection into the game process, no hooking, no memory access. Kernel-level anti-cheats (EAC, BattlEye, Vanguard) do not flag this. Requires borderless windowed mode — fullscreen exclusive bypasses DWM and breaks Desktop Duplication.

**Input**: `SendInput` is a standard Windows API. Some anti-cheats flag synthetic input by checking the `LLKHF_INJECTED` flag on low-level hooks or by monitoring the input call source. The humanization layer makes the movement pattern less suspicious but does not change the input source. Hardware HID input (future backend) is indistinguishable from a physical mouse at the software level.

## 12. Object Tracker

Optional per game profile. When enabled, it sits between inference results and behavior modules.

### 12.1 Responsibilities

**Identity persistence**: Match detections across frames using IoU between predicted positions and new detections. Hungarian algorithm or greedy matching. When a detection goes unmatched for N consecutive frames (configurable, default 5), the track is dropped. New unmatched detections start new tracks.

**Position history**: Per-track ring buffer of the last M positions with QPC timestamps (configurable, default 10).

**Velocity estimation**: Computed from position history. Exponential moving average over recent deltas, weighted by recency. Units: pixels per millisecond in screen space.

**Future position prediction**: `predicted_pos = current_pos + velocity * (inference_latency + action_latency)`. This is what behavior modules use for targeting — not the raw detection position.

### 12.2 Ego-Motion Compensation

During ACTING and COOLDOWN states, the action controller publishes the mouse delta it is applying each cycle. The tracker reads this from shared state.

The game profile includes a `mouse_sensitivity` parameter: the approximate number of screen-space pixels that shift per unit of raw mouse input delta. This is not required to be exact. Even approximate values (within 20–30%) eliminate most ego-motion error.

For each tracker update during ACTING/COOLDOWN:
1. Read the action controller's cumulative mouse delta since the last tracker update.
2. Compute the expected screen-space shift: `ego_shift = mouse_delta * mouse_sensitivity`.
3. Subtract `ego_shift` from each tracked object's observed displacement before updating velocity estimates.

If `mouse_sensitivity` is set to 0 or not configured, ego-motion compensation is disabled and the tracker falls back to raw observations (which will be noisy during camera movement but will not crash or produce garbage).

### 12.3 Behavior During Action States

| State | Tracker behavior |
|---|---|
| IDLE | Normal: associate detections, update velocity, predict. |
| ACTING | Ego-motion-compensated updates if new detections arrive. Coast on corrected velocity if no detections. Increase position uncertainty over time. |
| COOLDOWN | Same as ACTING. The camera may still be settling from momentum. |
| SETTLING | New detections arrive from the post-action viewpoint. Re-associate tracks. Tracks that fail re-association (IoU below threshold with all predictions) are dropped; new tracks are started. Velocity estimates are reset for re-associated tracks (the reference frame has changed). |

## 13. Dataset / Game Profile System

```
profiles/
├── minecraft/
│   ├── profile.json
│   ├── behaviors/
│   │   ├── aim_assist.json
│   │   └── trigger_bot.json
│   └── models/
│       ├── mobs.onnx
│       └── mobs_abc123_RTX3070_86_10.2.engine  (auto-generated cache)
├── flappybird/
│   ├── profile.json
│   ├── behaviors/
│   │   └── autoplay.json
│   └── models/
│       └── pipes_and_bird.onnx
```

### 13.1 profile.json Structure

```json
{
    "name": "Minecraft",
    "model": "models/mobs.onnx",
    "model_input_size": [640, 640],
    "postprocessor": "yolov8",
    "detection_region": {
        "width": 640,
        "height": 640,
        "center_on_screen": true
    },
    "tracker": {
        "enabled": true,
        "max_lost_frames": 5,
        "history_length": 10,
        "mouse_sensitivity": 3.5
    },
    "behaviors": ["aim_assist", "trigger_bot"],
    "class_names": ["zombie", "skeleton", "creeper", "spider", "player"]
}
```

When a profile is selected in the GUI, only the listed behaviors become available, and their parameter panels are loaded from the corresponding JSON files. The model is loaded and the TensorRT engine is built/cached as described in §9.

## 14. Latency Budget

Target: minimize total time from screen update to first action input event.

| Stage | Estimated Time | Notes |
|---|---|---|
| DXGI AcquireNextFrame | < 1ms | Excludes waiting for new frame availability |
| CUDA interop map/unmap | < 0.5ms | Resource registered once; per-frame map is cheap |
| Preprocessing kernel | < 0.5ms | Single kernel, 320×320 output |
| TensorRT inference (YOLOv8n, 320×320, FP16) | 2–5ms | RTX 3070. Dominant cost. |
| Postprocessing + coordinate transform | < 0.5ms | GPU-side NMS via plugin or NMS-free model |
| GPU→CPU result copy | < 0.1ms | ~2 KB of detection data |
| Tracker update | < 0.1ms | CPU, trivial |
| Behavior module decision | < 0.1ms | CPU, trivial |
| Action execution (first input event) | < 1ms | SendInput dispatch |
| **Total pipeline latency** | **~5–9ms** | Frame capture to first input event |

This budget does not include:
- Time waiting for a new frame from DXGI (depends on game FPS and vsync — typically 6–16ms at 60–165Hz).
- Time for the full humanized mouse movement to complete (spread over multiple frames).
- COOLDOWN + SETTLING duration after an action (one game frame + one inference cycle, roughly 10–25ms).

The inference time is the dominant cost and the primary optimization target. Switching from 640×640 to 320×320 input roughly halves inference time. Using RT-DETR eliminates NMS latency. These are the first levers to pull if the budget is too tight.

## 15. VRAM Budget

RTX 3070 has 8GB.

| Resource | Estimated VRAM | Notes |
|---|---|---|
| DXGI desktop texture (triple buffer) | ~30MB | 2560×1440 × 4 bytes × 3 |
| TensorRT engine (YOLOv8n, FP16) | ~20–50MB | Weights + layer metadata |
| TensorRT execution workspace | ~256MB | Configured at build time |
| CUDA preprocessing buffers | ~5MB | Input surface + output tensor (320×320 or 640×640, float) |
| ImGui rendering (separate device) | ~10–20MB | Vertex buffers, font atlas, render targets |
| Preview frame buffer (optional) | ~1MB | Low-res CPU-side copy |
| OS / driver overhead | ~500MB | Typical for NVIDIA driver + D3D11 |
| **Total** | **~850MB** | Well within 8GB |

Larger models (YOLOv8m, RT-DETR-L) increase the engine and workspace sizes but remain comfortably within budget.

## 16. Project Structure

```
screen-detect/
├── CMakeLists.txt                   // Top-level. Enables CUDA, finds TensorRT, Windows SDK.
├── VERSIONS.md                      // Pinned dependency versions for this build environment.
├── cmake/
│   └── FindTensorRT.cmake           // Custom find module for TensorRT.
├── third_party/
│   ├── imgui/                       // Dear ImGui (pinned version, vendored).
│   └── nlohmann/
│       └── json.hpp                 // Single-header JSON library (pinned version).
├── src/
│   ├── capture/
│   │   ├── dxgi_capture.h/.cpp      // DXGI Desktop Duplication wrapper. Pure D3D11, no CUDA.
│   │   └── frame_buffer.h           // Triple-buffer GPU texture management.
│   ├── inference/
│   │   ├── tensorrt_engine.h/.cpp   // TensorRT engine builder, cache, deserialization, inference.
│   │   ├── preprocessor.h/.cu       // CUDA crop/resize/normalize kernel (§8).
│   │   └── postprocessor.h/.cpp     // Detection decoding, coordinate transform (§10).
│   ├── interop/
│   │   └── d3d_cuda_interop.h/.cu   // D3D11↔CUDA resource registration and mapping.
│   ├── tracker/
│   │   ├── object_tracker.h/.cpp    // Multi-object tracker with ID persistence.
│   │   └── predictor.h/.cpp         // Velocity estimation, ego-motion compensation, prediction.
│   ├── action/
│   │   ├── action_controller.h/.cpp // State machine (§7.3), humanization (§11.1), module orchestration.
│   │   ├── input_backend.h          // Abstract input interface (§11.1).
│   │   ├── sendinput_backend.h/.cpp // Windows SendInput implementation.
│   │   └── behaviors/
│   │       ├── behavior.h           // Base behavior module interface.
│   │       ├── aim_assist.h/.cpp
│   │       ├── trigger_bot.h/.cpp
│   │       └── flappy_bot.h/.cpp    // Example game-specific bot.
│   ├── core/
│   │   ├── triple_buffer.h          // Lock-free triple buffer template (§6).
│   │   ├── shared_state.h           // All shared data structures.
│   │   ├── timing.h                 // QPC helpers, latency tracking, clock utilities.
│   │   ├── config.h/.cpp            // Profile loading, JSON parsing.
│   │   └── coordinate_transform.h   // Scale + offset struct and helpers (§10).
│   ├── gui/
│   │   ├── gui_manager.h/.cpp       // ImGui setup, own D3D11 device, main loop.
│   │   ├── panels/                  // Individual GUI panels (config, preview, stats, latency).
│   │   └── overlay.h/.cpp           // Bounding box drawing on preview image.
│   └── main.cu                      // Entry point, thread creation, startup/shutdown sequencing.
├── profiles/                        // Per-game configuration and models.
│   └── example/
│       ├── profile.json
│       ├── behaviors/
│       │   └── trigger_bot.json
│       └── models/
│           └── model.onnx
└── tests/
    ├── test_triple_buffer.cpp
    ├── test_coordinate_transform.cpp
    ├── test_tracker.cpp
    └── test_action_state_machine.cpp
```

Note: `dxgi_capture` uses `.cpp`, not `.cu`. DXGI Desktop Duplication is pure Win32/D3D11 API with no CUDA. Only files that contain CUDA kernels or CUDA API calls use the `.cu` extension.

Each subdirectory under `src/` builds as a static library via CMake `add_library(... STATIC ...)`. The main executable links them all. This keeps compilation incremental and allows unit testing of individual components without building the entire pipeline.

## 17. Development Phases

### Phase 1 — Project Skeleton
CMakeLists.txt with CUDA, TensorRT, D3D11/DXGI all linking. `FindTensorRT.cmake`. Directory structure. `main.cu` that creates a D3D11 device, queries CUDA device properties, and exits. `VERSIONS.md` populated. Proves the build works.

### Phase 2 — Capture + Interop
`DxgiCapture` class wrapping Desktop Duplication. Triple-buffered texture ring (`FrameBuffer`). CUDA interop mapping (`D3DCudaInterop`). Trivial CUDA kernel reading from the mapped texture. QPC timestamp plumbing. Latency measurement of the capture path.

### Phase 3 — Inference Pipeline
`Preprocessor` CUDA kernel (§8). `TensorrtEngine` class with ONNX→engine building, caching, and inference. `Postprocessor` with YOLOv8 box decoding. `CoordinateTransform`. End-to-end: capture frame → preprocess → infer → print detections in screen coordinates.

### Phase 4 — Trigger Bot (End-to-End Proof)
`TripleBuffer<T>` template. `SharedState`. `ActionController` with four-state machine. `SendInputBackend`. `TriggerBot` behavior module (simple: crosshair in box → click). Activation key polling. Full pipeline running on separate threads. This is the first version that does something observable.

### Phase 5 — Tracker + Aim Assist
`ObjectTracker` with ID persistence, velocity estimation, ego-motion compensation. `AimAssist` behavior module with smooth correction and predicted targeting. Humanized mouse movement. Full action state machine exercised.

### Phase 6 — GUI
Dear ImGui on a separate D3D11 device. Monitor selection, detection region config, profile/model selection. Live preview with bounding box overlay. Latency stats. All read-only from shared state.

### Phase 7 — Polish
Profile system with JSON configs. TensorRT engine caching with version-aware keys. RT-DETR as alternative model family. Additional game-specific behavior modules. Conflict resolution between simultaneous modules.