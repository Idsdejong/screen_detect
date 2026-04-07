cmake_minimum_required(VERSION 3.28)
project(screen-detect LANGUAGES CXX CUDA)

# ── C++ / CUDA standards ────────────────────────────────────────────
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Target Ampere (RTX 3070 = SM 86)
set(CMAKE_CUDA_ARCHITECTURES 86)

# Use shared CUDA runtime (avoid duplicate symbols with cudart_static)
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)

# ── Module path ─────────────────────────────────────────────────────
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

# ── TensorRT ────────────────────────────────────────────────────────
set(TensorRT_ROOT "C:/TensorRT-10.16.0.72" CACHE PATH "TensorRT installation root")
find_package(TensorRT 10 REQUIRED)

# ── CUDA Toolkit (for cudart, cuda_runtime.h etc.) ──────────────────
find_package(CUDAToolkit 12.6 REQUIRED)

# ── Third-party libraries ───────────────────────────────────────────

# Dear ImGui (static library from vendored sources)
add_library(imgui STATIC
    third_party/imgui/imgui.cpp
    third_party/imgui/imgui_draw.cpp
    third_party/imgui/imgui_tables.cpp
    third_party/imgui/imgui_widgets.cpp
    third_party/imgui/imgui_demo.cpp
    third_party/imgui/imgui_impl_dx11.cpp
    third_party/imgui/imgui_impl_win32.cpp
)
target_include_directories(imgui PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/third_party/imgui")
target_link_libraries(imgui PUBLIC d3d11.lib dxgi.lib)

# nlohmann/json (header-only interface library)
add_library(nlohmann_json INTERFACE)
target_include_directories(nlohmann_json INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/third_party")

# ── Source subdirectories (each builds a static library) ────────────
add_subdirectory(src/core)
add_subdirectory(src/capture)
add_subdirectory(src/interop)
add_subdirectory(src/inference)
add_subdirectory(src/tracker)
add_subdirectory(src/action)
add_subdirectory(src/gui)

# ── Main executable ─────────────────────────────────────────────────
add_executable(screen-detect
    src/main.cu
    src/application.cu
    src/pipeline.cu
)

target_link_libraries(screen-detect PRIVATE
    sd_core
    sd_capture
    sd_interop
    sd_inference
    sd_tracker
    sd_action
    sd_gui
    imgui
    nlohmann_json
    TensorRT::nvinfer
    TensorRT::nvinfer_plugin
    TensorRT::nvonnxparser
    CUDA::cudart
    d3d11.lib
    dxgi.lib
    user32.lib
)

target_include_directories(screen-detect PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

# Copy runtime DLLs next to the exe so they take priority over anything in PATH.
if(WIN32)
    add_custom_command(TARGET screen-detect POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${CUDAToolkit_BIN_DIR}/cudart64_12.dll"
            "$<TARGET_FILE_DIR:screen-detect>"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${TensorRT_ROOT}/bin/nvinfer_10.dll"
            "$<TARGET_FILE_DIR:screen-detect>"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${TensorRT_ROOT}/bin/nvinfer_plugin_10.dll"
            "$<TARGET_FILE_DIR:screen-detect>"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${TensorRT_ROOT}/bin/nvonnxparser_10.dll"
            "$<TARGET_FILE_DIR:screen-detect>"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${TensorRT_ROOT}/bin/nvinfer_builder_resource_sm86_10.dll"
            "$<TARGET_FILE_DIR:screen-detect>"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${TensorRT_ROOT}/bin/nvinfer_dispatch_10.dll"
            "$<TARGET_FILE_DIR:screen-detect>"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${TensorRT_ROOT}/bin/nvinfer_lean_10.dll"
            "$<TARGET_FILE_DIR:screen-detect>"
        COMMENT "Copying CUDA and TensorRT runtime DLLs to output directory"
    )
endif()
