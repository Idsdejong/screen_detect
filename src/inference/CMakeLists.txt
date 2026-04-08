add_library(sd_inference STATIC
    tensorrt_engine.cpp
    preprocessor.cu
    postprocessor.cpp
    yolo26_postprocessor.cpp
    rfdetr_postprocessor.cpp
    int8_calibrator.cpp
)

target_include_directories(sd_inference PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_SOURCE_DIR}/src"
    "${CMAKE_SOURCE_DIR}/third_party"
)

target_link_libraries(sd_inference PUBLIC
    sd_core
    TensorRT::nvinfer
    TensorRT::nvinfer_plugin
    TensorRT::nvonnxparser
    CUDA::cudart
)
