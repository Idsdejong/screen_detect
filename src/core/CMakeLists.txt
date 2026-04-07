add_library(sd_core STATIC
    config.cpp
    graphics_device.cu
)

target_include_directories(sd_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_SOURCE_DIR}/src"
)

target_link_libraries(sd_core PUBLIC
    nlohmann_json
    CUDA::cudart
    d3d11.lib
    dxgi.lib
)
