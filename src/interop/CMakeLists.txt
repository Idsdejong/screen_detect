add_library(sd_interop STATIC
    d3d_cuda_interop.cu
)

target_include_directories(sd_interop PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_SOURCE_DIR}/src"
)

target_link_libraries(sd_interop PUBLIC
    sd_core
    CUDA::cudart
    d3d11.lib
)
