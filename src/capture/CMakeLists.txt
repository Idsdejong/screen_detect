add_library(sd_capture STATIC
    dxgi_capture.cpp
    frame_buffer.cpp
)

target_include_directories(sd_capture PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_SOURCE_DIR}/src"
)

target_link_libraries(sd_capture PUBLIC
    sd_core
    d3d11.lib
    dxgi.lib
)
