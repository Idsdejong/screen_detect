add_library(sd_gui STATIC
    gui_manager.cpp
    overlay.cpp
)

target_include_directories(sd_gui PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_SOURCE_DIR}/src"
)

target_link_libraries(sd_gui PUBLIC
    sd_core
    imgui
    d3d11.lib
    dxgi.lib
)
