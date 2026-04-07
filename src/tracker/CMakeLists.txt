add_library(sd_tracker STATIC
    object_tracker.cpp
    predictor.cpp
)

target_include_directories(sd_tracker PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_SOURCE_DIR}/src"
)

target_link_libraries(sd_tracker PUBLIC
    sd_core
)
