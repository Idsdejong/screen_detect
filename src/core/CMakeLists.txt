add_library(sd_core STATIC
    config.cpp
)

target_include_directories(sd_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_SOURCE_DIR}/src"
)

target_link_libraries(sd_core PUBLIC
    nlohmann_json
)
