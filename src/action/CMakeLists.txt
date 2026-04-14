add_library(sd_action STATIC
    action_controller.cpp
    sendinput_backend.cpp
    behaviors/action_2.cpp
    behaviors/action_1.cpp
    behaviors/action_3.cpp
    behaviors/flappy_bot.cpp
)

target_include_directories(sd_action PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_SOURCE_DIR}/src"
)

target_link_libraries(sd_action PUBLIC
    sd_core
    sd_tracker
    user32.lib
)
