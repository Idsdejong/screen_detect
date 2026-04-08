#pragma once

#include "core/config.h"
#include "core/graphics_device.h"
#include "gui/gui_state.h"
#include "gui/gui_manager.h"
#include "pipeline.h"

namespace sd {

class Application {
public:
    int run();

private:
    AppConfig      config_;
    GraphicsDevice device_;
    Pipeline       pipeline_;
    GuiState       gui_state_;
    GuiManager     gui_;
};

} // namespace sd
