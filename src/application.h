#pragma once

#include "core/config.h"
#include "core/graphics_device.h"
#include "pipeline.h"

namespace sd {

class Application {
public:
    int run();

private:
    AppConfig      config_;
    GraphicsDevice device_;
    Pipeline       pipeline_;
};

} // namespace sd
