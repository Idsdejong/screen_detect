#pragma once

#include <string>

namespace sd {

struct AppConfig {
    std::string profile_path;
};

bool loadConfig(const std::string& path, AppConfig& out);

} // namespace sd
