#include "application.h"

#include <memory>

int main() {
    auto app = std::make_unique<sd::Application>();
    return app->run();
}
