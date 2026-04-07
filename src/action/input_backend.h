#pragma once
#include <cstdint>

namespace sd {

enum class MouseButton { LEFT, RIGHT, MIDDLE };

class InputBackend {
public:
    virtual ~InputBackend() = default;
    virtual void moveMouseRelative(int dx, int dy) = 0;
    virtual void moveMouseAbsolute(int x, int y) = 0;
    virtual void mouseDown(MouseButton button) = 0;
    virtual void mouseUp(MouseButton button) = 0;
    virtual void keyDown(uint16_t vkCode) = 0;
    virtual void keyUp(uint16_t vkCode) = 0;
};

} // namespace sd
