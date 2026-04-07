#pragma once
#include "action/input_backend.h"

namespace sd {

class SendInputBackend : public InputBackend {
public:
    void moveMouseRelative(int dx, int dy) override;
    void moveMouseAbsolute(int x, int y) override;
    void mouseDown(MouseButton button) override;
    void mouseUp(MouseButton button) override;
    void keyDown(uint16_t vkCode) override;
    void keyUp(uint16_t vkCode) override;
};

} // namespace sd
