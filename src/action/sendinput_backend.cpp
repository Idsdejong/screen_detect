#include "action/sendinput_backend.h"

namespace sd {

// TODO: Phase 4 — Windows SendInput implementation

void SendInputBackend::moveMouseRelative(int /*dx*/, int /*dy*/) {}
void SendInputBackend::moveMouseAbsolute(int /*x*/, int /*y*/) {}
void SendInputBackend::mouseDown(MouseButton /*button*/) {}
void SendInputBackend::mouseUp(MouseButton /*button*/) {}
void SendInputBackend::keyDown(uint16_t /*vkCode*/) {}
void SendInputBackend::keyUp(uint16_t /*vkCode*/) {}

} // namespace sd
