#include "action/sendinput_backend.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

namespace sd {

void SendInputBackend::moveMouseRelative(int dx, int dy) {
    INPUT inp{};
    inp.type       = INPUT_MOUSE;
    inp.mi.dx      = dx;
    inp.mi.dy      = dy;
    inp.mi.dwFlags = MOUSEEVENTF_MOVE;
    ::SendInput(1, &inp, sizeof(INPUT));
}

void SendInputBackend::moveMouseAbsolute(int x, int y) {
    // Map screen coords to normalised 0–65535 range
    int sx = GetSystemMetrics(SM_CXSCREEN);
    int sy = GetSystemMetrics(SM_CYSCREEN);
    INPUT inp{};
    inp.type       = INPUT_MOUSE;
    inp.mi.dx      = static_cast<LONG>(x * 65535 / sx);
    inp.mi.dy      = static_cast<LONG>(y * 65535 / sy);
    inp.mi.dwFlags = MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE;
    ::SendInput(1, &inp, sizeof(INPUT));
}

void SendInputBackend::mouseDown(MouseButton button) {
    INPUT inp{};
    inp.type = INPUT_MOUSE;
    switch (button) {
        case MouseButton::LEFT:   inp.mi.dwFlags = MOUSEEVENTF_LEFTDOWN;   break;
        case MouseButton::RIGHT:  inp.mi.dwFlags = MOUSEEVENTF_RIGHTDOWN;  break;
        case MouseButton::MIDDLE: inp.mi.dwFlags = MOUSEEVENTF_MIDDLEDOWN; break;
    }
    ::SendInput(1, &inp, sizeof(INPUT));
}

void SendInputBackend::mouseUp(MouseButton button) {
    INPUT inp{};
    inp.type = INPUT_MOUSE;
    switch (button) {
        case MouseButton::LEFT:   inp.mi.dwFlags = MOUSEEVENTF_LEFTUP;   break;
        case MouseButton::RIGHT:  inp.mi.dwFlags = MOUSEEVENTF_RIGHTUP;  break;
        case MouseButton::MIDDLE: inp.mi.dwFlags = MOUSEEVENTF_MIDDLEUP; break;
    }
    ::SendInput(1, &inp, sizeof(INPUT));
}

void SendInputBackend::keyDown(uint16_t vkCode) {
    INPUT inp{};
    inp.type       = INPUT_KEYBOARD;
    inp.ki.wVk     = vkCode;
    inp.ki.dwFlags = 0;
    ::SendInput(1, &inp, sizeof(INPUT));
}

void SendInputBackend::keyUp(uint16_t vkCode) {
    INPUT inp{};
    inp.type       = INPUT_KEYBOARD;
    inp.ki.wVk     = vkCode;
    inp.ki.dwFlags = KEYEVENTF_KEYUP;
    ::SendInput(1, &inp, sizeof(INPUT));
}

} // namespace sd
