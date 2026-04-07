#pragma once

namespace sd {

class Behavior {
public:
    virtual ~Behavior() = default;
    virtual void update() = 0;
};

} // namespace sd
