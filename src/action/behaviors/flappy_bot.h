#pragma once
#include "action/behaviors/behavior.h"

namespace sd {

class FlappyBot : public Behavior {
public:
    ActionIntent update(const WorldSnapshot& snapshot) override;
};

} // namespace sd
