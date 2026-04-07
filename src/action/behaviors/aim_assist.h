#pragma once
#include "action/behaviors/behavior.h"

namespace sd {

class AimAssist : public Behavior {
public:
    ActionIntent update(const WorldSnapshot& snapshot) override;
};

} // namespace sd
