#pragma once
#include "action/behaviors/behavior.h"

namespace sd {

class AimAssist : public Behavior {
public:
    void update() override;
};

} // namespace sd
