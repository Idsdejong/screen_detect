#pragma once
#include "action/behaviors/behavior.h"

namespace sd {

class TriggerBot : public Behavior {
public:
    void update() override;
};

} // namespace sd
