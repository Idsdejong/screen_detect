#pragma once

#include "core/detection.h"
#include "core/shared_state.h"
#include "tracker/predictor.h"

#include <vector>
#include <cstdint>

namespace sd {

class ObjectTracker {
public:
    struct Config {
        int   max_lost_frames    = 5;
        int   history_length     = 10;
        float iou_threshold      = 0.3f;
        float mouse_sensitivity  = 0.0f;
        float velocity_ema_alpha = 0.3f;
    };

    struct Track {
        uint32_t  id;
        Detection last_det;
        Predictor predictor;
        int       lost_count         = 0;
        bool      matched_this_frame = false;
    };

    void init(const Config& config);

    // Match new detections to existing tracks, create/drop tracks.
    void update(const Detection* detections, int count, int64_t frame_qpc,
                float ego_dx, float ego_dy, ActionState action_state);

    // Fill TrackerResult for publishing to SharedState.
    void fillResult(TrackerResult& result, double inference_ms, double action_latency_ms) const;

    int trackCount() const { return static_cast<int>(tracks_.size()); }

private:
    static float computeIoU(const Detection& a, const Detection& b);

    Config   config_;
    uint32_t next_id_ = 1;
    std::vector<Track> tracks_;
};

} // namespace sd
