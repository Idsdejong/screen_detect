#include "tracker/object_tracker.h"
#include "core/timing.h"

#include <algorithm>
#include <cstdio>
#include <cmath>

namespace sd {

void ObjectTracker::init(const Config& config) {
    config_ = config;
    next_id_ = 1;
    tracks_.clear();
}

float ObjectTracker::computeIoU(const Detection& a, const Detection& b) {
    float ix1 = std::max(a.x1, b.x1);
    float iy1 = std::max(a.y1, b.y1);
    float ix2 = std::min(a.x2, b.x2);
    float iy2 = std::min(a.y2, b.y2);
    float inter = std::max(0.0f, ix2 - ix1) * std::max(0.0f, iy2 - iy1);
    float area_a = (a.x2 - a.x1) * (a.y2 - a.y1);
    float area_b = (b.x2 - b.x1) * (b.y2 - b.y1);
    return inter / (area_a + area_b - inter + 1e-6f);
}

void ObjectTracker::update(const Detection* detections, int count, int64_t frame_qpc,
                           float ego_dx, float ego_dy, ActionState action_state) {
    // Mark all tracks as unmatched
    for (auto& t : tracks_)
        t.matched_this_frame = false;

    // Build predicted bboxes for each track (shift by velocity since last observation)
    // We predict where the track would be at this frame's timestamp
    struct PredDet {
        Detection det;
        int track_idx;
    };
    std::vector<PredDet> pred_dets;
    pred_dets.reserve(tracks_.size());

    for (int ti = 0; ti < static_cast<int>(tracks_.size()); ++ti) {
        auto& track = tracks_[ti];
        float vx, vy;
        track.predictor.velocity(vx, vy);

        // Shift bbox by velocity (small lookahead for matching this frame)
        Detection pred = track.last_det;
        // Use a small dt estimate based on typical inference interval
        // For matching purposes, just use the last known position (velocity=0 lookahead)
        // The IoU matching works well with current position since frames are close in time
        pred_dets.push_back({pred, ti});
    }

    // Build IoU pairs: (iou, det_idx, track_idx)
    struct IoUPair {
        float iou;
        int det_idx;
        int track_idx;
    };
    std::vector<IoUPair> pairs;
    pairs.reserve(count * static_cast<int>(tracks_.size()));

    for (int di = 0; di < count; ++di) {
        for (int ti = 0; ti < static_cast<int>(pred_dets.size()); ++ti) {
            float iou = computeIoU(detections[di], pred_dets[ti].det);
            if (iou >= config_.iou_threshold)
                pairs.push_back({iou, di, pred_dets[ti].track_idx});
        }
    }

    // Sort descending by IoU
    std::sort(pairs.begin(), pairs.end(),
              [](const IoUPair& a, const IoUPair& b) { return a.iou > b.iou; });

    // Greedy assignment
    std::vector<bool> det_assigned(count, false);

    for (const auto& p : pairs) {
        if (det_assigned[p.det_idx]) continue;
        auto& track = tracks_[p.track_idx];
        if (track.matched_this_frame) continue;

        // Match!
        const auto& det = detections[p.det_idx];
        float cx = (det.x1 + det.x2) * 0.5f;
        float cy = (det.y1 + det.y2) * 0.5f;

        // In SETTLING state, reset velocity (viewpoint changed)
        if (action_state == ActionState::SETTLING)
            track.predictor.resetVelocity();

        track.predictor.addObservation(cx, cy, frame_qpc, ego_dx, ego_dy);
        track.last_det = det;
        track.lost_count = 0;
        track.matched_this_frame = true;
        det_assigned[p.det_idx] = true;
    }

    // Handle unmatched tracks
    for (int ti = static_cast<int>(tracks_.size()) - 1; ti >= 0; --ti) {
        auto& track = tracks_[ti];
        if (track.matched_this_frame) continue;

        // In SETTLING, drop unmatched immediately (may have moved out of view)
        if (action_state == ActionState::SETTLING) {
            tracks_.erase(tracks_.begin() + ti);
            continue;
        }

        track.lost_count++;
        track.predictor.coast();

        if (track.lost_count > config_.max_lost_frames) {
            tracks_.erase(tracks_.begin() + ti);
        }
    }

    // Create new tracks for unmatched detections
    for (int di = 0; di < count; ++di) {
        if (det_assigned[di]) continue;

        Track new_track;
        new_track.id       = next_id_++;
        new_track.last_det = detections[di];
        new_track.lost_count = 0;
        new_track.matched_this_frame = true;

        Predictor::Config pc;
        pc.history_length    = config_.history_length;
        pc.ema_alpha         = config_.velocity_ema_alpha;
        pc.mouse_sensitivity = config_.mouse_sensitivity;
        new_track.predictor.init(pc);

        float cx = (detections[di].x1 + detections[di].x2) * 0.5f;
        float cy = (detections[di].y1 + detections[di].y2) * 0.5f;
        new_track.predictor.addObservation(cx, cy, frame_qpc, 0, 0);

        tracks_.push_back(std::move(new_track));
    }
}

void ObjectTracker::fillResult(TrackerResult& result, double inference_ms,
                                double action_latency_ms) const {
    float lookahead = static_cast<float>(inference_ms + action_latency_ms);
    int count = std::min(static_cast<int>(tracks_.size()), TrackerResult::MAX_TRACKS);
    result.count = count;

    for (int i = 0; i < count; ++i) {
        const auto& track = tracks_[i];
        auto& obj = result.tracks[i];

        obj.track_id = track.id;

        float cx, cy;
        track.predictor.lastPosition(cx, cy);
        obj.cx = cx;
        obj.cy = cy;

        track.predictor.velocity(obj.vx, obj.vy);
        track.predictor.predict(lookahead, obj.pred_cx, obj.pred_cy);

        obj.x1 = track.last_det.x1;
        obj.y1 = track.last_det.y1;
        obj.x2 = track.last_det.x2;
        obj.y2 = track.last_det.y2;
        obj.confidence = track.last_det.confidence;
        obj.class_id   = track.last_det.class_id;
        obj.lost_count = track.lost_count;
    }
}

} // namespace sd
