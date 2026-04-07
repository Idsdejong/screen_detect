#pragma once

#include <atomic>
#include <array>
#include <cstdint>

namespace sd {

// Lock-free triple buffer for single-producer, single-consumer communication.
// See architecture.md section 6.
template<typename T>
class TripleBuffer {
public:
    TripleBuffer() : state_(0x012) {} // write=0, latest=1, read=2

    // Producer writes into the write slot, then calls publish().
    T& writeBuffer() { return buffers_[writeIdx()]; }

    void publish() {
        // Atomically swap write and latest indices.
        uint64_t old_state = state_.load(std::memory_order_relaxed);
        uint64_t new_state;
        do {
            new_state = swapWriteLatest(old_state);
        } while (!state_.compare_exchange_weak(old_state, new_state,
                    std::memory_order_release, std::memory_order_relaxed));
    }

    // Consumer calls consume() to swap latest and read, then reads readBuffer().
    bool consume() {
        uint64_t old_state = state_.load(std::memory_order_relaxed);
        uint64_t new_state;
        do {
            if (latestIdx(old_state) == readIdx(old_state))
                return false; // nothing new
            new_state = swapLatestRead(old_state);
        } while (!state_.compare_exchange_weak(old_state, new_state,
                    std::memory_order_acquire, std::memory_order_relaxed));
        return true;
    }

    const T& readBuffer() const { return buffers_[readIdx(state_.load(std::memory_order_relaxed))]; }

    // Expose slot indices so external parallel arrays (e.g. GPU textures)
    // can be indexed in lockstep with the triple buffer.
    int writeIndex() const { return static_cast<int>(writeIdx()); }
    int readIndex() const { return static_cast<int>(readIdx(state_.load(std::memory_order_relaxed))); }

private:
    std::array<T, 3> buffers_{};
    std::atomic<uint64_t> state_;

    // State packing: bits [3:0]=write, [7:4]=latest, [11:8]=read
    static uint8_t writeIdx(uint64_t s) { return s & 0xF; }
    static uint8_t latestIdx(uint64_t s) { return (s >> 4) & 0xF; }
    static uint8_t readIdx(uint64_t s) { return (s >> 8) & 0xF; }
    uint8_t writeIdx() const { return writeIdx(state_.load(std::memory_order_relaxed)); }

    static uint64_t swapWriteLatest(uint64_t s) {
        uint8_t w = writeIdx(s), l = latestIdx(s), r = readIdx(s);
        return (static_cast<uint64_t>(r) << 8) | (static_cast<uint64_t>(w) << 4) | l;
    }
    static uint64_t swapLatestRead(uint64_t s) {
        uint8_t w = writeIdx(s), l = latestIdx(s), r = readIdx(s);
        return (static_cast<uint64_t>(l) << 8) | (static_cast<uint64_t>(r) << 4) | w;
    }
};

} // namespace sd
