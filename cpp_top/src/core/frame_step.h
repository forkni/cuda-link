// frame_step.h -- classifies the step between two frames a receiver showed, from their
// write_idx and slot meta producer_frame. Pure, so topcore_tests covers it; the In TOP's
// frame_gap_count / producer_skip_count Info channels count its results.

#pragma once

#include <cstdint>

namespace cudalink::core {

// Info CHOP values are float32, exact for integers only below 2^24. Both TOPs show the frame
// counters frames, write_idx and producer_frame mod 2^24 (info_chop_counter() below), so they
// stay exact; compare two values with (a - b) mod 2^24. Only producer_frame has an Info DAT
// row with the full 64-bit value. Python twin: shm_protocol.INFO_CHOP_FRAME_MOD.
constexpr uint64_t kInfoChopFrameMod = uint64_t{1} << 24;

// The Info CHOP value of a counter that grows by 1 at each frame (frames, write_idx,
// producer_frame): the counter mod 2^24, exact in float32. A plain cast stops at each step
// above 2^24: the value then changes only at each 2nd, 4th, 8th... frame, and a receiver that
// looks for a change of the value sees a stopped stream. At 60 FPS that is after 78 hours,
// and a rule with a limit of 0.2 s fails after about 26 days.
constexpr float info_chop_counter(uint64_t count) noexcept {
    return static_cast<float>(count % kInfoChopFrameMod);
}

enum class FrameStep : uint8_t {
    First,        // no previous frame on this connection (prev_write_idx == 0)
    Next,         // write_idx step 1 and producer_frame step <= 1 (or not set)
    FrameGap,     // write_idx step > 1: the ring overwrote frames before this receiver read them
    ProducerSkip, // write_idx step 1, producer_frame step > 1: the sender skipped TD frames
};

// producer_frame 0 means "not set" (a sender that writes no frame number): it never counts as a
// skip. write_idx wraps at 2^32 like the counter itself.
constexpr FrameStep classify_frame_step(uint32_t prev_write_idx, uint64_t prev_producer_frame,
                                        uint32_t write_idx, uint64_t producer_frame) noexcept {
    if (prev_write_idx == 0) {
        return FrameStep::First;
    }
    const uint32_t write_step = write_idx - prev_write_idx;
    if (write_step > 1) {
        return FrameStep::FrameGap;
    }
    if (write_step == 1 && prev_producer_frame != 0 && producer_frame > prev_producer_frame + 1) {
        return FrameStep::ProducerSkip;
    }
    return FrameStep::Next;
}

} // namespace cudalink::core
