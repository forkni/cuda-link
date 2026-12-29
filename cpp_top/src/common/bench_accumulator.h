// BenchAccumulator -- shared periodic bench-log accumulator for both TOPs' execute() tails.
//
// Both TOPs report the same four per-cook timings (cook/copy/begin/end microseconds) averaged
// over a rolling window of 97 frames (matching the Python exporter's reporting cadence) when
// Debug is on. This holds the four running sums + sample counter so neither TOP has to carry
// its own copy of the accumulate-and-flush logic.

#pragma once

#include <cstdint>
#include <string>

#include "debug_log.h"

namespace cudalink::common {

class BenchAccumulator {
public:
    // Adds the times of one cook. After kWindowSize cooks it writes one "bench: avg_..." line and
    // starts again. The two extras are the GPU times of the TOP, in the line as "avg_<label>=...".
    // Call it only while Debug is on.
    void record(float cookUs, float copyUs, float beginUs, float endUs, float extra1, const char* extra1Label,
                float extra2, const char* extra2Label, uint64_t frameCount, DebugLogger& logger) {
        mySumCookUs += cookUs;
        mySumCopyUs += copyUs;
        mySumBeginUs += beginUs;
        mySumEndUs += endUs;
        mySumExtra1 += extra1;
        mySumExtra2 += extra2;
        if (++mySamples >= kWindowSize) {
            logger.log("bench: avg_cook_us=" + std::to_string(mySumCookUs / mySamples) +
                           " avg_copy_us=" + std::to_string(mySumCopyUs / mySamples) +
                           " avg_begin_us=" + std::to_string(mySumBeginUs / mySamples) +
                           " avg_end_us=" + std::to_string(mySumEndUs / mySamples) + " avg_" + extra1Label +
                           "=" + std::to_string(mySumExtra1 / mySamples) + " avg_" + extra2Label + "=" +
                           std::to_string(mySumExtra2 / mySamples) + " samples=" + std::to_string(mySamples) +
                           " frames=" + std::to_string(frameCount),
                       frameCount);
            mySumCookUs = 0.0f;
            mySumCopyUs = 0.0f;
            mySumBeginUs = 0.0f;
            mySumEndUs = 0.0f;
            mySumExtra1 = 0.0f;
            mySumExtra2 = 0.0f;
            mySamples = 0;
        }
    }

private:
    static constexpr uint32_t kWindowSize = 97;
    float mySumCookUs = 0.0f;
    float mySumCopyUs = 0.0f;
    float mySumBeginUs = 0.0f;
    float mySumEndUs = 0.0f;
    float mySumExtra1 = 0.0f;
    float mySumExtra2 = 0.0f;
    uint32_t mySamples = 0;
};

} // namespace cudalink::common
