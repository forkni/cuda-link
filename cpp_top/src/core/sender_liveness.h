// sender_liveness.h -- who holds a segment name, and when a refused sender may take it.
// Pure (no OS, no TD, no CUDA), so topcore_tests covers it on every platform. The Windows
// half (does that process still run, which names this process holds) is common/sender_names.h.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "shm_layout.h"

namespace cudalink::core {

// Process id of the sender that the segment says is publishing now; 0 when it names none.
// Mirrors shm_protocol.py::running_sender_pid: 0 for a segment of another protocol, one with
// an invalid slot count, one too short to hold its shutdown flag, one whose sender set that
// flag when it closed, and one with no sender pid. The pid is what the sender wrote: it does
// not prove that the process still runs. 'mapped_size' is the accessible size of the view
// (VirtualQuery): any process can write the segment, so num_slots is untrusted.
inline uint32_t running_sender_pid(const uint8_t* buf, size_t mapped_size) noexcept {
    if (buf == nullptr || mapped_size < SHM_HEADER_SIZE || read_magic(buf) != PROTOCOL_MAGIC) {
        return 0;
    }
    const uint32_t num_slots = read_num_slots(buf);
    if (num_slots == 0 || num_slots > MAX_SLOTS) {
        return 0;
    }
    const uint32_t shutdown_offset = SHMLayout(num_slots).shutdown_offset();
    if (shutdown_offset >= mapped_size || buf[shutdown_offset] != 0) {
        return 0;
    }
    return read_sender_pid(buf);
}

// How long a name must stay free before a refused sender takes it. A sender that closes and
// opens again (a size change, an Active toggle) leaves its name free for up to about 100 ms;
// this keeps the name for it. The .tox Sender has the same rule (sender_directory.py,
// REFUSED_NAME_FREE_MS); tests/core/test_refused_name.py compares the values.
constexpr int64_t kRefusedNameFreeMs = 1000;

// The most that one check adds to the free time. The name is only seen at each cook: after a
// stall of the cooks, a holder that changes its size again and again can be in the next gap.
constexpr int64_t kRefusedNameMaxStepMs = 250;

// A sender that found its name held by a live sender (a "refused sender", CONTEXT.md).
// Call may_take() once per cook while the sender has no segment.
class RefusedName {
public:
    // True when the sender may take the name now. 'held': a live sender has it now.
    // 'now_ms': any monotonic clock. A sender that was never refused has no delay.
    bool may_take(bool held, int64_t now_ms) noexcept {
        if (held) {
            refused_ = true;
            free_seen_ = false;
            return false;
        }
        if (!refused_) {
            return true;
        }
        if (!free_seen_) {
            free_seen_ = true;
            free_ms_ = 0;
            last_check_ms_ = now_ms;
            return false;
        }
        free_ms_ += std::min(now_ms - last_check_ms_, kRefusedNameMaxStepMs);
        last_check_ms_ = now_ms;
        if (free_ms_ < kRefusedNameFreeMs) {
            return false;
        }
        reset();
        return true;
    }

    // The user changed the name or toggled Active: start over with no delay.
    void reset() noexcept {
        refused_ = false;
        free_seen_ = false;
    }

    [[nodiscard]] bool refused() const noexcept { return refused_; }

private:
    bool refused_ = false;
    bool free_seen_ = false;
    int64_t free_ms_ = 0;
    int64_t last_check_ms_ = 0;
};

} // namespace cudalink::core
