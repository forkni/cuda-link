// retire_queue.h -- when a sender may free a ring that a receiver can still have open.
// Pure (no OS, no TD, no CUDA), so topcore_tests covers it on every platform.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace cudalink::core {

// How long a ring stays allocated after its sender stopped using it. A receiver closes its
// imported IPC handles when it sees the shutdown flag or the new version, at its next poll
// (~16 ms at 60 FPS). A use of a handle after the exporter freed the memory or destroyed the
// event is undefined behavior (CUDA IPC docs). exporter.py has the same margin
// (_IPC_CLOSE_GRACE_S); tests/core/test_exporter_retired_ring.py compares the values.
constexpr int64_t kIpcCloseGracePeriodMs = 100;

// Rings that wait for the end of their grace period, so that the caller does not have to.
// 'now_ms' is any monotonic clock. The caller frees what take_due() returns: a ring that is
// still in the queue when the queue is destroyed is leaked.
template <typename Ring> class RetireQueue {
public:
    void add(Ring ring, int64_t now_ms) {
        rings_.push_back(Entry{std::move(ring), now_ms + kIpcCloseGracePeriodMs});
    }

    // Removes and returns the rings whose grace period is over, oldest first.
    [[nodiscard]] std::vector<Ring> take_due(int64_t now_ms) {
        std::vector<Ring> due;
        size_t count = 0;
        while (count < rings_.size() && rings_[count].free_at_ms <= now_ms) {
            due.push_back(std::move(rings_[count].ring));
            ++count;
        }
        rings_.erase(rings_.begin(), rings_.begin() + static_cast<std::ptrdiff_t>(count));
        return due;
    }

    // The time until every ring in the queue is due; 0 when none has to wait.
    [[nodiscard]] int64_t wait_ms(int64_t now_ms) const noexcept {
        return rings_.empty() ? 0 : std::max<int64_t>(rings_.back().free_at_ms - now_ms, 0);
    }

    [[nodiscard]] bool empty() const noexcept { return rings_.empty(); }

private:
    struct Entry {
        Ring ring;
        int64_t free_at_ms;
    };
    std::vector<Entry> rings_; // in the order of add(), so also in the order of free_at_ms
};

} // namespace cudalink::core
