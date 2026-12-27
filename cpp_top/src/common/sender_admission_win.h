// sender_admission_win.h -- the Windows half of the admission of a sender (core/sender_admission.h):
// it joins the name record of this process (sender_names.h), the segment and the sender directory
// (sender_directory_win.h).

#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>

#include "../core/sender_admission.h"
#include "sender_directory_win.h"
#include "sender_names.h"

namespace cudalink::common {

static_assert(core::kAccessDeniedError == ERROR_ACCESS_DENIED);

inline core::SegmentAnswer look_at_segment(const std::string& name) {
    const SegmentView segment(name);
    if (!segment.view && segment.error != ERROR_FILE_NOT_FOUND) {
        return {0, segment.error};
    }
    return {segment.sender_pid(), std::nullopt};
}

// The answers and the claims of one sender. The claims live as long as the returned functions, and
// their destructors give the name back.
inline core::AdmissionOs admission_os(std::function<int64_t()> now_ms) {
    struct Claims {
        DirectoryClaim listed;
        SenderNameClaim here;
    };
    const auto claims = std::make_shared<Claims>();
    return {
        .own_pid = GetCurrentProcessId(),
        .now_ms = std::move(now_ms),
        .is_running = process_is_running,
        .held_here = SenderNameClaim::is_held,
        .segment = look_at_segment,
        .listed_holder = directory_name_holder,
        .claim = [claims](const std::string& name) { return claims->listed.take(name); },
        .hold_here = [claims](const std::string& name) { return claims->here.take(name); },
        .release =
            [claims] {
                claims->here.release();
                claims->listed.release();
            },
    };
}

} // namespace cudalink::common
