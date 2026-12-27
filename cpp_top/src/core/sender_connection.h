// sender_connection.h -- what a receiver knows of the one sender that it reads: the segment, its
// layout, the version, the frame shown last, and whether the sender's process still runs. The
// order of the reads is in here, so that a caller cannot get it wrong. Pure (no OS, no TD, no
// CUDA), so topcore_tests covers it on every platform. The In TOP is the caller: it maps the
// segment, opens the CUDA handles and copies the frame.
//
// One cook:
//
//     if (!connection.attached())  map the segment, attach(); stop when not Connected
//     look = connection.look(wait_ms)
//     look.seen == VersionChanged  close the CUDA handles: they are of the sender's last start
//     look.open_handles            open the new ones, then handles_opened(look)
//     look.state == Frame          copy look.slot, then shown(look)
//     Closed or Crashed            close the handles, detach(), unmap

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

#include "frame_step.h"
#include "frame_wait.h"
#include "ring_reader.h"
#include "shm_layout.h"

namespace cudalink::core {

// The In TOP also gives this text for a CUDA error that means the same.
constexpr const char* kSameProcessMessage =
    "sender and receiver appear to be in the same process -- CUDA IPC cannot loop back within one "
    "process; run the sender in a separate TD instance or use the Python peer";

// What the connection asks the OS, as functions, so that the connection itself is pure.
struct SenderOs {
    uint32_t own_pid = 0;
    // Watches this process from now on, in place of the one before; 0: watches none.
    std::function<void(uint32_t pid)> watch;
    // True from the moment when the watched process ended; false when none is watched.
    std::function<bool()> exited;
    // Blocks until the sender signals a frame, at most 'ms'. The signal can be an old one. False
    // when it cannot wait, for example because the sender has no doorbell.
    std::function<bool(uint32_t ms)> wait_publish;
    // Seconds, on the clock of SlotMeta::host_timestamp.
    std::function<double()> now_s;
};

struct Attached {
    enum class State : uint8_t {
        Connected,
        Waiting, // no sender to read here now: try again at the next cook
        Foreign, // not a segment of this protocol
    };
    State state = State::Waiting;
    std::string error; // for the user; empty when there is only nothing to read yet
};

// The answer of one cook: is there a slot to show, and which one.
struct Look {
    enum class State : uint8_t {
        Nothing, // no new frame: the output stays as it is
        Frame,   // show 'slot'
        Closed,  // the sender closed
        Crashed, // the sender's process ended without a shutdown flag
        Refused, // the segment cannot be used: 'error' says why
    };
    State state = State::Nothing;
    // What the segment said. VersionChanged: the sender started again on this segment.
    SlotState seen = SlotState::NoFrame;
    // The CUDA handles of layout() must be opened now, also when there is no frame yet.
    bool open_handles = false;
    bool rescued = false;      // the frame came during the wait
    bool wait_skipped = false; // no wait, because no frame was expected in that time
    uint32_t slot = 0;
    uint32_t write_idx = 0;
    SlotMeta meta;
    std::string error;
};

class SenderConnection {
public:
    explicit SenderConnection(SenderOs os);

    // 'view' points at a mapped segment of 'mapped_size' accessible bytes (VirtualQuery). It must
    // stay mapped until detach(). Any process can write the segment, so each field is checked.
    // The connection keeps 'view' only when the state is Connected.
    [[nodiscard]] Attached attach(const uint8_t* view, size_t mapped_size);
    void detach();
    [[nodiscard]] bool attached() const noexcept { return view_ != nullptr; }

    // Call once per cook while attached. With no new frame it waits up to 'wait_ms' for one, when
    // the pace of the sender says that this can help. A frame that was not shown() comes again.
    [[nodiscard]] Look look(int wait_ms);

    // The caller has opened the handles that 'look' asked for. Without this call the next frame
    // asks again.
    void handles_opened(const Look& look) noexcept;

    // The caller has shown the frame of 'look'. Returns its step from the frame shown before.
    FrameStep shown(const Look& look) noexcept;

    // Of the attached segment; 0 when not attached.
    [[nodiscard]] uint64_t version() const noexcept { return version_; }
    [[nodiscard]] uint32_t write_idx() const noexcept { return shown_idx_; } // of the last frame shown
    [[nodiscard]] const SHMLayout& layout() const noexcept { return layout_; }
    // Of the sender whose handles 'look' asked to open.
    [[nodiscard]] const Metadata& metadata() const noexcept { return metadata_; }
    [[nodiscard]] uint32_t sender_pid() const noexcept { return sender_pid_; } // 0: unknown

private:
    [[nodiscard]] AcquireResult read() const noexcept;
    [[nodiscard]] bool nothing_new(const AcquireResult& result) const noexcept;
    AcquireResult wait_for_fresh_frame(int wait_ms);
    void restart(uint64_t version) noexcept;
    void check_header(Look& look);

    SenderOs os_;
    const uint8_t* view_ = nullptr;
    size_t mapped_size_ = 0;
    SHMLayout layout_{0};
    Metadata metadata_;
    uint32_t sender_pid_ = 0;
    uint64_t version_ = 0;
    uint32_t shown_idx_ = 0; // write_idx of the last frame shown; 0: none since the sender's start
    // The frame that a cook tried last. While it is newer than shown_idx_, that cook could not
    // show it, and each cook tries it again.
    uint32_t tried_idx_ = 0;
    bool handles_open_ = false;
    uint64_t producer_frame_ = 0; // of the last frame shown
    PublishCadence cadence_;
};

} // namespace cudalink::core
