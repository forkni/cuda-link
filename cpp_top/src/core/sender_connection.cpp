#include "sender_connection.h"

#include <utility>

namespace cudalink::core {

namespace {

// The offsets of SHMLayout are uint32_t: a large slot count would wrap them, and a check of
// total_size() after that proves nothing. Real senders use 2 to 4 slots.
constexpr uint32_t kMaxReasonableSlots = 64;

// Empty when a segment of 'mapped_size' bytes can have this many slots, else the reason.
std::string slot_count_error(uint32_t num_slots, size_t mapped_size) {
    if (num_slots == 0 || num_slots > kMaxReasonableSlots) {
        return "invalid num_slots on wire (" + std::to_string(num_slots) + ")";
    }
    if (SHMLayout(num_slots).total_size() > mapped_size) {
        return "num_slots (" + std::to_string(num_slots) +
               ") implies a layout larger than the mapped SHM region";
    }
    return {};
}

// Empty when the size of a copy can come from 'metadata', else the reason. A sender of cuda-link
// always writes values that agree.
std::string metadata_error(const Metadata& metadata) {
    if (metadata.width == 0 || metadata.height == 0 || metadata.num_comps == 0 ||
        metadata.bits_per_comp == 0) {
        return "invalid metadata on wire (width=" + std::to_string(metadata.width) +
               " height=" + std::to_string(metadata.height) +
               " num_comps=" + std::to_string(metadata.num_comps) +
               " bits=" + std::to_string(metadata.bits_per_comp) + ")";
    }
    const uint64_t expected = metadata.expected_size();
    if (expected == 0 || expected != metadata.data_size) {
        return "metadata data_size mismatch on wire (data_size=" + std::to_string(metadata.data_size) +
               " expected=" + std::to_string(expected) + ")";
    }
    return {};
}

} // namespace

SenderConnection::SenderConnection(SenderOs os) : os_(std::move(os)) {
}

Attached SenderConnection::attach(const uint8_t* view, size_t mapped_size) {
    const uint32_t magic = read_magic(view);
    if (magic == PROTOCOL_MAGIC_V05) {
        return {Attached::State::Foreign,
                "sender uses protocol v0.5 (cuda-link 1.x); this receiver needs v0.6"};
    }
    if (magic != PROTOCOL_MAGIC) {
        return {Attached::State::Foreign,
                "Protocol magic mismatch -- Ipcmemname is in use by an unrelated process"};
    }

    // Version 0: the first sender still writes its header. The version is adopted here, not at
    // the first frame, so a sender that starts again before that frame shows as VersionChanged.
    // It is read before the process id: a restart between the two reads then shows too.
    const uint64_t version = read_version(view);
    if (version == 0) {
        return {};
    }

    // A crash leaves the segment without a shutdown flag while another process holds it, and
    // its IPC handles lead nowhere. Same state as no segment.
    os_.watch(read_sender_pid(view));
    if (os_.exited()) {
        os_.watch(0);
        return {};
    }

    // The layout must be right before the first read(): the place of the shutdown flag depends
    // on the slot count. With SHMLayout(0) it is a byte of a CUDA handle, and the receiver once
    // closed and opened the segment on each cook.
    const uint32_t num_slots = read_num_slots(view);
    std::string error = slot_count_error(num_slots, mapped_size);
    if (!error.empty()) {
        os_.watch(0);
        return {Attached::State::Waiting, std::move(error)};
    }

    view_ = view;
    mapped_size_ = mapped_size;
    layout_ = SHMLayout(num_slots);
    restart(version);
    return {Attached::State::Connected, {}};
}

void SenderConnection::detach() {
    view_ = nullptr;
    mapped_size_ = 0;
    layout_ = SHMLayout(0);
    sender_pid_ = 0;
    restart(0);
    cadence_ = {};
    os_.watch(0);
}

// The sender started: it counts its frames from 0 again. With the old shown_idx_, a new frame of
// the same number would count as one that was shown.
void SenderConnection::restart(uint64_t version) noexcept {
    version_ = version;
    shown_idx_ = 0;
    tried_idx_ = 0;
    handles_open_ = false;
}

// acquire_slot() reads the shutdown flag before the version, as Python does. A sender that closed
// and started again with another slot count since the last cook therefore reads as Shutdown: the
// flag has another place now. The caller then connects again at the next cook and loses no frame.
AcquireResult SenderConnection::read() const noexcept {
    return acquire_slot(view_, layout_, shown_idx_, version_);
}

// No frame, or the one that an earlier cook could not show.
bool SenderConnection::nothing_new(const AcquireResult& result) const noexcept {
    return result.state == SlotState::NoFrame ||
           (result.state == SlotState::NewFrame && result.write_idx == tried_idx_);
}

// The wait runs in slices, and reads the segment after each: the signal can be an old one, and
// another receiver of this sender can take the one that this receiver waits for (frame_wait.h).
AcquireResult SenderConnection::wait_for_fresh_frame(int wait_ms) {
    const double deadline = os_.now_s() + static_cast<double>(wait_ms) / 1000.0;
    AcquireResult result;
    while (result.state == SlotState::NoFrame) {
        const auto remaining_us = static_cast<int64_t>((deadline - os_.now_s()) * 1e6);
        const uint32_t slice_ms = next_wait_slice_ms(remaining_us);
        if (slice_ms == 0 || !os_.wait_publish(slice_ms)) {
            break;
        }
        result = read();
    }
    return result;
}

Look SenderConnection::look(int wait_ms) {
    Look look;
    AcquireResult result = read();
    if (result.state == SlotState::NoFrame && wait_ms > 0) {
        if (cadence_wait_useful(cadence_, os_.now_s(), wait_ms)) {
            result = wait_for_fresh_frame(wait_ms);
            look.rescued = result.state == SlotState::NewFrame;
        } else {
            look.wait_skipped = true;
        }
    }

    if (nothing_new(result) && os_.exited()) {
        // The sender may have written between the read above and its exit (a frame, the shutdown
        // flag), or a new sender may have started. Read once more.
        result = read();
        if (nothing_new(result)) {
            look.state = Look::State::Crashed;
            return look;
        }
    }

    look.seen = result.state;
    switch (result.state) {
        case SlotState::NoFrame:
            return look;
        case SlotState::Shutdown:
            look.state = Look::State::Closed;
            return look;
        case SlotState::VersionChanged:
            restart(result.new_version); // the first frame comes at a later cook
            break;
        case SlotState::NewFrame:
            look.state = Look::State::Frame;
            look.slot = result.slot;
            look.write_idx = result.write_idx;
            look.meta = result.slot_meta;
            break;
    }

    if (handles_open_) {
        tried_idx_ = look.write_idx;
    } else {
        check_header(look);
    }
    return look;
}

// Before the caller opens the handles: who is the sender, does it still run, and what does its
// header say. Sets look.open_handles, or changes look.state when they must stay closed.
void SenderConnection::check_header(Look& look) {
    sender_pid_ = read_sender_pid(view_);
    if (sender_pid_ != 0 && sender_pid_ == os_.own_pid) {
        os_.watch(0); // it can still watch the sender that was here before
        look.state = Look::State::Refused;
        look.error = kSameProcessMessage;
        return;
    }
    os_.watch(sender_pid_);
    if (os_.exited()) {
        // Since the read in look(), the sender may have closed cleanly, or a new one may have
        // started. The next cook then connects to the new one.
        switch (read().state) {
            case SlotState::Shutdown:
                look.state = Look::State::Closed;
                break;
            case SlotState::VersionChanged:
                look.state = Look::State::Nothing;
                break;
            case SlotState::NoFrame:
            case SlotState::NewFrame:
                look.state = Look::State::Crashed;
                break;
        }
        return;
    }

    const uint32_t num_slots = read_num_slots(view_);
    look.error = slot_count_error(num_slots, mapped_size_);
    if (look.error.empty()) {
        layout_ = SHMLayout(num_slots);
        metadata_ = Metadata::read_from(view_, layout_);
        look.error = metadata_error(metadata_);
    }
    if (!look.error.empty()) {
        look.state = Look::State::Refused;
        return;
    }
    look.open_handles = true;
}

void SenderConnection::handles_opened(const Look& look) noexcept {
    handles_open_ = true;
    tried_idx_ = look.write_idx;
}

FrameStep SenderConnection::shown(const Look& look) noexcept {
    const FrameStep step =
        classify_frame_step(shown_idx_, producer_frame_, look.write_idx, look.meta.producer_frame);
    if (shown_idx_ == 0) {
        cadence_ = {}; // the first frame since the sender started
    }
    cadence_add(cadence_, look.meta.host_timestamp, static_cast<uint64_t>(look.write_idx - shown_idx_));
    producer_frame_ = look.meta.producer_frame;
    shown_idx_ = look.write_idx;
    return step;
}

} // namespace cudalink::core
