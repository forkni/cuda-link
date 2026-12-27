// sender_admission.h -- may a sender take a segment name now, and if not, why (CONTEXT.md
// "Admission"). It owns the order of the checks, the claim of the name and the texts for the user.
// Pure (no OS, no TD, no CUDA), so topcore_tests covers it on every platform. The Windows half is
// common/sender_admission_win.h; the Out TOP is the caller.
//
// One first connect:
//
//     admission.ask(name)               before any allocation (ADR-0019); stop when not Granted
//     UnfinishedStart start(&admission) from here on, a start that fails gives the name back
//     allocate, open the segment
//     admission.confirm(found)          stop when not Granted
//     write the segment, commit_version(), start.commit()
//
// And at the end of the session: set the shutdown flag, unmap the segment, admission.release().

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <utility>

#include "sender_liveness.h"

namespace cudalink::core {

// ERROR_ACCESS_DENIED of Windows: the one error that the text for the user explains.
constexpr uint32_t kAccessDeniedError = 5;

// What a look at the segment of a name found.
struct SegmentAnswer {
    // The process that the segment names as its live sender (running_sender_pid); 0: none, or
    // there is no segment.
    uint32_t pid = 0;
    // Set when the segment exists but this process may not open it: the Windows error.
    std::optional<uint32_t> open_error;
};

// What the admission asks the OS and does there, as functions, so that the rule itself is pure.
struct AdmissionOs {
    uint32_t own_pid = 0;
    std::function<int64_t()> now_ms; // any monotonic clock
    std::function<bool(uint32_t pid)> is_running;

    // True when a sender of the same kind in this process has the name (SenderNameClaim).
    std::function<bool(const std::string& name)> held_here;
    // Creates and writes nothing.
    std::function<SegmentAnswer(const std::string& name)> segment;
    // Process id of the sender that has the name in the sender directory; 0 for none.
    std::function<uint32_t(const std::string& name)> listed_holder;

    // Claims the name in the sender directory. Returns the process id of the sender that has it,
    // or 0 when this one may start.
    std::function<uint32_t(const std::string& name)> claim;
    // Holds the name in this process. False when another sender of it was faster.
    std::function<bool(const std::string& name)> hold_here;
    // Undoes claim() and hold_here(), each only when it was done.
    std::function<void()> release;
};

// The answer to a sender that asks for a name.
struct Admission {
    enum class State : uint8_t {
        Granted, // it may start
        Refused, // a live sender holds the name: 'text' is an error
        Waiting, // the name is free, but not for long enough yet: 'text' is a warning
    };
    State state = State::Granted;
    std::string text;
    bool first_refusal = false; // Refused now and not before: log it once
};

class SenderAdmission {
public:
    explicit SenderAdmission(AdmissionOs os) : os_(std::move(os)) {}
    // A copy would share the claims.
    SenderAdmission(const SenderAdmission&) = delete;
    SenderAdmission& operator=(const SenderAdmission&) = delete;

    // Call it once per cook while the sender has no segment, before it allocates anything. When
    // Granted, the sender has the claim until release().
    [[nodiscard]] Admission ask(const std::string& name) {
        std::string conflict = conflict_of(name);
        if (!conflict.empty()) {
            return refuse(std::move(conflict));
        }
        if (!refused_.may_take(/*held=*/false, os_.now_ms())) {
            return {Admission::State::Waiting, "'" + name +
                                                   "' is free again; starting when it stays free for " +
                                                   std::to_string(kRefusedNameFreeMs) + " ms"};
        }
        // Another sender can have claimed the name since the check above.
        if (const uint32_t holder = os_.claim(name)) {
            return refuse(held_by(name, holder));
        }
        name_ = name;
        return {};
    }

    // Asks again for the name of ask(), now that the sender has the segment open: another one can
    // have started during the allocations. One that is in the sender directory cannot; an older
    // sender can. 'found' is the segment that was there before, empty when this sender made it.
    // After a refusal, release() is still due.
    [[nodiscard]] Admission confirm(std::span<const uint8_t> found) {
        std::string conflict = conflict_in(name_, running_sender_pid(found.data(), found.size()));
        if (conflict.empty() && !os_.hold_here(name_)) {
            conflict = held_in_this_process(name_);
        }
        return conflict.empty() ? Admission{} : refuse(std::move(conflict));
    }

    // Gives the name back. Call it when the shutdown flag is set in the segment and the segment is
    // unmapped: the next sender writes to the same one. Safe to call more than once. A sender that
    // was refused stays refused.
    void release() { os_.release(); }

    // The user changed the name or toggled Active: ask() starts over with no delay.
    void reset() noexcept { refused_.reset(); }

private:
    // Why this sender, which has no segment, may not take 'name'; empty when it may. The segment
    // does not exist while its sender allocates: the sender directory names that one (ADR-0019).
    [[nodiscard]] std::string conflict_of(const std::string& name) const {
        if (os_.held_here(name)) {
            return held_in_this_process(name);
        }
        const SegmentAnswer segment = os_.segment(name);
        if (segment.open_error) {
            return cannot_open(name, *segment.open_error);
        }
        std::string conflict = conflict_in(name, segment.pid);
        if (conflict.empty()) {
            if (const uint32_t holder = os_.listed_holder(name)) {
                conflict = held_by(name, holder);
            }
        }
        return conflict;
    }

    // 'pid' is what the segment says. It is no conflict when that sender crashed. Our own pid
    // means another sender of this process: this one has no segment yet.
    [[nodiscard]] std::string conflict_in(const std::string& name, uint32_t pid) const {
        return pid != 0 && os_.is_running(pid) ? held_by(name, pid) : std::string();
    }

    [[nodiscard]] Admission refuse(std::string conflict) {
        const bool first = !refused_.refused();
        refused_.may_take(/*held=*/true, os_.now_ms());
        return {Admission::State::Refused, std::move(conflict), first};
    }

    // The texts are the ones of exporter.py's SenderConflictError.
    [[nodiscard]] static std::string held_in_this_process(const std::string& name) {
        return "SharedMemory '" + name +
               "' already has a sender in this process; close it or use a different Ipcmemname";
    }

    [[nodiscard]] std::string held_by(const std::string& name, uint32_t pid) const {
        if (pid == os_.own_pid) {
            return held_in_this_process(name);
        }
        return "SharedMemory '" + name + "' already has a running sender (process " + std::to_string(pid) +
               "); close that sender or use a different Ipcmemname";
    }

    // Its sender runs as administrator, for example. This sender could not create the segment
    // either, so it must not allocate for it on each cook.
    [[nodiscard]] static std::string cannot_open(const std::string& name, uint32_t error) {
        return "SharedMemory '" + name + "' cannot be opened (Windows error " + std::to_string(error) +
               (error == kAccessDeniedError ? ", access denied" : "") +
               "); close its sender or use a different Ipcmemname";
    }

    AdmissionOs os_;
    RefusedName refused_;
    std::string name_; // of the last granted ask()
};

// Gives the name back when a first connect fails. Declare it right after ask(), so that it runs
// after everything that the start made is undone. Null (a resize of a running sender) does nothing.
class UnfinishedStart {
public:
    explicit UnfinishedStart(SenderAdmission* admission) : admission_(admission) {}
    ~UnfinishedStart() {
        if (admission_ != nullptr) {
            admission_->release();
        }
    }
    UnfinishedStart(const UnfinishedStart&) = delete;
    UnfinishedStart& operator=(const UnfinishedStart&) = delete;
    UnfinishedStart(UnfinishedStart&&) = delete;
    UnfinishedStart& operator=(UnfinishedStart&&) = delete;

    void commit() noexcept { admission_ = nullptr; }

private:
    SenderAdmission* admission_;
};

} // namespace cudalink::core
