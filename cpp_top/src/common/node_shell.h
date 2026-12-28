// node_shell.h -- what both Custom TOPs have around their own work: the texts for the user
// (core/node_status.h), the frame count, the cook times and the debug log.
//
// A TOP holds one NodeShell. Nothing here catches an exception: each method that TouchDesigner
// calls keeps its own fence (ADR-0009).
#pragma once

#include <chrono>
#include <cstdint>
#include <string>
#include <utility>

#include "CPlusPlus_Common.h"
#include "bench_accumulator.h"
#include "debug_log.h"
#include "../core/node_status.h"

namespace cudalink::common {

class NodeShell : public core::NodeStatus {
public:
    // 'log_file' is the name of the debug log in the TEMP folder.
    NodeShell(std::string first_status, std::string log_file)
        : NodeStatus(std::move(first_status)), logger_(std::move(log_file)) {}

    uint64_t frames = 0; // sent or shown by this node

    // CPU times in microseconds: cook_us of the last cook that reached end_cook(), the others of the
    // last cook that copied a frame. The three parts are apart, so that the cost of
    // the TouchDesigner calls does not hide in the copy.
    float cook_us = 0.0f;  // all of execute()
    float begin_us = 0.0f; // beginCUDAOperations()
    float copy_us = 0.0f;  // the CUDA calls between them; they only queue work on the GPU
    float end_us = 0.0f;   // endCUDAOperations()

    // The Debug parameter, read once per cook. Off: no log file and no GPU timing.
    void set_debug(bool on) { logger_.setEnabled(on); }
    [[nodiscard]] bool debug() const { return logger_.enabled(); }
    // Writes one line. Does nothing without Debug.
    void log(const std::string& message) { logger_.log(message, frames); }
    [[nodiscard]] DebugLogger& logger() noexcept { return logger_; }

    // Call in each cook, after set_debug(): the constructor of a TOP cannot read Debug, so its note
    // waits for the first cook. The Info DAT shows the note at any time.
    void log_init_note_once() {
        if (std::exchange(init_note_logged_, true) || init_note().empty()) {
            return;
        }
        log("init: " + init_note());
    }

    // A GPU time of this cook, for the log.
    struct GpuTime {
        const char* name;
        float us;
    };

    // Call last in a cook. A cook that returns before it leaves cook_us as it was. With Debug,
    // every 97th call logs the mean times, as the Python exporter does, so that no Info CHOP is
    // needed to compare two peers.
    void end_cook(std::chrono::steady_clock::time_point start, GpuTime first, GpuTime second) {
        cook_us = std::chrono::duration<float, std::micro>(std::chrono::steady_clock::now() - start).count();
        if (debug()) {
            bench_.record(cook_us, copy_us, begin_us, end_us, first.us, first.name, second.us, second.name,
                          frames, logger_);
        }
    }

    // The answers to getErrorString(), getWarningString() and getInfoPopupString().
    void show_error(TD::OP_String* text) {
        text->setString(error.c_str());
        if (!error.empty()) {
            error_read(frames);
            log("ERROR: " + last_error());
        }
    }
    void show_warning(TD::OP_String* text) {
        text->setString(warning.c_str());
        if (!warning.empty()) {
            log("WARNING: " + warning);
            warning.clear();
        }
    }
    void show_status(TD::OP_String* text) const { text->setString(status.c_str()); }

private:
    DebugLogger logger_;
    BenchAccumulator bench_;
    bool init_note_logged_ = false;
};

} // namespace cudalink::common
