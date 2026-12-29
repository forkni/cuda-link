// node_status.h -- what a TOP tells its user: error, warning and status, the last error, and the
// fatal error that stops the TOP.
#pragma once

#include <cstdint>
#include <string>
#include <utility>

namespace cudalink::core {

class NodeStatus {
public:
    explicit NodeStatus(std::string first_status) : status(std::move(first_status)) {}

    std::string error;   // of this cook; TouchDesigner reads it after the cook, see error_read()
    std::string warning; // of this cook
    std::string status;  // stays until the next change
    // CUDA cannot work for this node: a CUDA error after which every later call of the process can
    // fail, or a device or runtime that the constructor refused. Set it together with 'error'. It
    // stays set: only a new node, or a new TouchDesigner, starts again.
    // (cudaDeviceReset() is not an option: it destroys the CUDA state of TouchDesigner too.)
    bool fatal = false;

    // The result of the constructor of the TOP. 'note' is not an error; it stays in init_note().
    void start(const std::string& start_error, bool is_fatal, const std::string& note) {
        error = start_error;
        fatal = is_fatal;
        if (fatal) {
            cause_ = start_error;
        }
        init_note_ = note;
    }

    // Call first in each cook. False after a fatal error: the texts then say so, and the cook must
    // make no CUDA call.
    [[nodiscard]] bool begin_cook() {
        warning.clear();
        if (!fatal) {
            error.clear();
            return true;
        }
        // The cause is still in 'error' when nobody read it after the cook that failed, and in
        // the last error when somebody did. Keep it: from now on 'error' has the text below.
        if (cause_.empty()) {
            cause_ = !error.empty() ? error : last_error_;
        }
        if (cause_.empty()) {
            cause_ = "unknown error";
        }
        error = "fatal CUDA error latched: " + cause_ +
                " -- recreate this node or restart TouchDesigner to recover";
        status = "Stopped: fatal CUDA error"; // not the status of the last good cook
        return false;
    }

    // Adds a warning after the ones that this cook already has.
    void add_warning(const std::string& text) {
        if (!warning.empty()) {
            warning += "; ";
        }
        warning += text;
    }

    // TouchDesigner has read 'error', which is not empty, after frame 'frame'. A TOP that cooks on
    // each frame shows an error for one cook only, so the text stays readable as the last error.
    void error_read(uint64_t frame) {
        set_last_error(std::move(error), frame);
        error.clear();
    }

    // For an error that no cook shows, such as a sender that crashed. Nothing clears the last
    // error; the next one takes its place.
    void set_last_error(std::string text, uint64_t frame) {
        last_error_ = std::move(text);
        last_error_frame_ = frame;
    }

    [[nodiscard]] const std::string& last_error() const noexcept { return last_error_; }
    [[nodiscard]] uint64_t last_error_frame() const noexcept { return last_error_frame_; }
    [[nodiscard]] const std::string& init_note() const noexcept { return init_note_; }

private:
    std::string cause_; // of the fatal error; empty until it is known
    std::string last_error_;
    uint64_t last_error_frame_ = 0;
    std::string init_note_;
};

} // namespace cudalink::core
