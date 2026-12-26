// process_watch.h -- tells when the sender's process ends without a shutdown flag (a crash).
//
// Mirrors _doorbell.py::ProcessWatch.

#pragma once

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <cstdint>
#include <utility>

namespace cudalink::common {

// Watches the process that has this id now. While its handle is open the system cannot give
// the id to another process, so the answer stays exact. Without a watch exited() stays false:
// for id 0 (the sender gave none) and for a process that this one may not open, for example
// one that runs as administrator.
class ProcessWatch {
public:
    ProcessWatch() = default;
    explicit ProcessWatch(uint32_t pid) {
        if (pid == 0) {
            return;
        }
        myProcess = OpenProcess(SYNCHRONIZE, FALSE, pid);
        // ERROR_INVALID_PARAMETER: the system has no process with this id.
        myExited = !myProcess && GetLastError() == ERROR_INVALID_PARAMETER;
    }
    ~ProcessWatch() {
        if (myProcess) {
            CloseHandle(myProcess);
        }
    }

    ProcessWatch(const ProcessWatch&) = delete;
    ProcessWatch& operator=(const ProcessWatch&) = delete;
    ProcessWatch(ProcessWatch&& other) noexcept
        : myProcess(std::exchange(other.myProcess, nullptr)), myExited(std::exchange(other.myExited, false)) {
    }
    ProcessWatch& operator=(ProcessWatch&& other) noexcept {
        std::swap(myProcess, other.myProcess);
        std::swap(myExited, other.myExited);
        return *this;
    }

    // True from the moment when the process ended. Never blocks.
    [[nodiscard]] bool exited() const noexcept {
        return myExited || (myProcess && WaitForSingleObject(myProcess, 0) == WAIT_OBJECT_0);
    }

private:
    HANDLE myProcess = nullptr;
    bool myExited = false;
};

} // namespace cudalink::common
