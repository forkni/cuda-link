// sender_names.h -- the Windows half of the sender name check (core/sender_liveness.h).
//
// process_is_running(): mirrors exporter.py::_process_is_running.
//
// SenderNameClaim: the names that senders of this DLL hold in this process. The sender pid in
// a segment cannot tell two Out TOPs of one TouchDesigner apart, so this record does. It is
// the twin of exporter.py::_OPEN_EXPORTERS. The .tox Sender does not write it.

#pragma once

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <cstdint>
#include <mutex>
#include <set>
#include <string>
#include <utility>

namespace cudalink::common {

// True when a process with this id exists and has not exited. The id can belong to a new,
// unrelated process when the system reused it. A process that this one may not query counts
// as running.
inline bool process_is_running(uint32_t pid) {
    if (pid == 0) {
        return false;
    }
    HANDLE process = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    if (!process) {
        return GetLastError() == ERROR_ACCESS_DENIED;
    }
    DWORD exitCode = 0;
    const bool known = GetExitCodeProcess(process, &exitCode) != 0;
    CloseHandle(process);
    return !known || exitCode == STILL_ACTIVE;
}

// One name held by one sender of this process, released by the destructor.
class SenderNameClaim {
public:
    SenderNameClaim() = default;
    ~SenderNameClaim() { release(); }

    SenderNameClaim(const SenderNameClaim&) = delete;
    SenderNameClaim& operator=(const SenderNameClaim&) = delete;
    SenderNameClaim(SenderNameClaim&&) = delete;
    SenderNameClaim& operator=(SenderNameClaim&&) = delete;

    // Holds 'name' from now on. False when another claim has it; this claim is then empty.
    bool take(const std::string& name) {
        release();
        std::string copy = name; // first: a failed copy after the insert would block the name for good
        Names& n = names();
        const std::scoped_lock lock(n.mutex);
        if (!n.held.insert(copy).second) {
            return false;
        }
        myName = std::move(copy);
        return true;
    }

    void release() noexcept {
        if (myName.empty()) {
            return;
        }
        Names& n = names();
        const std::scoped_lock lock(n.mutex);
        n.held.erase(myName);
        myName.clear();
    }

    // True when any claim of this process holds 'name'.
    static bool is_held(const std::string& name) {
        Names& n = names();
        const std::scoped_lock lock(n.mutex);
        return n.held.contains(name);
    }

private:
    struct Names {
        std::mutex mutex;
        std::set<std::string> held;
    };
    // One record per DLL. A function-local static, so it exists before the first node.
    static Names& names() {
        static Names theNames;
        return theNames;
    }

    std::string myName; // empty: holds nothing
};

} // namespace cudalink::common
