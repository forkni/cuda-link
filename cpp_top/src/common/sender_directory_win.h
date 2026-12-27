// sender_directory_win.h -- the Windows half of the sender directory (core/sender_directory.h,
// ADR-0019): the shared mapping and its mutex, the claim of one Out TOP, and the list for the
// menu of the In TOP. Twin of the Windows part of src/cuda_link/sender_directory.py.
//
// The directory is a help, not a condition: when it cannot be used, a sender starts unlisted and
// only the check of the segment protects its name.

#pragma once

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "../core/sender_directory.h"
#include "../core/sender_liveness.h"
#include "sender_names.h"
#include "win_util.h"

namespace cudalink::common {

// The cook thread must not stall. A refused sender, which asks on each cook, does not wait.
constexpr DWORD kDirectoryReadWaitMs = 10;
constexpr DWORD kDirectoryWriteWaitMs = 100;

// The name of the mapping; its mutex adds "_mutex". Only a test changes it, so that it does not
// see the senders of this machine.
inline std::wstring& sender_directory_name() {
    static std::wstring name = L"cudalink_senders_v1";
    return name;
}

// An open mapping with its view; view is null when it does not exist or may not be opened.
class MappedView {
public:
    MappedView(HANDLE mapping, DWORD access, size_t size) : myMapping(mapping) {
        if (myMapping) {
            view = static_cast<uint8_t*>(MapViewOfFile(myMapping, access, 0, 0, size));
        }
        if (!view) {
            error = GetLastError();
        }
    }
    ~MappedView() {
        if (view) UnmapViewOfFile(view);
        if (myMapping) CloseHandle(myMapping);
    }
    MappedView(const MappedView&) = delete;
    MappedView& operator=(const MappedView&) = delete;
    MappedView(MappedView&&) = delete;
    MappedView& operator=(MappedView&&) = delete;

    // The accessible size: any process can make a segment that is smaller than it says.
    [[nodiscard]] size_t size() const noexcept {
        MEMORY_BASIC_INFORMATION mbi{};
        return view && VirtualQuery(view, &mbi, sizeof(mbi)) != 0 ? mbi.RegionSize : 0;
    }

    uint8_t* view = nullptr;
    DWORD error = ERROR_SUCCESS; // why there is no view

private:
    HANDLE myMapping;
};

// The segment of a sender, read only.
class SegmentView : public MappedView {
public:
    explicit SegmentView(const std::string& name)
        : MappedView(OpenFileMappingW(FILE_MAP_READ, FALSE, widen(name.c_str()).c_str()), FILE_MAP_READ, 0) {}

    // Process id of the sender that publishes in it now; 0 for none.
    [[nodiscard]] uint32_t sender_pid() const noexcept { return core::running_sender_pid(view, size()); }
};

class SenderDirectory {
public:
    enum class Access : uint8_t { Read, Write }; // Write makes the mapping when no sender runs yet

    // MapViewOfFile fails for a mapping that is smaller than the size asked for, so each read
    // stays inside the view.
    explicit SenderDirectory(Access access)
        : myView(access == Access::Write
                     ? CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0,
                                          core::DIRECTORY_TOTAL_SIZE, sender_directory_name().c_str())
                     : OpenFileMappingW(FILE_MAP_READ, FALSE, sender_directory_name().c_str()),
                 access == Access::Write ? FILE_MAP_ALL_ACCESS : FILE_MAP_READ, core::DIRECTORY_TOTAL_SIZE) {
        const std::wstring mutexName = sender_directory_name() + L"_mutex";
        myMutex = access == Access::Write ? CreateMutexW(nullptr, FALSE, mutexName.c_str())
                                          : OpenMutexW(SYNCHRONIZE, FALSE, mutexName.c_str());
    }
    ~SenderDirectory() {
        if (myMutex) CloseHandle(myMutex);
    }
    SenderDirectory(const SenderDirectory&) = delete;
    SenderDirectory& operator=(const SenderDirectory&) = delete;
    SenderDirectory(SenderDirectory&&) = delete;
    SenderDirectory& operator=(SenderDirectory&&) = delete;

    [[nodiscard]] uint8_t* buf() const noexcept { return myView.view; }

    // Holds the mutex, when it came in time. A mutex that a killed process held counts as taken:
    // each record is checked when it is read.
    class Lock {
    public:
        Lock(const SenderDirectory& directory, DWORD waitMs) : myMutex(directory.myMutex) {
            const DWORD result = myMutex ? WaitForSingleObject(myMutex, waitMs) : WAIT_FAILED;
            myHeld = result == WAIT_OBJECT_0 || result == WAIT_ABANDONED;
        }
        ~Lock() {
            if (myHeld) ReleaseMutex(myMutex);
        }
        Lock(const Lock&) = delete;
        Lock& operator=(const Lock&) = delete;
        Lock(Lock&&) = delete;
        Lock& operator=(Lock&&) = delete;

        [[nodiscard]] bool held() const noexcept { return myHeld; }

    private:
        HANDLE myMutex;
        bool myHeld = false;
    };

private:
    MappedView myView;
    HANDLE myMutex = nullptr;
};

inline core::SenderJudge sender_judge() {
    return {GetCurrentProcessId(), GetTickCount64(), process_is_running,
            [](const std::string& name, uint32_t pid) { return SegmentView(name).sender_pid() == pid; }};
}

// File name of this program in UTF-8, for example TouchDesigner.exe.
inline std::string program_name() {
    wchar_t path[1024] = {};
    GetModuleFileNameW(nullptr, path, static_cast<DWORD>(std::size(path)) - 1);
    const std::wstring full(path);
    const std::wstring file = full.substr(full.find_last_of(L'\\') + 1); // npos + 1 is 0
    std::string text(file.size() * 3, '\0');
    text.resize(static_cast<size_t>(WideCharToMultiByte(CP_UTF8, 0, file.c_str(),
                                                        static_cast<int>(file.size()), text.data(),
                                                        static_cast<int>(text.size()), nullptr, nullptr)));
    return text;
}

// The record of one Out TOP, removed by the destructor.
class DirectoryClaim {
public:
    DirectoryClaim() = default;
    ~DirectoryClaim() { release(); }

    DirectoryClaim(const DirectoryClaim&) = delete;
    DirectoryClaim& operator=(const DirectoryClaim&) = delete;
    DirectoryClaim(DirectoryClaim&&) = delete;
    DirectoryClaim& operator=(DirectoryClaim&&) = delete;

    // Takes 'name', before the sender allocates or writes anything. Returns the process id of the
    // sender that has it, or 0 when this one may start: listed() then tells if it has a record.
    uint32_t take(const std::string& name) {
        release();
        if (!core::fits_directory(name)) {
            return 0;
        }
        auto directory = std::make_unique<SenderDirectory>(SenderDirectory::Access::Write);
        const SenderDirectory::Lock lock(*directory, kDirectoryWriteWaitMs); // released before 'directory'
        uint8_t* buf = directory->buf();
        if (!lock.held() || !buf || !core::init_directory(buf)) {
            return 0;
        }
        const core::SenderJudge judge = sender_judge();
        if (const uint32_t holder = core::directory_holder(buf, name, judge)) {
            return holder;
        }
        const std::optional<uint32_t> place = core::directory_place(buf, name, judge);
        if (!place) {
            return 0;
        }
        core::SenderRecord record{judge.own_pid, core::SenderKind::Cpp,
                                  core::next_claim_time(buf, *place, judge), name, program_name()};
        core::write_sender_record(buf, *place, record);
        myIndex = *place;
        myRecord = std::move(record);
        myDirectory = std::move(directory);
        return 0;
    }

    // Call it after the shutdown flag is set in the segment. Safe to call more than once.
    void release() {
        const std::unique_ptr<SenderDirectory> directory = std::exchange(myDirectory, nullptr);
        if (!directory) {
            return;
        }
        const SenderDirectory::Lock lock(*directory, kDirectoryWriteWaitMs);
        if (!lock.held()) {
            return; // the claim ends by its age
        }
        const std::optional<core::SenderRecord> now = core::read_sender_record(directory->buf(), myIndex);
        if (now && now->pid == myRecord.pid && now->claimed_at == myRecord.claimed_at &&
            now->name == myRecord.name) {
            core::clear_sender_record(directory->buf(), myIndex);
        }
    }

    [[nodiscard]] bool listed() const noexcept { return myDirectory != nullptr; }

private:
    std::unique_ptr<SenderDirectory> myDirectory; // open while listed: the mapping lives with its handles
    core::SenderRecord myRecord;
    uint32_t myIndex = 0;
};

// The process whose record keeps an Out TOP of this process off 'name'; 0 when there is none, or
// when the directory is busy: DirectoryClaim::take() still decides. Never waits.
inline uint32_t directory_name_holder(const std::string& name) {
    const SenderDirectory directory(SenderDirectory::Access::Read);
    const SenderDirectory::Lock lock(directory, 0);
    if (!lock.held() || !directory.buf() || !core::directory_is_ours(directory.buf())) {
        return 0;
    }
    return core::directory_holder(directory.buf(), name, sender_judge());
}

// One live sender. The size is the one its segment has now.
struct SenderInfo {
    std::string name;
    uint32_t pid = 0;
    std::string program;
    uint32_t width = 0;
    uint32_t height = 0;
};

// The senders that publish now in this Windows session, by name. A sender is in the list only
// while its own segment confirms it, so one that crashed is gone at the next call.
inline std::vector<SenderInfo> list_senders() {
    std::vector<uint8_t> image;
    {
        const SenderDirectory directory(SenderDirectory::Access::Read);
        if (!directory.buf()) {
            return {};
        }
        // Without the mutex the copy can hold a half-written record. Each one is checked below.
        const SenderDirectory::Lock lock(directory, kDirectoryReadWaitMs);
        image.assign(directory.buf(), directory.buf() + core::DIRECTORY_TOTAL_SIZE);
    }
    if (!core::directory_is_ours(image.data())) {
        return {};
    }
    std::vector<SenderInfo> found;
    for (uint32_t i = 0; i < core::DIRECTORY_MAX_RECORDS; ++i) {
        const std::optional<core::SenderRecord> record = core::read_sender_record(image.data(), i);
        if (!record) {
            continue;
        }
        const SegmentView segment(record->name);
        if (segment.sender_pid() != record->pid) {
            continue;
        }
        const core::SHMLayout layout(core::read_num_slots(segment.view));
        // The process check: a receiver can hold the segment of a sender that crashed.
        if (segment.size() < layout.total_size() || !process_is_running(record->pid)) {
            continue;
        }
        const core::Metadata metadata = core::Metadata::read_from(segment.view, layout);
        found.push_back({record->name, record->pid, record->program, metadata.width, metadata.height});
    }
    std::stable_sort(found.begin(), found.end(),
                     [](const SenderInfo& a, const SenderInfo& b) { return a.name < b.name; });
    found.erase(std::unique(found.begin(), found.end(),
                            [](const SenderInfo& a, const SenderInfo& b) { return a.name == b.name; }),
                found.end());
    return found;
}

} // namespace cudalink::common
