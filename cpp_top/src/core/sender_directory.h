// sender_directory.h -- the shared list of running senders (ADR-0019): its layout, and the rule
// that says who holds a name. Pure (no OS, no TD, no CUDA), so topcore_tests covers it on every
// platform. The Windows half (the mapping, the mutex, the segments) is
// common/sender_directory_win.h.
//
// Twin of src/cuda_link/sender_directory.py, which is the source of truth. The byte fixture
// sender_directory.bin holds the two layouts together.
//
//   Header (32 bytes): magic, layout version, record count, record size (uint32 each), 16 zero.
//   Then DIRECTORY_MAX_RECORDS records of DIRECTORY_RECORD_SIZE bytes, little-endian.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace cudalink::core {

constexpr uint32_t DIRECTORY_MAGIC = 0x44534C43; // "CLSD"
constexpr uint32_t DIRECTORY_LAYOUT_VERSION = 1;
constexpr uint32_t DIRECTORY_MAX_RECORDS = 64;
constexpr uint32_t DIRECTORY_HEADER_SIZE = 32;
constexpr uint32_t DIRECTORY_RECORD_SIZE = 224;
constexpr uint32_t DIRECTORY_TOTAL_SIZE =
    DIRECTORY_HEADER_SIZE + DIRECTORY_MAX_RECORDS * DIRECTORY_RECORD_SIZE;

// Within one record.
constexpr uint32_t DIRECTORY_PID_OFFSET = 0;        // uint32, 0 = empty record
constexpr uint32_t DIRECTORY_KIND_OFFSET = 4;       // uint32
constexpr uint32_t DIRECTORY_CLAIMED_AT_OFFSET = 8; // uint64, GetTickCount64 in ms
constexpr uint32_t DIRECTORY_NAME_OFFSET = 16;      // UTF-8, zero-terminated
constexpr uint32_t DIRECTORY_NAME_SIZE = 128;
constexpr uint32_t DIRECTORY_PROGRAM_OFFSET = 144; // UTF-8, zero-terminated
constexpr uint32_t DIRECTORY_PROGRAM_SIZE = 64;

// A claim blocks its name for this long while its segment does not exist yet. The sender
// allocates its GPU buffers in that time. An older claim with no live segment is one whose
// removal failed.
constexpr uint64_t kClaimFreshMs = 5000;

// Which code publishes. It tells two senders of one TouchDesigner process apart.
enum class SenderKind : uint32_t { Python = 1, Tox = 2, Cpp = 3 };

struct SenderRecord {
    uint32_t pid = 0;
    SenderKind kind = SenderKind::Cpp;
    uint64_t claimed_at = 0;
    std::string name;
    std::string program;
};

namespace detail {

inline uint32_t directory_u32(const uint8_t* at) noexcept {
    uint32_t value = 0;
    std::memcpy(&value, at, sizeof(value));
    return value;
}

inline constexpr size_t record_offset(uint32_t index) noexcept {
    return DIRECTORY_HEADER_SIZE + static_cast<size_t>(index) * DIRECTORY_RECORD_SIZE;
}

// Strict, as Python's decoder is: no overlong form, no surrogate, nothing above U+10FFFF.
inline bool is_utf8(std::string_view text) noexcept {
    size_t i = 0;
    while (i < text.size()) {
        const auto lead = static_cast<uint8_t>(text[i]);
        size_t more = 0;
        uint8_t low = 0x80; // the range of the second byte
        uint8_t high = 0xBF;
        if (lead < 0x80) {
            more = 0;
        } else if (lead >= 0xC2 && lead <= 0xDF) {
            more = 1;
        } else if (lead >= 0xE0 && lead <= 0xEF) {
            more = 2;
            low = lead == 0xE0 ? 0xA0 : low;
            high = lead == 0xED ? 0x9F : high;
        } else if (lead >= 0xF0 && lead <= 0xF4) {
            more = 3;
            low = lead == 0xF0 ? 0x90 : low;
            high = lead == 0xF4 ? 0x8F : high;
        } else {
            return false;
        }
        if (text.size() - i <= more) {
            return false;
        }
        for (size_t k = 1; k <= more; ++k) {
            const auto next = static_cast<uint8_t>(text[i + k]);
            if (next < low || next > high) {
                return false;
            }
            low = 0x80;
            high = 0xBF;
        }
        i += more + 1;
    }
    return true;
}

// The zero-terminated UTF-8 text of a field; empty when it is empty or not valid.
inline std::string field_text(const uint8_t* field, size_t size) {
    const uint8_t* end = std::find(field, field + size, uint8_t{0});
    std::string text(field, end);
    return end != field + size && is_utf8(text) ? text : std::string();
}

} // namespace detail

// 'text' cut at a character, so that a zero still fits in 'size' bytes.
inline std::string fit_text(std::string text, size_t size) {
    if (text.size() >= size) {
        size_t end = size - 1;
        while (end > 0 && (static_cast<uint8_t>(text[end]) & 0xC0U) == 0x80U) {
            --end;
        }
        text.resize(end);
    }
    return text;
}

// True when a record can hold 'name'. A sender with another name starts unlisted.
inline bool fits_directory(const std::string& name) noexcept {
    return !name.empty() && name.size() < DIRECTORY_NAME_SIZE && detail::is_utf8(name);
}

// In each function below, 'buf' points at DIRECTORY_TOTAL_SIZE bytes. Any process can write the
// mapping, so every field that is read is checked.

inline bool directory_is_ours(const uint8_t* buf) noexcept {
    return detail::directory_u32(buf) == DIRECTORY_MAGIC &&
           detail::directory_u32(buf + 4) == DIRECTORY_LAYOUT_VERSION &&
           detail::directory_u32(buf + 8) == DIRECTORY_MAX_RECORDS &&
           detail::directory_u32(buf + 12) == DIRECTORY_RECORD_SIZE;
}

// Writes the header of a new mapping (all zero). False for a mapping with another layout.
inline bool init_directory(uint8_t* buf) noexcept {
    if (std::all_of(buf, buf + DIRECTORY_HEADER_SIZE, [](uint8_t b) { return b == 0; })) {
        const uint32_t header[4] = {DIRECTORY_MAGIC, DIRECTORY_LAYOUT_VERSION, DIRECTORY_MAX_RECORDS,
                                    DIRECTORY_RECORD_SIZE};
        std::memcpy(buf, header, sizeof(header));
    }
    return directory_is_ours(buf);
}

// The record at 'index'; nullopt when it is empty or a field is not valid.
inline std::optional<SenderRecord> read_sender_record(const uint8_t* buf, uint32_t index) {
    const uint8_t* at = buf + detail::record_offset(index);
    const uint32_t pid = detail::directory_u32(at + DIRECTORY_PID_OFFSET);
    const uint32_t kind = detail::directory_u32(at + DIRECTORY_KIND_OFFSET);
    if (pid == 0 || kind < static_cast<uint32_t>(SenderKind::Python) ||
        kind > static_cast<uint32_t>(SenderKind::Cpp)) {
        return std::nullopt;
    }
    SenderRecord record;
    record.pid = pid;
    record.kind = static_cast<SenderKind>(kind);
    std::memcpy(&record.claimed_at, at + DIRECTORY_CLAIMED_AT_OFFSET, sizeof(record.claimed_at));
    record.name = detail::field_text(at + DIRECTORY_NAME_OFFSET, DIRECTORY_NAME_SIZE);
    record.program = detail::field_text(at + DIRECTORY_PROGRAM_OFFSET, DIRECTORY_PROGRAM_SIZE);
    if (record.name.empty()) {
        return std::nullopt;
    }
    return record;
}

inline void clear_sender_record(uint8_t* buf, uint32_t index) noexcept {
    uint8_t* at = buf + detail::record_offset(index);
    std::memset(at + DIRECTORY_PID_OFFSET, 0, sizeof(uint32_t));
    std::memset(at, 0, DIRECTORY_RECORD_SIZE);
}

// The caller checked fits_directory(record.name). The pid goes in last: a process that is killed
// in between leaves an empty record.
inline void write_sender_record(uint8_t* buf, uint32_t index, const SenderRecord& record) {
    clear_sender_record(buf, index);
    uint8_t* at = buf + detail::record_offset(index);
    const auto kind = static_cast<uint32_t>(record.kind);
    const std::string program = fit_text(record.program, DIRECTORY_PROGRAM_SIZE);
    std::memcpy(at + DIRECTORY_KIND_OFFSET, &kind, sizeof(kind));
    std::memcpy(at + DIRECTORY_CLAIMED_AT_OFFSET, &record.claimed_at, sizeof(record.claimed_at));
    std::memcpy(at + DIRECTORY_NAME_OFFSET, record.name.data(), record.name.size());
    std::memcpy(at + DIRECTORY_PROGRAM_OFFSET, program.data(), program.size());
    std::memcpy(at + DIRECTORY_PID_OFFSET, &record.pid, sizeof(record.pid));
}

// What the claim rule asks about a record, so that the rule itself is pure.
struct SenderJudge {
    uint32_t own_pid = 0;
    uint64_t now_ms = 0;
    std::function<bool(uint32_t pid)> is_running;
    std::function<bool(const std::string& name, uint32_t pid)> is_live;

    // True while the sender of the record runs and publishes, or is about to.
    [[nodiscard]] bool holds_its_name(const SenderRecord& record) const {
        if (!is_running(record.pid)) {
            return false;
        }
        // Both ways: a claim can be a few ms ahead of the clock (next_claim_time).
        const uint64_t age =
            now_ms > record.claimed_at ? now_ms - record.claimed_at : record.claimed_at - now_ms;
        return age < kClaimFreshMs || is_live(record.name, record.pid);
    }
};

// Process id of the sender that keeps a C++ sender of this process off 'name'; 0 for none. Two
// Out TOPs of one process are not told apart here: SenderNameClaim does that. Our own process id
// means a .tox or Python sender in this process.
inline uint32_t directory_holder(const uint8_t* buf, const std::string& name, const SenderJudge& judge) {
    for (uint32_t i = 0; i < DIRECTORY_MAX_RECORDS; ++i) {
        const std::optional<SenderRecord> record = read_sender_record(buf, i);
        if (!record || record->name != name ||
            (record->pid == judge.own_pid && record->kind == SenderKind::Cpp)) {
            continue;
        }
        if (judge.holds_its_name(*record)) {
            return record->pid;
        }
    }
    return 0;
}

// Where a sender that may take 'name' writes its record; nullopt when the table is full. The
// caller checked directory_holder(), so a record that has this name is ours or an old one.
inline std::optional<uint32_t> directory_place(const uint8_t* buf, const std::string& name,
                                               const SenderJudge& judge) {
    std::optional<uint32_t> empty;
    std::vector<uint32_t> used;
    for (uint32_t i = 0; i < DIRECTORY_MAX_RECORDS; ++i) {
        const std::optional<SenderRecord> record = read_sender_record(buf, i);
        if (!record) {
            empty = empty ? empty : i;
        } else if (record->name == name) {
            return i;
        } else {
            used.push_back(i);
        }
    }
    if (empty) {
        return empty;
    }
    for (const uint32_t i : used) {
        const std::optional<SenderRecord> record = read_sender_record(buf, i);
        if (!record || !judge.holds_its_name(*record)) {
            return i;
        }
    }
    return std::nullopt;
}

// The time for a new claim at 'index': later than a record of this process that it replaces, so
// that the older claim does not remove the new one (GetTickCount64 has steps of about 16 ms).
inline uint64_t next_claim_time(const uint8_t* buf, uint32_t index, const SenderJudge& judge) {
    const std::optional<SenderRecord> old = read_sender_record(buf, index);
    return old && old->pid == judge.own_pid ? std::max(judge.now_ms, old->claimed_at + 1) : judge.now_ms;
}

} // namespace cudalink::core
