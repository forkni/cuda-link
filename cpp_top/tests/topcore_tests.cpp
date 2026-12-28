// topcore_tests -- golden-byte parity tests for the TD-free, CUDA-free protocol core.
//
// The fixtures in tests/fixtures/ are written by scripts/gen_golden_shm.py through
// src/cuda_link/shm_protocol.py (the source of truth). This binary runs the same
// operations through ring_writer / shm_layout.h and byte-compares, then runs
// ring_reader::acquire_slot on the Python-written buffers.
//
// The scenario values below are mirrored from gen_golden_shm.py. Change both together,
// then regenerate: python scripts/gen_golden_shm.py
//
// Usage: topcore_tests [fixture_dir]   (default: CUDALINK_FIXTURE_DIR from CMake)

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "common_page.h"
#include "doorbell_name.h"
#include "frame_step.h"
#include "frame_wait.h"
#include "node_status.h"
#include "pixel_codec.h"
#include "retire_queue.h"
#include "ring_reader.h"
#include "ring_writer.h"
#include "sender_admission.h"
#include "sender_connection.h"
#include "sender_directory.h"
#include "sender_liveness.h"
#include "shm_layout.h"

#ifdef _WIN32
#include "../src/common/sender_admission_win.h"
#include "../src/common/sender_directory_win.h"
#include "../src/common/sender_names.h"
#undef near // a windows.h macro; test_pixel_codec_roundtrip has a local of this name
#endif

using namespace cudalink::core; // NOLINT(google-build-using-namespace)

namespace {

int g_failures = 0;
int g_checks = 0;

#define CHECK(expr)                                                                                          \
    do {                                                                                                     \
        ++g_checks;                                                                                          \
        if (!(expr)) {                                                                                       \
            ++g_failures;                                                                                    \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s [%s]\n", __FILE__, __LINE__, #expr,                \
                         g_ctx.c_str());                                                                     \
        }                                                                                                    \
    } while (0)

std::string g_ctx;
std::filesystem::path g_fixture_dir;

using Bytes = std::vector<uint8_t>;

// --- Scenario values (mirrored from scripts/gen_golden_shm.py) ---------------------------
constexpr uint64_t kVersion = 0x0102030405060708ULL;
constexpr uint32_t kSenderPid = 0x0A0B0C0DU;
constexpr uint32_t kWriteIdx = 6;
constexpr std::array<uint32_t, 3> kSlotCounts{2, 3, 4};
constexpr std::array<uint32_t, 3> kExpectedSlot{1, 2, 1}; // (6 - 1) % N for N = 2, 3, 4

// Frame w carries slot_meta_for(w); frames 1..kWriteIdx are published in order.
constexpr double kHostTimestampBase = 12345.678;
constexpr uint64_t kProducerFrameBase = 0x1122334455667700ULL;
constexpr uint64_t kSourceTimestampUsBase = 0x0102030405060700ULL;
constexpr uint32_t kStreamId = 0x0000ABCDU;

SlotMeta slot_meta_for(uint32_t write_idx) {
    SlotMeta m;
    m.host_timestamp = kHostTimestampBase + write_idx;
    m.producer_frame = kProducerFrameBase + write_idx;
    m.source_timestamp_us = kSourceTimestampUsBase + write_idx;
    m.stream_id = kStreamId;
    return m;
}

bool same_slot_meta(const SlotMeta& a, const SlotMeta& b) {
    return a.host_timestamp == b.host_timestamp && a.producer_frame == b.producer_frame &&
           a.source_timestamp_us == b.source_timestamp_us && a.stream_id == b.stream_id &&
           a.meta_flags == b.meta_flags;
}

// The last frame in 1..kWriteIdx that went to 'slot' of an N-slot ring.
uint32_t last_write_idx_in_slot(uint32_t slot, uint32_t num_slots) {
    uint32_t last = 0;
    for (uint32_t w = 1; w <= kWriteIdx; ++w) {
        if ((w - 1) % num_slots == slot) {
            last = w;
        }
    }
    return last;
}

struct MetaCase {
    const char* name;
    uint32_t width;
    uint32_t height;
    uint32_t num_comps;
    uint8_t kind;
    uint8_t bits;
    uint16_t flags;
};

// Same order as METADATA_CASES in gen_golden_shm.py; kind/bits/flags from DtypeCodec.
constexpr std::array<MetaCase, 9> kMetaCases{{
    {"float32_rgba", 1920, 1080, 4, FORMAT_KIND_FLOAT, 32, 0},
    {"float16_rgba", 1280, 720, 4, FORMAT_KIND_FLOAT, 16, 0},
    {"bfloat16_mono", 640, 480, 1, FORMAT_KIND_FLOAT, 16, FLAGS_BFLOAT16},
    {"uint8_rgba", 1920, 1080, 4, FORMAT_KIND_UNSIGNED, 8, 0},
    {"uint8_bgra", 1920, 1080, 4, FORMAT_KIND_UNSIGNED, 8, FLAGS_BGRA},
    {"uint8_mono_alpha", 512, 512, 2, FORMAT_KIND_UNSIGNED, 8, FLAGS_MONO_ALPHA},
    {"uint16_mono", 1024, 1024, 1, FORMAT_KIND_UNSIGNED, 16, 0},
    {"int8_mono", 256, 256, 1, FORMAT_KIND_SIGNED, 8, 0},
    {"int16_rg", 256, 256, 2, FORMAT_KIND_SIGNED, 16, 0},
}};
constexpr size_t kRingMetaCase = 4; // uint8_bgra

Metadata to_metadata(const MetaCase& c) {
    Metadata m;
    m.width = c.width;
    m.height = c.height;
    m.num_comps = c.num_comps;
    m.format_kind = c.kind;
    m.bits_per_comp = c.bits;
    m.flags = c.flags;
    m.data_size = static_cast<uint32_t>(m.expected_size());
    return m;
}

bool same_metadata(const Metadata& a, const Metadata& b) {
    return a.width == b.width && a.height == b.height && a.num_comps == b.num_comps &&
           a.format_kind == b.format_kind && a.bits_per_comp == b.bits_per_comp && a.flags == b.flags &&
           a.data_size == b.data_size;
}

std::array<uint8_t, IPC_HANDLE_SIZE> mem_handle(uint32_t slot, uint32_t salt = 0) {
    std::array<uint8_t, IPC_HANDLE_SIZE> h{};
    for (uint32_t k = 0; k < IPC_HANDLE_SIZE; ++k) {
        h[k] = static_cast<uint8_t>((slot * 64 + k + 1 + salt) & 0xFFU);
    }
    return h;
}

std::array<uint8_t, IPC_HANDLE_SIZE> event_handle(uint32_t slot, uint32_t salt = 0) {
    std::array<uint8_t, IPC_HANDLE_SIZE> h{};
    for (uint32_t k = 0; k < IPC_HANDLE_SIZE; ++k) {
        h[k] = static_cast<uint8_t>((((slot * 64 + k) * 7 + 0x80 + salt) & 0xFFU));
    }
    return h;
}

Bytes load_fixture(const char* name) {
    const std::filesystem::path path = g_fixture_dir / name;
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "cannot open fixture %s\n", path.string().c_str());
        ++g_failures;
        return {};
    }
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

// Reports the first differing offset so a failure names the field that moved.
bool bytes_equal(const Bytes& actual, const Bytes& expected) {
    if (actual.size() != expected.size()) {
        std::fprintf(stderr, "  size %zu != fixture size %zu [%s]\n", actual.size(), expected.size(),
                     g_ctx.c_str());
        return false;
    }
    for (size_t i = 0; i < actual.size(); ++i) {
        if (actual[i] != expected[i]) {
            std::fprintf(stderr, "  first difference at byte %zu: 0x%02x != fixture 0x%02x [%s]\n", i,
                         actual[i], expected[i], g_ctx.c_str());
            return false;
        }
    }
    return true;
}

// The Out TOP's init sequence (CudaLinkOutTOP::reallocate) without the CUDA calls.
void write_session(Bytes& buf, const SHMLayout& layout, uint64_t version, uint32_t salt = 0) {
    write_init_header(buf.data(), layout, layout.num_slots(), kSenderPid);
    for (uint32_t slot = 0; slot < layout.num_slots(); ++slot) {
        const auto mem = mem_handle(slot, salt);
        const auto evt = event_handle(slot, salt);
        write_slot_handle(buf.data(), layout, slot, mem.data(), evt.data());
    }
    to_metadata(kMetaCases[kRingMetaCase]).pack_into(buf.data(), layout);
    clear_shutdown(buf.data(), layout);
    commit_version(buf.data(), layout, version);
}

Bytes cpp_ring(uint32_t num_slots, bool do_publish) {
    const SHMLayout layout(num_slots);
    Bytes buf(layout.total_size(), 0);
    write_session(buf, layout, kVersion);
    if (do_publish) {
        for (uint32_t w = 1; w <= kWriteIdx; ++w) {
            publish(buf.data(), layout, w, slot_meta_for(w));
        }
    }
    return buf;
}

// Offsets whose bytes differ between two equal-size buffers.
std::vector<size_t> changed_offsets(const Bytes& before, const Bytes& after) {
    std::vector<size_t> out;
    for (size_t i = 0; i < before.size(); ++i) {
        if (before[i] != after[i]) {
            out.push_back(i);
        }
    }
    return out;
}

bool all_within(const std::vector<size_t>& offsets, size_t begin, size_t end) {
    for (size_t off : offsets) {
        if (off < begin || off >= end) {
            return false;
        }
    }
    return true;
}

// --- Writer parity --------------------------------------------------------------------------

void test_layout_sizes() {
    g_ctx = "layout sizes";
    // Pinned in tests/core/test_shm_protocol.py::test_layout_total_size.
    CHECK(SHMLayout(2).total_size() == 368);
    CHECK(SHMLayout(3).total_size() == 528);
    CHECK(SHMLayout(4).total_size() == 688);
    // v0.6: the 64-bit fields are naturally aligned.
    CHECK(VERSION_OFFSET % 8 == 0);
    for (const uint32_t n : kSlotCounts) {
        const SHMLayout layout(n);
        CHECK(layout.total_size() % 8 == 0);
        for (uint32_t slot = 0; slot < n; ++slot) {
            CHECK(layout.slot_meta_offset(slot) % 8 == 0);
        }
    }
}

void test_writer_ring_fixtures() {
    for (size_t i = 0; i < kSlotCounts.size(); ++i) {
        const uint32_t n = kSlotCounts[i];
        const std::string name = "ring_n" + std::to_string(n) + ".bin";
        g_ctx = "writer " + name;
        CHECK(bytes_equal(cpp_ring(n, true), load_fixture(name.c_str())));
    }
}

void test_writer_fresh_fixture() {
    g_ctx = "writer fresh_n2.bin";
    CHECK(bytes_equal(cpp_ring(2, false), load_fixture("fresh_n2.bin")));
}

void test_writer_shutdown_fixture() {
    g_ctx = "writer shutdown_n3.bin";
    Bytes buf = cpp_ring(3, true);
    set_shutdown(buf.data(), SHMLayout(3));
    CHECK(bytes_equal(buf, load_fixture("shutdown_n3.bin")));
}

void test_metadata_formats() {
    const Bytes records = load_fixture("meta_formats.bin");
    g_ctx = "meta_formats.bin size";
    CHECK(records.size() == kMetaCases.size() * METADATA_SIZE);
    if (records.size() != kMetaCases.size() * METADATA_SIZE) {
        return;
    }
    const SHMLayout layout(2);
    const uint32_t off = layout.metadata_offset();
    for (size_t i = 0; i < kMetaCases.size(); ++i) {
        g_ctx = std::string("metadata ") + kMetaCases[i].name;
        const Metadata expected = to_metadata(kMetaCases[i]);
        const Bytes record(records.begin() + static_cast<std::ptrdiff_t>(i * METADATA_SIZE),
                           records.begin() + static_cast<std::ptrdiff_t>((i + 1) * METADATA_SIZE));

        // Write side: pack_into produces the Python record byte for byte.
        Bytes buf(layout.total_size(), 0);
        expected.pack_into(buf.data(), layout);
        const Bytes packed(buf.begin() + off, buf.begin() + off + METADATA_SIZE);
        CHECK(bytes_equal(packed, record));

        // Read side: read_from decodes the Python record into the same fields.
        Bytes scratch(layout.total_size(), 0);
        std::memcpy(scratch.data() + off, record.data(), METADATA_SIZE);
        CHECK(same_metadata(Metadata::read_from(scratch.data(), layout), expected));
    }
}

// --- Reader classification on Python-written buffers ----------------------------------------

void test_reader_ring_fixtures() {
    for (size_t i = 0; i < kSlotCounts.size(); ++i) {
        const uint32_t n = kSlotCounts[i];
        const std::string name = "ring_n" + std::to_string(n) + ".bin";
        g_ctx = "reader " + name;
        const Bytes buf = load_fixture(name.c_str());
        if (buf.empty()) {
            continue;
        }
        CHECK(read_magic(buf.data()) == PROTOCOL_MAGIC);
        CHECK(read_version(buf.data()) == kVersion);
        CHECK(read_num_slots(buf.data()) == n);
        CHECK(read_sender_pid(buf.data()) == kSenderPid);
        const SHMLayout layout(read_num_slots(buf.data()));
        CHECK(same_metadata(Metadata::read_from(buf.data(), layout), to_metadata(kMetaCases[kRingMetaCase])));

        // First contact: last_version == 0 adopts the wire version (no VersionChanged).
        const AcquireResult first = acquire_slot(buf.data(), layout, 0, 0);
        CHECK(first.state == SlotState::NewFrame);
        CHECK(first.slot == kExpectedSlot[i]);
        CHECK(first.write_idx == kWriteIdx);
        CHECK(same_slot_meta(first.slot_meta, slot_meta_for(kWriteIdx)));

        // Every slot holds the slot meta of the last frame written to it.
        for (uint32_t slot = 0; slot < n; ++slot) {
            CHECK(same_slot_meta(SlotMeta::read_from(buf.data(), layout, slot),
                                 slot_meta_for(last_write_idx_in_slot(slot, n))));
        }

        // Same version, same write_idx: nothing new.
        CHECK(acquire_slot(buf.data(), layout, kWriteIdx, kVersion).state == SlotState::NoFrame);

        // Same version, older write_idx: the frame is new.
        CHECK(acquire_slot(buf.data(), layout, kWriteIdx - 1, kVersion).state == SlotState::NewFrame);

        // A different nonzero last_version: the sender re-initialized.
        const AcquireResult changed = acquire_slot(buf.data(), layout, kWriteIdx, kVersion - 1);
        CHECK(changed.state == SlotState::VersionChanged);
        CHECK(changed.new_version == kVersion);
    }
}

void test_reader_fresh_fixture() {
    g_ctx = "reader fresh_n2.bin (write_idx == 0)";
    const Bytes buf = load_fixture("fresh_n2.bin");
    if (buf.empty()) {
        return;
    }
    const SHMLayout layout(read_num_slots(buf.data()));
    // write_idx == 0 means no frame yet, even when the caller's last_write_idx is also 0.
    CHECK(acquire_slot(buf.data(), layout, 0, 0).state == SlotState::NoFrame);
    CHECK(acquire_slot(buf.data(), layout, 0, kVersion).state == SlotState::NoFrame);
}

void test_reader_shutdown_fixture() {
    g_ctx = "reader shutdown_n3.bin";
    const Bytes buf = load_fixture("shutdown_n3.bin");
    if (buf.empty()) {
        return;
    }
    const SHMLayout layout(read_num_slots(buf.data()));
    CHECK(acquire_slot(buf.data(), layout, 0, 0).state == SlotState::Shutdown);
    // Shutdown wins over a version change: the reader must close handles first.
    CHECK(acquire_slot(buf.data(), layout, 0, kVersion - 1).state == SlotState::Shutdown);
}

// A v0.5 (cuda-link 1.x) segment keeps magic 0x43495044 at offset 0, so a v0.6 receiver
// can name the version instead of "unrelated process".
void test_v05_segment_magic() {
    g_ctx = "ring_v05_n2.bin";
    const Bytes buf = load_fixture("ring_v05_n2.bin");
    if (buf.empty()) {
        return;
    }
    CHECK(buf.size() == 305); // v0.5 total for N = 2
    CHECK(read_magic(buf.data()) == PROTOCOL_MAGIC_V05);
    CHECK(read_magic(buf.data()) != PROTOCOL_MAGIC);
}

void test_reader_slot_wraparound() {
    for (const uint32_t n : kSlotCounts) {
        g_ctx = "slot wraparound N=" + std::to_string(n);
        const SHMLayout layout(n);
        Bytes buf = cpp_ring(n, false);
        for (uint32_t w = 1; w <= 3 * n + 1; ++w) {
            publish(buf.data(), layout, w, slot_meta_for(w));
            const AcquireResult r = acquire_slot(buf.data(), layout, w - 1, kVersion);
            CHECK(r.state == SlotState::NewFrame);
            CHECK(r.slot == (w - 1) % n);
            CHECK(r.slot < n);
            CHECK(same_slot_meta(r.slot_meta, slot_meta_for(w)));
        }
    }
}

// --- Regressions recorded in the TOP sources ------------------------------------------------

// CudaLinkInTOP once called acquire_slot with SHMLayout(0). Its shutdown_offset() is byte
// SHM_HEADER_SIZE, the first byte of slot 0's mem handle, so nonzero handle bytes read as
// shutdown on every cook. The layout must come from read_num_slots() first.
void test_regression_zero_slot_layout() {
    g_ctx = "regression: SHMLayout(0) shutdown offset";
    const Bytes buf = load_fixture("ring_n3.bin");
    if (buf.empty()) {
        return;
    }
    const SHMLayout real(read_num_slots(buf.data()));
    CHECK(SHMLayout(0).shutdown_offset() == real.mem_handle_offset(0));
    CHECK(buf[SHMLayout(0).shutdown_offset()] != 0);
    CHECK(acquire_slot(buf.data(), SHMLayout(0), 0, 0).state == SlotState::Shutdown); // the bug
    CHECK(acquire_slot(buf.data(), real, 0, 0).state == SlotState::NewFrame);         // the fix
}

// A receiver that saw VERSION_CHANGED before the slot handles were rewritten opened handles
// to freed memory. Single-threaded byte check of the fix: no re-init step before
// commit_version() touches the version bytes, and only commit_version() makes the change
// visible to acquire_slot.
void test_regression_version_commits_last() {
    g_ctx = "regression: version commits last";
    const SHMLayout layout(2);
    Bytes buf = cpp_ring(2, true);

    Bytes before = buf;
    write_init_header(buf.data(), layout, 2, kSenderPid);
    CHECK(all_within(changed_offsets(before, buf), WRITE_IDX_OFFSET, WRITE_IDX_OFFSET + WRITE_IDX_SIZE));

    for (uint32_t slot = 0; slot < 2; ++slot) {
        const auto mem = mem_handle(slot, 11);
        const auto evt = event_handle(slot, 11);
        write_slot_handle(buf.data(), layout, slot, mem.data(), evt.data());
    }
    Metadata other = to_metadata(kMetaCases[0]);
    other.pack_into(buf.data(), layout);
    clear_shutdown(buf.data(), layout);

    CHECK(read_version(buf.data()) == kVersion);
    CHECK(acquire_slot(buf.data(), layout, kWriteIdx, kVersion).state != SlotState::VersionChanged);

    before = buf;
    commit_version(buf.data(), layout, kVersion + 1);
    CHECK(all_within(changed_offsets(before, buf), VERSION_OFFSET, VERSION_OFFSET + VERSION_SIZE));
    const AcquireResult r = acquire_slot(buf.data(), layout, kWriteIdx, kVersion);
    CHECK(r.state == SlotState::VersionChanged);
    CHECK(r.new_version == kVersion + 1);
}

// publish() writes only the slot meta of slot (write_idx - 1) % N, the shutdown flag and
// write_idx.
void test_publish_footprint() {
    g_ctx = "publish footprint";
    const SHMLayout layout(3);
    Bytes buf = cpp_ring(3, false);
    buf[layout.shutdown_offset()] = 1;
    const Bytes before = buf;
    publish(buf.data(), layout, kWriteIdx, slot_meta_for(kWriteIdx));
    const uint32_t meta = layout.slot_meta_offset((kWriteIdx - 1) % 3);
    for (const size_t off : changed_offsets(before, buf)) {
        const bool in_write_idx = off >= WRITE_IDX_OFFSET && off < WRITE_IDX_OFFSET + WRITE_IDX_SIZE;
        const bool in_shutdown = off == layout.shutdown_offset();
        const bool in_slot_meta = off >= meta && off < meta + SLOT_META_SIZE;
        CHECK(in_write_idx || in_shutdown || in_slot_meta);
    }
    CHECK(buf[layout.shutdown_offset()] == 0);
}

// The In TOP's frame_gap_count / producer_skip_count classify each shown frame against the previous.
void test_frame_step_classification() {
    // First frame of a connection: nothing to compare, whatever the stale producer_frame.
    CHECK(classify_frame_step(0, 0, 1, 100) == FrameStep::First);
    CHECK(classify_frame_step(0, 999, 7, 100) == FrameStep::First);
    // Steady state: write_idx +1, producer_frame +1.
    CHECK(classify_frame_step(5, 100, 6, 101) == FrameStep::Next);
    // Same producer_frame twice (two publishes in one sender frame): not a skip.
    CHECK(classify_frame_step(5, 100, 6, 100) == FrameStep::Next);
    // Ring overwrote frames before the read.
    CHECK(classify_frame_step(5, 100, 7, 102) == FrameStep::FrameGap);
    CHECK(classify_frame_step(5, 100, 9, 101) == FrameStep::FrameGap);
    // Sender skipped TD frames between two consecutive publishes.
    CHECK(classify_frame_step(5, 100, 6, 102) == FrameStep::ProducerSkip);
    // producer_frame 0 = not set (sender writes none): never a skip.
    CHECK(classify_frame_step(5, 0, 6, 50) == FrameStep::Next);
    CHECK(classify_frame_step(5, 100, 6, 0) == FrameStep::Next);
    // Sender restarted its frame count (smaller value): not a skip.
    CHECK(classify_frame_step(5, 100, 6, 3) == FrameStep::Next);
    // An odd previous producer_frame: +1 is still the next frame, not a skip.
    CHECK(classify_frame_step(5, 101, 6, 102) == FrameStep::Next);
    // write_idx wraps at 2^32 like the counter.
    CHECK(classify_frame_step(0xFFFFFFFFU, 100, 1, 101) == FrameStep::FrameGap); // step 2 across the wrap
    CHECK(classify_frame_step(0xFFFFFFFEU, 100, 0xFFFFFFFFU, 101) == FrameStep::Next);
    // A repeated write_idx (step 0) is not a gap.
    CHECK(classify_frame_step(5, 100, 5, 100) == FrameStep::Next);
    // ... nor a skip, whatever producer_frame says: a skip needs write_idx step 1.
    CHECK(classify_frame_step(5, 100, 5, 102) == FrameStep::Next);
}

// The Info CHOP value of a frame counter changes at each frame, also above 2^24.
void test_info_chop_counter() {
    g_ctx = "info_chop_counter";
    // Exact below 2^24, as the plain cast.
    CHECK(info_chop_counter(0) == 0.0f);
    CHECK(info_chop_counter(12345) == 12345.0f);
    CHECK(info_chop_counter(kInfoChopFrameMod - 1) == 16777215.0f);
    // The wrap: 2^24 is 0 again.
    CHECK(info_chop_counter(kInfoChopFrameMod) == 0.0f);
    CHECK(info_chop_counter(kInfoChopFrameMod + 1) == 1.0f);
    // Two counts in a row give two values, far above 2^24. A plain cast gives one value for
    // 2^27 and 2^27 + 1 (float32 has a step of 16 there).
    const uint64_t bases[] = {uint64_t{1} << 25, uint64_t{1} << 27, uint64_t{1} << 40, ~uint64_t{0} - 2};
    for (const uint64_t base : bases) {
        CHECK(static_cast<float>(base) == static_cast<float>(base + 1)); // the plain cast stops here
        CHECK(info_chop_counter(base) != info_chop_counter(base + 1));
    }
}

// The In TOP's Framewaitms wait: timeout of the next doorbell wait from the time left.
void test_frame_wait_slice() {
    // Budget spent (or overrun): no wait.
    CHECK(next_wait_slice_ms(0) == 0);
    CHECK(next_wait_slice_ms(-1) == 0);
    CHECK(next_wait_slice_ms(-5000) == 0);
    // Regression: a remainder under 1 ms still waits (truncation made Framewaitms=1 a no-op).
    CHECK(next_wait_slice_ms(1) == 1);
    CHECK(next_wait_slice_ms(999) == 1);
    CHECK(next_wait_slice_ms(1000) == 1);
    // Default 1 ms slice caps every wait (a lost auto-reset signal costs one slice).
    CHECK(kFrameWaitSliceMs == 1);
    CHECK(next_wait_slice_ms(1001) == 1);
    CHECK(next_wait_slice_ms(4000) == 1);
    CHECK(next_wait_slice_ms(8000) == 1);
    // Wider slice: rounds up, then caps.
    CHECK(next_wait_slice_ms(1001, 8) == 2);
    CHECK(next_wait_slice_ms(4000, 8) == 4);
    CHECK(next_wait_slice_ms(7999, 8) == 8);
    CHECK(next_wait_slice_ms(100000, 8) == 8);
    // A zero slice never waits (no busy wait of 0 ms timeouts).
    CHECK(next_wait_slice_ms(4000, 0) == 0);
}

// The doorbell event name both TOPs build (core/doorbell_name.h).
void test_doorbell_event_name() {
    g_ctx = "doorbell_name";
    CHECK(doorbell_event_name("cudalink_out") == std::wstring(L"Local\\cudalink_db_cudalink_out"));
    CHECK(doorbell_event_name("") == std::wstring(kDoorbellPrefix));
}

// Feeds `n` frames at `period` seconds from t0; returns the time of the last one.
double feed_cadence(PublishCadence& c, double t0, double period, int n) {
    double t = t0;
    for (int i = 0; i < n; ++i) {
        t = t0 + period * i;
        cadence_add(c, t, 1);
    }
    return t;
}

void test_frame_wait_cadence() {
    constexpr double k60 = 1.0 / 60.0;
    constexpr double k30 = 1.0 / 30.0;
    // Unknown cadence (no samples, or fewer than kCadenceMinSamples) always waits.
    PublishCadence empty;
    CHECK(cadence_wait_useful(empty, 100.0, 3));
    PublishCadence few;
    feed_cadence(few, 100.0, k60, 3);
    CHECK(few.samples == 2);
    CHECK(cadence_wait_useful(few, 1000.0, 3));
    // No timestamp (0) leaves the cadence unknown.
    PublishCadence nots;
    for (int i = 0; i < 10; ++i) {
        cadence_add(nots, 0.0, 1);
    }
    CHECK(nots.samples == 0 && nots.last_ts == 0.0);

    // 60 fps sender into a 60 fps receiver: the publish lands 2.7 ms after this cook.
    PublishCadence c60;
    const double last60 = feed_cadence(c60, 100.0, k60, 20);
    CHECK(c60.samples == kCadenceMinSamples);
    CHECK(c60.period_s > 0.0166 && c60.period_s < 0.0167);
    CHECK(cadence_wait_useful(c60, last60 + k60 - 0.0027, 3));
    // Next publish 5 ms away: a 3 ms budget cannot get it.
    CHECK(!cadence_wait_useful(c60, last60 + k60 - 0.005, 3));
    // Overdue publish (late sender, under two periods): wait.
    CHECK(cadence_wait_useful(c60, last60 + 1.5 * k60, 3));
    // Paused sender (newest frame older than two periods): no wait.
    CHECK(!cadence_wait_useful(c60, last60 + 2.5 * k60, 3));
    // Framewaitms 0 is handled by the caller; the guard alone still answers.
    CHECK(!cadence_wait_useful(c60, last60 + k60 - 0.0027, 0));

    // 30 fps sender into 60 fps: the repeat cook one receiver frame after a publish skips.
    PublishCadence c30;
    const double last30 = feed_cadence(c30, 100.0, k30, 20);
    CHECK(c30.period_s > 0.0333 && c30.period_s < 0.0334);
    CHECK(!cadence_wait_useful(c30, last30 + k60, 3));
    // The cook just before the next publish waits.
    CHECK(cadence_wait_useful(c30, last30 + k30 - 0.002, 3));

    // Ring overwrote frames (write_idx step 2): the period stays per publish.
    PublishCadence gap;
    feed_cadence(gap, 100.0, k60, 10);
    cadence_add(gap, gap.last_ts + 2 * k60, 2);
    CHECK(gap.period_s > 0.0166 && gap.period_s < 0.0167);

    // One pause (an outlier over 3 periods) keeps the period.
    PublishCadence pause;
    feed_cadence(pause, 100.0, k60, 10);
    cadence_add(pause, pause.last_ts + 0.2, 1);
    CHECK(pause.period_s > 0.0166 && pause.period_s < 0.0167);
    CHECK(pause.outliers == 1);
    cadence_add(pause, pause.last_ts + k60, 1);
    CHECK(pause.outliers == 0);
    // A gap of 1 s or more is never a sample.
    cadence_add(pause, pause.last_ts + 5.0, 1);
    CHECK(pause.period_s > 0.0166 && pause.period_s < 0.0167);

    // A real rate change (60 -> 10 fps): after kCadenceMaxOutliers long samples the
    // estimate starts over and then learns the new period.
    PublishCadence slow;
    double t = feed_cadence(slow, 100.0, k60, 10);
    for (uint32_t i = 0; i < kCadenceMaxOutliers; ++i) {
        t += 0.1;
        cadence_add(slow, t, 1);
    }
    CHECK(slow.samples == 0);
    for (int i = 0; i < 6; ++i) {
        t += 0.1;
        cadence_add(slow, t, 1);
    }
    CHECK(slow.samples == kCadenceMinSamples);
    CHECK(slow.period_s > 0.099 && slow.period_s < 0.101);
}

// --- Sender liveness (sender_liveness.h) -------------------------------------------------
void test_running_sender_pid() {
    g_ctx = "running_sender_pid";
    const SHMLayout layout(3);
    const Bytes live = cpp_ring(3, true);
    CHECK(running_sender_pid(live.data(), live.size()) == kSenderPid);

    Bytes closed = live;
    set_shutdown(closed.data(), layout);
    CHECK(running_sender_pid(closed.data(), closed.size()) == 0);

    Bytes other = live;
    other[MAGIC_OFFSET] ^= 0xFFU;
    CHECK(running_sender_pid(other.data(), other.size()) == 0);

    Bytes no_pid = live;
    std::memset(no_pid.data() + SENDER_PID_OFFSET, 0, SENDER_PID_SIZE);
    CHECK(running_sender_pid(no_pid.data(), no_pid.size()) == 0);

    // num_slots is untrusted: 0, above the limit, and a value that would wrap the offset.
    for (const uint32_t bad : {0U, MAX_SLOTS + 1U, 0xFFFFFFFFU}) {
        Bytes slots = live;
        std::memcpy(slots.data() + NUM_SLOTS_OFFSET, &bad, NUM_SLOTS_SIZE);
        CHECK(running_sender_pid(slots.data(), slots.size()) == 0);
    }

    // Too short for the header, and too short for the shutdown flag.
    CHECK(running_sender_pid(live.data(), SHM_HEADER_SIZE - 1) == 0);
    CHECK(running_sender_pid(live.data(), layout.shutdown_offset()) == 0);
    CHECK(running_sender_pid(live.data(), layout.shutdown_offset() + 1) == kSenderPid);
    CHECK(running_sender_pid(nullptr, 4096) == 0);
}

void test_refused_name() {
    g_ctx = "refused_name";
    // Never refused: no delay.
    RefusedName first;
    CHECK(first.may_take(false, 5));
    CHECK(!first.refused());

    // Refused, then free for the whole time.
    RefusedName r;
    CHECK(!r.may_take(true, 0));
    CHECK(r.refused());
    CHECK(!r.may_take(false, 10'000)); // the free time starts at the first free cook
    for (int64_t ms = 100; ms < kRefusedNameFreeMs; ms += 100) {
        CHECK(!r.may_take(false, 10'000 + ms));
    }
    CHECK(!r.may_take(false, 10'000 + kRefusedNameFreeMs - 1));
    CHECK(r.may_take(false, 10'000 + kRefusedNameFreeMs));
    CHECK(!r.refused());
    CHECK(r.may_take(false, 10'000 + kRefusedNameFreeMs + 1));

    // The holder closes and opens again (a size change): the time starts over.
    RefusedName gap;
    CHECK(!gap.may_take(true, 0));
    CHECK(!gap.may_take(false, 100));
    CHECK(!gap.may_take(false, 200));
    CHECK(!gap.may_take(true, 216));
    for (int64_t ms = 1'200; ms < 2'200; ms += 200) {
        CHECK(!gap.may_take(false, ms));
    }
    CHECK(gap.may_take(false, 2'200));

    // The cooks stall: the time that nobody checked counts as one step only.
    RefusedName stalled;
    CHECK(!stalled.may_take(true, 0));
    CHECK(!stalled.may_take(false, 100));
    CHECK(!stalled.may_take(false, 60'000));
    CHECK(!stalled.may_take(true, 60'016)); // it was a gap of a holder that still runs
    CHECK(stalled.refused());

    // Cooks that are always slow still get the name, after a few free checks.
    RefusedName slow;
    CHECK(!slow.may_take(true, 0));
    int64_t checks = 0;
    while (!slow.may_take(false, 5'000 * (checks + 1)) && checks < 100) {
        ++checks;
    }
    CHECK(checks == kRefusedNameFreeMs / kRefusedNameMaxStepMs);

    // A new name or an Active toggle ends the refused state.
    RefusedName toggled;
    CHECK(!toggled.may_take(true, 0));
    toggled.reset();
    CHECK(toggled.may_take(false, 1));
}

// --- Admission (sender_admission.h) ------------------------------------------------------
constexpr uint32_t kAskerPid = 100;
constexpr uint32_t kOtherPid = 200;
constexpr uint32_t kDeadPid = 300;
const char* const kHereText =
    "SharedMemory 'n' already has a sender in this process; close it or use a different Ipcmemname";
const char* const kOtherText = "SharedMemory 'n' already has a running sender (process 200); close that "
                               "sender or use a different Ipcmemname";

// The OS of one sender that asks for the name "n". 'calls' has each question and each action.
struct FakeAdmissionOs {
    std::string calls;
    int64_t now = 0;
    bool held_here = false;
    SegmentAnswer segment;
    uint32_t listed = 0;     // the holder that the sender directory names
    uint32_t claimed_by = 0; // the holder that claim() finds
    bool hold_here = true;

    AdmissionOs functions() {
        return {
            .own_pid = kAskerPid,
            .now_ms = [this] { return now; },
            .is_running = [](uint32_t pid) { return pid != kDeadPid; },
            .held_here = [this](const std::string& name) { return said("held_here ", name, held_here); },
            .segment = [this](const std::string& name) { return said("segment ", name, segment); },
            .listed_holder = [this](const std::string& name) { return said("listed ", name, listed); },
            .claim = [this](const std::string& name) { return said("claim ", name, claimed_by); },
            .hold_here = [this](const std::string& name) { return said("hold_here ", name, hold_here); },
            .release = [this] { calls += "release "; },
        };
    }

    // The calls since the last time.
    std::string take_calls() { return std::exchange(calls, {}); }

private:
    template <typename T> T said(const char* call, const std::string& name, const T& answer) {
        CHECK(name == "n");
        calls += call;
        return answer;
    }
};

bool granted(const Admission& answer) {
    return answer.state == Admission::State::Granted && answer.text.empty() && !answer.first_refusal;
}

bool refused(const Admission& answer, const std::string& text, bool first) {
    return answer.state == Admission::State::Refused && answer.text == text && answer.first_refusal == first;
}

void test_admission_order() {
    g_ctx = "admission_order";
    FakeAdmissionOs os;
    SenderAdmission admission(os.functions());
    CHECK(granted(admission.ask("n")));
    // The claim is the last step, after each check, and before the caller allocates (ADR-0019).
    CHECK(os.take_calls() == "held_here segment listed claim ");
    CHECK(granted(admission.confirm({})));
    CHECK(os.take_calls() == "hold_here ");
    admission.release();
    CHECK(os.take_calls() == "release ");

    // A conflict ends the check: no later question, and no claim.
    os.listed = kOtherPid;
    CHECK(refused(admission.ask("n"), kOtherText, true));
    CHECK(os.take_calls() == "held_here segment listed ");
    os.segment.pid = kAskerPid;
    CHECK(refused(admission.ask("n"), kHereText, false));
    CHECK(os.take_calls() == "held_here segment ");
    os.held_here = true;
    os.segment.pid = kOtherPid;
    CHECK(refused(admission.ask("n"), kHereText, false));
    CHECK(os.take_calls() == "held_here ");
}

void test_admission_segment() {
    g_ctx = "admission_segment";
    FakeAdmissionOs os;
    SenderAdmission admission(os.functions());
    os.segment.pid = kDeadPid; // its sender crashed: the name is free
    CHECK(granted(admission.ask("n")));
    os.listed = kAskerPid; // a .tox Sender of this process that allocates
    CHECK(refused(admission.ask("n"), kHereText, true));
    os.segment.pid = kOtherPid;
    CHECK(refused(admission.ask("n"), kOtherText, false));

    // A segment that may not be opened is not free.
    os.segment = {0, kAccessDeniedError};
    os.listed = 0;
    os.take_calls();
    CHECK(refused(admission.ask("n"),
                  "SharedMemory 'n' cannot be opened (Windows error 5, access denied); close its sender or "
                  "use a different Ipcmemname",
                  false));
    CHECK(os.take_calls() == "held_here segment ");
    os.segment.open_error = 8;
    CHECK(refused(admission.ask("n"),
                  "SharedMemory 'n' cannot be opened (Windows error 8); close its sender or use a different "
                  "Ipcmemname",
                  false));
}

void test_admission_wait() {
    g_ctx = "admission_wait";
    FakeAdmissionOs os;
    SenderAdmission admission(os.functions());
    os.segment.pid = kOtherPid;
    CHECK(refused(admission.ask("n"), kOtherText, true));
    CHECK(refused(admission.ask("n"), kOtherText, false));

    os.segment.pid = 0;
    os.take_calls();
    int waits = 0;
    Admission answer = admission.ask("n");
    while (answer.state == Admission::State::Waiting && waits < 100) {
        CHECK(answer.text == "'n' is free again; starting when it stays free for 1000 ms");
        CHECK(os.take_calls() == "held_here segment listed "); // a sender that waits claims nothing
        ++waits;
        os.now += 100;
        answer = admission.ask("n");
    }
    CHECK(waits == kRefusedNameFreeMs / 100);
    CHECK(granted(answer));
    admission.release();

    // The checks find the name free, but another sender claims it in that instant.
    os.claimed_by = kOtherPid;
    CHECK(refused(admission.ask("n"), kOtherText, true));
    os.claimed_by = 0;
    CHECK(admission.ask("n").state == Admission::State::Waiting); // it waits again

    admission.reset(); // a new name, or an Active toggle
    CHECK(granted(admission.ask("n")));
}

void test_admission_confirm() {
    g_ctx = "admission_confirm";
    const SHMLayout layout(2);
    Bytes found(layout.total_size());
    write_init_header(found.data(), layout, 2, kOtherPid);
    FakeAdmissionOs os;
    SenderAdmission admission(os.functions());
    CHECK(granted(admission.ask("n")));
    os.take_calls();
    // A sender that is in no list started during the allocations.
    CHECK(refused(admission.confirm(found), kOtherText, true));
    CHECK(os.take_calls().empty()); // the name in this process is not taken
    // The refusal outlives the release: the sender waits before it takes the name.
    admission.release();
    CHECK(admission.ask("n").state == Admission::State::Waiting);

    admission.reset();
    CHECK(granted(admission.ask("n")));
    set_shutdown(found.data(), layout); // it closed
    CHECK(granted(admission.confirm(found)));

    // Another Out TOP of this process was faster.
    CHECK(granted(admission.ask("n")));
    os.hold_here = false;
    CHECK(refused(admission.confirm({}), kHereText, true));
}

void test_admission_unfinished_start() {
    g_ctx = "admission_unfinished_start";
    FakeAdmissionOs os;
    SenderAdmission admission(os.functions());
    {
        const UnfinishedStart failed(&admission);
        CHECK(os.calls.empty());
    }
    CHECK(os.take_calls() == "release ");
    {
        UnfinishedStart done(&admission);
        done.commit();
        const UnfinishedStart resize(nullptr);
    }
    CHECK(os.calls.empty());
}

// --- Sender connection (sender_connection.h) ---------------------------------------------

constexpr uint32_t kOwnPid = 77;

// One receiver and the segment it reads, with an OS that the test controls.
struct Receiver {
    explicit Receiver(uint32_t num_slots = 2) : segment(cpp_ring(num_slots, false)), layout(num_slots) {}
    Receiver(const Receiver&) = delete; // the functions of 'connection' hold 'this'
    Receiver& operator=(const Receiver&) = delete;

    Attached attach() { return connection.attach(segment.data(), segment.size()); }
    bool connected() { return attach().state == Attached::State::Connected; }

    // Publishes at the time 'now', as the sender does.
    void publish_frame(uint32_t write_idx, uint64_t producer_frame = 0) {
        SlotMeta meta;
        meta.host_timestamp = now;
        meta.producer_frame = producer_frame;
        publish(segment.data(), SHMLayout(read_num_slots(segment.data())), write_idx, meta);
    }

    // The sender starts again on the segment.
    void restart_sender(uint32_t pid = kSenderPid) {
        const uint64_t next = read_version(segment.data()) + 1;
        write_init_header(segment.data(), layout, layout.num_slots(), pid);
        clear_shutdown(segment.data(), layout);
        commit_version(segment.data(), layout, next);
    }

    // One cook of a receiver that can always open the handles and show the frame.
    Look cook(int wait_ms = 0) {
        Look look = connection.look(wait_ms);
        if (look.open_handles) {
            connection.handles_opened(look);
        }
        if (look.state == Look::State::Frame) {
            step = connection.shown(look);
        }
        return look;
    }

    Bytes segment;
    SHMLayout layout;
    double now = 1000.0;
    bool has_exited = false;
    uint32_t watched = 0;
    int waits = 0;
    std::function<void()> on_watch; // runs before the process is opened
    std::function<bool(uint32_t ms)> on_wait = [this](uint32_t ms) {
        now += ms / 1000.0;
        return true;
    };
    FrameStep step = FrameStep::First;

    SenderConnection connection{SenderOs{
        kOwnPid,
        [this](uint32_t pid) {
            if (const auto act = std::exchange(on_watch, nullptr)) {
                act();
            }
            watched = pid;
        },
        [this] { return has_exited && watched != 0; },
        [this](uint32_t ms) {
            ++waits;
            return on_wait(ms);
        },
        [this] { return now; },
    }};
};

void test_connection_attach() {
    g_ctx = "connection: attach";
    Receiver r;
    CHECK(!r.connection.attached());
    CHECK(r.connected());
    CHECK(r.connection.attached());
    CHECK(r.connection.version() == kVersion);
    CHECK(r.connection.layout().num_slots() == 2);
    CHECK(r.watched == kSenderPid);
    r.connection.detach();
    CHECK(!r.connection.attached());
    CHECK(r.connection.version() == 0);
    CHECK(r.connection.layout().num_slots() == 0);
    CHECK(r.watched == 0);

    const auto attach_changed = [](uint32_t offset, uint32_t value) {
        Receiver other;
        std::memcpy(other.segment.data() + offset, &value, sizeof(value));
        const Attached attached = other.attach();
        CHECK(!other.connection.attached());
        CHECK(other.watched == 0);
        return attached;
    };
    Attached attached = attach_changed(MAGIC_OFFSET, PROTOCOL_MAGIC_V05);
    CHECK(attached.state == Attached::State::Foreign);
    CHECK(attached.error.find("v0.5") != std::string::npos);
    attached = attach_changed(MAGIC_OFFSET, 1);
    CHECK(attached.state == Attached::State::Foreign);
    CHECK(attached.error.find("unrelated process") != std::string::npos);
    // More slots than the segment has room for, and values that would wrap the offsets.
    for (const uint32_t bad : {0U, 3U, 65U, 0xFFFFFFFFU}) {
        attached = attach_changed(NUM_SLOTS_OFFSET, bad);
        CHECK(attached.state == Attached::State::Waiting);
        CHECK(attached.error.find("num_slots") != std::string::npos);
    }

    // The limit of the protocol holds also for a segment that has the room.
    Receiver most(MAX_SLOTS);
    CHECK(most.connected());
    Receiver more(MAX_SLOTS + 1);
    attached = more.attach();
    CHECK(attached.state == Attached::State::Waiting);
    CHECK(attached.error.find("invalid num_slots") != std::string::npos);

    // The first sender still writes its header: nothing to report.
    Receiver fresh;
    std::memset(fresh.segment.data() + VERSION_OFFSET, 0, VERSION_SIZE);
    attached = fresh.attach();
    CHECK(attached.state == Attached::State::Waiting);
    CHECK(attached.error.empty());
    CHECK(!fresh.connection.attached());

    // The segment of a dead sender, which another receiver holds open.
    Receiver dead;
    dead.has_exited = true;
    attached = dead.attach();
    CHECK(attached.state == Attached::State::Waiting);
    CHECK(attached.error.empty());
    CHECK(!dead.connection.attached());
    CHECK(dead.watched == 0);
}

void test_connection_shows_each_frame_once() {
    g_ctx = "connection: frames";
    Receiver r(3);
    CHECK(r.connected());
    // Regression: with a layout of 0 slots this read a handle byte as the shutdown flag.
    Look look = r.cook();
    CHECK(look.state == Look::State::Nothing);
    CHECK(!look.open_handles); // the handles are opened with the first frame

    r.publish_frame(1, 10);
    look = r.connection.look(0);
    CHECK(look.state == Look::State::Frame);
    CHECK(look.slot == 0);
    CHECK(look.meta.producer_frame == 10);
    CHECK(look.open_handles);
    CHECK(r.connection.metadata().data_size == to_metadata(kMetaCases[kRingMetaCase]).data_size);
    CHECK(r.connection.sender_pid() == kSenderPid);
    r.connection.handles_opened(look);
    CHECK(r.connection.write_idx() == 0); // opened, not shown
    CHECK(r.connection.shown(look) == FrameStep::First);
    CHECK(r.connection.write_idx() == 1);
    CHECK(r.cook().state == Look::State::Nothing);

    r.publish_frame(2, 11);
    look = r.cook();
    CHECK(look.state == Look::State::Frame);
    CHECK(look.slot == 1);
    CHECK(!look.open_handles); // still open
    CHECK(r.step == FrameStep::Next);
    r.publish_frame(5, 14);
    CHECK(r.cook().slot == 1);
    CHECK(r.step == FrameStep::FrameGap);
    r.publish_frame(6, 16);
    CHECK(r.cook().slot == 2);
    CHECK(r.step == FrameStep::ProducerSkip);
}

void test_connection_restart() {
    g_ctx = "connection: restart";
    Receiver r;
    CHECK(r.connected());
    r.publish_frame(1, 10);
    CHECK(r.cook().state == Look::State::Frame);

    r.restart_sender(kSenderPid + 1);
    r.publish_frame(1, 90); // the write_idx that was shown last
    Look look = r.cook();
    CHECK(look.seen == SlotState::VersionChanged);
    CHECK(look.state == Look::State::Nothing); // the frame comes at the next cook
    CHECK(look.open_handles);
    CHECK(r.connection.version() == kVersion + 1);
    CHECK(r.connection.write_idx() == 0);
    CHECK(r.watched == kSenderPid + 1);
    look = r.cook();
    CHECK(look.state == Look::State::Frame);
    CHECK(!look.open_handles);
    CHECK(r.step == FrameStep::First);

    // The sender starts again before the first frame of the connection.
    Receiver early;
    CHECK(early.connected());
    early.restart_sender();
    CHECK(early.cook().seen == SlotState::VersionChanged);
}

// A sender closes and starts again with another slot count, all between two cooks. The old place
// of the shutdown flag then holds a handle byte (more slots) or the flag of the close (fewer
// slots), so this reads as a close. The next cook connects and shows the frame: none is lost.
void test_connection_restart_with_other_slots() {
    for (const auto& [before, after] : {std::pair{2U, 3U}, std::pair{3U, 2U}}) {
        g_ctx = "connection: restart from " + std::to_string(before) + " to " + std::to_string(after);
        Receiver r(before);
        r.segment.resize(4096); // a mapping has whole pages
        CHECK(r.connected());
        r.publish_frame(1);
        CHECK(r.cook().state == Look::State::Frame);

        set_shutdown(r.segment.data(), r.layout);
        write_session(r.segment, SHMLayout(after), kVersion + 1, 5);
        r.publish_frame(1);
        CHECK(r.cook().state == Look::State::Closed);
        r.connection.detach();

        CHECK(r.connected());
        CHECK(r.connection.layout().num_slots() == after);
        const Look look = r.cook();
        CHECK(look.state == Look::State::Frame);
        CHECK(look.open_handles);
    }

    // After a crash the old place holds no flag, so the restart shows as one.
    g_ctx = "connection: restart from 3 to 2 after a crash";
    Receiver r(3);
    r.segment.resize(4096);
    CHECK(r.connected());
    write_session(r.segment, SHMLayout(2), kVersion + 1, 5);
    CHECK(r.cook().seen == SlotState::VersionChanged);
    CHECK(r.connection.layout().num_slots() == 2);
    r.publish_frame(3);
    CHECK(r.cook().slot == 0); // with the layout of 3 slots: 2
}

void test_connection_handles_that_do_not_open() {
    g_ctx = "connection: handles do not open";
    Receiver r;
    CHECK(r.connected());
    r.publish_frame(1);
    for (int cook = 0; cook < 3; ++cook) {
        const Look look = r.connection.look(0); // and no handles_opened()
        CHECK(look.state == Look::State::Frame);
        CHECK(look.open_handles);
    }
    // Also after a restart, where the first look has no frame.
    r.restart_sender();
    CHECK(r.connection.look(0).open_handles);
    CHECK(!r.connection.look(0).open_handles); // no frame, nothing to open them for
    r.publish_frame(1);
    CHECK(r.connection.look(0).open_handles);
}

void test_connection_end_of_the_sender() {
    g_ctx = "connection: end of the sender";
    // A clean close, seen at a cook.
    Receiver closed;
    CHECK(closed.connected());
    set_shutdown(closed.segment.data(), closed.layout);
    closed.has_exited = true;
    CHECK(closed.cook().state == Look::State::Closed);

    // A crash with nothing new.
    Receiver crashed;
    CHECK(crashed.connected());
    CHECK(crashed.cook().state == Look::State::Nothing);
    crashed.has_exited = true;
    CHECK(crashed.cook().state == Look::State::Crashed);

    // The last frame of a crashed sender is still shown.
    Receiver last;
    CHECK(last.connected());
    last.publish_frame(1);
    CHECK(last.cook().state == Look::State::Frame);
    last.publish_frame(2);
    last.has_exited = true;
    CHECK(last.cook().state == Look::State::Frame);
    CHECK(last.cook().state == Look::State::Crashed);

    // A frame that no cook can show comes again, and does not hide the crash.
    Receiver stuck;
    CHECK(stuck.connected());
    stuck.publish_frame(1);
    Look look = stuck.connection.look(0);
    stuck.connection.handles_opened(look);
    look = stuck.connection.look(0);
    CHECK(look.state == Look::State::Frame);
    CHECK(!look.open_handles);
    stuck.publish_frame(2); // a newer one gets its own try
    stuck.has_exited = true;
    CHECK(stuck.connection.look(0).state == Look::State::Frame);
    CHECK(stuck.connection.look(0).state == Look::State::Crashed);

    // The cook that opens the handles is a try too.
    Receiver opened;
    CHECK(opened.connected());
    opened.publish_frame(1);
    opened.connection.handles_opened(opened.connection.look(0));
    opened.has_exited = true;
    CHECK(opened.connection.look(0).state == Look::State::Crashed);
}

// The sender writes for the last time between the read and the check of its process.
void test_connection_last_read() {
    g_ctx = "connection: last read";
    const auto look_after = [](const std::function<void(Receiver&)>& act) {
        Receiver r;
        CHECK(r.connected());
        r.on_wait = [&r, &act](uint32_t) {
            act(r);
            r.has_exited = true;
            return false; // the wait ends without a second read
        };
        return r.connection.look(3);
    };
    CHECK(look_after([](Receiver& r) { r.publish_frame(1); }).seen == SlotState::NewFrame);
    CHECK(look_after([](Receiver& r) { set_shutdown(r.segment.data(), r.layout); }).state ==
          Look::State::Closed);
    CHECK(look_after([](Receiver& r) { r.restart_sender(); }).seen == SlotState::VersionChanged);
    CHECK(look_after([](Receiver&) {}).state == Look::State::Crashed);
}

// The same, between the read and the opening of the handles.
void test_connection_end_while_it_opens() {
    g_ctx = "connection: end while it opens";
    const auto look_with = [](const std::function<void(Receiver&)>& act) {
        Receiver r;
        CHECK(r.connected());
        r.publish_frame(1);
        r.on_watch = [&r, &act] {
            act(r);
            r.has_exited = true;
        };
        Look look = r.connection.look(0);
        CHECK(!look.open_handles);
        return look;
    };
    CHECK(look_with([](Receiver&) {}).state == Look::State::Crashed);
    CHECK(look_with([](Receiver& r) { set_shutdown(r.segment.data(), r.layout); }).state ==
          Look::State::Closed);
    // A new sender: the next cook connects to it.
    CHECK(look_with([](Receiver& r) { r.restart_sender(); }).state == Look::State::Nothing);
}

void test_connection_refuses_a_header() {
    g_ctx = "connection: refused header";
    Receiver own;
    CHECK(own.connected());
    own.restart_sender(kOwnPid);
    Look look = own.cook();
    CHECK(look.state == Look::State::Refused);
    CHECK(look.error == kSameProcessMessage);
    CHECK(look.seen == SlotState::VersionChanged); // the old handles must be closed
    CHECK(own.watched == 0);
    own.has_exited = true; // of the sender that was here before
    CHECK(own.cook().state == Look::State::Nothing);

    const auto refused = [](const Metadata& metadata) {
        Receiver r;
        CHECK(r.connected());
        metadata.pack_into(r.segment.data(), r.layout);
        r.publish_frame(1);
        Look look = r.cook();
        CHECK(look.state == Look::State::Refused);
        CHECK(!look.open_handles);
        return look.error;
    };
    Metadata metadata = to_metadata(kMetaCases[kRingMetaCase]);
    metadata.data_size += 1;
    CHECK(refused(metadata).find("data_size mismatch") != std::string::npos);
    metadata.width = 0;
    CHECK(refused(metadata).find("invalid metadata") != std::string::npos);

    Receiver slots;
    CHECK(slots.connected());
    slots.publish_frame(1);
    const uint32_t bad = 3; // the segment has room for 2
    std::memcpy(slots.segment.data() + NUM_SLOTS_OFFSET, &bad, sizeof(bad));
    look = slots.cook();
    CHECK(look.state == Look::State::Refused);
    CHECK(look.error.find("larger than the mapped") != std::string::npos);
}

void test_connection_frame_wait() {
    g_ctx = "connection: frame wait";
    Receiver r;
    CHECK(r.connected());
    // No frame: the whole budget, in slices of 1 ms.
    Look look = r.cook(3);
    CHECK(look.state == Look::State::Nothing);
    CHECK(!look.rescued && !look.wait_skipped);
    CHECK(r.waits == 3 || r.waits == 4); // 4: the rest of the last slice, from rounding
    // No wait at 0, and none for a frame that is there already.
    r.waits = 0;
    CHECK(r.cook(0).state == Look::State::Nothing);
    r.publish_frame(1);
    CHECK(!r.cook(3).rescued);
    CHECK(r.waits == 0);

    // An old signal does not end the wait; the frame does.
    r.on_wait = [&r](uint32_t) {
        if (r.waits == 2) {
            r.publish_frame(2);
        }
        return true;
    };
    look = r.cook(3);
    CHECK(look.state == Look::State::Frame);
    CHECK(look.rescued);
    CHECK(r.waits == 2);

    // No doorbell: one question, no loop.
    r.waits = 0;
    r.on_wait = [](uint32_t) { return false; };
    CHECK(r.cook(3).state == Look::State::Nothing);
    CHECK(r.waits == 1);

    // A sender with a period of 33 ms: no frame can come in the 3 ms after the last one.
    for (uint32_t frame = 3; frame < 10; ++frame) {
        r.now += 0.033;
        r.publish_frame(frame);
        CHECK(r.cook().state == Look::State::Frame);
    }
    r.waits = 0;
    look = r.cook(3);
    CHECK(look.wait_skipped);
    CHECK(r.waits == 0);
    r.now += 0.032; // the next frame is due
    CHECK(!r.cook(3).wait_skipped);
    CHECK(r.waits == 1);
    // A new sender has a pace of its own.
    r.restart_sender();
    CHECK(r.cook().open_handles);
    r.publish_frame(1);
    CHECK(r.cook().state == Look::State::Frame);
    CHECK(!r.cook(3).wait_skipped);
}

// --- What a TOP tells its user (node_status.h) --------------------------------------------
const char* const kLatched = "fatal CUDA error latched: ";
const char* const kRecover = " -- recreate this node or restart TouchDesigner to recover";

void test_node_status_of_a_cook() {
    NodeStatus node("Idle");
    node.start("", false, "a note");
    CHECK(node.status == "Idle");
    CHECK(node.init_note() == "a note");
    CHECK(node.begin_cook());

    node.warning = "one";
    node.add_warning("two");
    CHECK(node.warning == "one; two");
    node.error = "bad size";
    node.status = "64x32";
    node.error_read(7); // TouchDesigner shows it for one cook only
    CHECK(node.error.empty());
    CHECK(node.last_error() == "bad size");
    CHECK(node.last_error_frame() == 7);

    node.error = "nobody read this";
    CHECK(node.begin_cook());
    CHECK(node.error.empty());
    CHECK(node.warning.empty());
    CHECK(node.status == "64x32");
    CHECK(node.last_error() == "bad size");

    node.add_warning("alone");
    CHECK(node.warning == "alone");
    node.set_last_error("the sender crashed", 9);
    CHECK(node.error.empty());
    CHECK(node.last_error() == "the sender crashed");
    CHECK(node.last_error_frame() == 9);
}

// The cause must stay the same whether TouchDesigner reads the error after each cook or not.
void test_node_status_after_a_fatal_error() {
    for (const bool read : {true, false}) {
        NodeStatus node("Idle");
        node.start("", false, "");
        node.set_last_error("an older error", 1);
        CHECK(node.begin_cook());
        node.error = "copy failed";
        node.fatal = true;
        for (int cook = 0; cook < 3; ++cook) {
            if (read) {
                node.error_read(2);
            }
            node.warning = "of the last cook";
            CHECK(!node.begin_cook());
            CHECK(node.error == std::string(kLatched) + "copy failed" + kRecover);
            CHECK(node.status == "Stopped: fatal CUDA error");
            CHECK(node.warning.empty());
        }
    }

    // The constructor of the TOP failed, and another text came before the first cook.
    NodeStatus broken("Idle");
    broken.start("no CUDA device", true, "");
    CHECK(broken.error == "no CUDA device");
    broken.error = "something else";
    CHECK(!broken.begin_cook());
    CHECK(broken.error == std::string(kLatched) + "no CUDA device" + kRecover);

    NodeStatus silent("Idle");
    silent.fatal = true;
    for (int cook = 0; cook < 2; ++cook) {
        CHECK(!silent.begin_cook());
        CHECK(silent.error == std::string(kLatched) + "unknown error" + kRecover);
    }
}

// --- Retired rings (retire_queue.h) ------------------------------------------------------

void test_retire_queue() {
    g_ctx = "retire_queue";
    using Rings = std::vector<int>;
    constexpr int64_t kGrace = kIpcCloseGracePeriodMs;

    RetireQueue<int> q;
    CHECK(q.empty());
    CHECK(q.wait_ms(1'000) == 0);
    CHECK(q.take_due(1'000).empty());

    // Two teardowns inside one grace period: each ring has its own time, the oldest is first.
    q.add(1, 1'000);
    q.add(2, 1'040);
    CHECK(!q.empty());
    CHECK(q.take_due(1'000 + kGrace - 1).empty());
    CHECK(q.wait_ms(1'000) == kGrace + 40); // until the last one is due
    CHECK(q.take_due(1'000 + kGrace) == Rings{1});
    CHECK(q.take_due(1'000 + kGrace).empty()); // each ring comes out once
    CHECK(!q.empty());
    CHECK(q.wait_ms(1'000 + kGrace) == 40);
    CHECK(q.take_due(1'040 + kGrace) == Rings{2});
    CHECK(q.empty());

    // After a stall of the cooks, all of them come out in one call.
    q.add(3, 2'000);
    q.add(4, 2'050);
    CHECK(q.wait_ms(9'000) == 0); // not negative
    CHECK((q.take_due(9'000) == Rings{3, 4}));
    CHECK(q.empty());

    // The queue takes a ring that can only be moved.
    RetireQueue<std::unique_ptr<int>> owned;
    owned.add(std::make_unique<int>(5), 0);
    const std::vector<std::unique_ptr<int>> due = owned.take_due(kGrace);
    CHECK(due.size() == 1 && *due.front() == 5);
}

#ifdef _WIN32
void test_sender_names() {
    g_ctx = "sender_names";
    using cudalink::common::process_is_running;
    using cudalink::common::SenderNameClaim;

    CHECK(process_is_running(GetCurrentProcessId()));
    CHECK(!process_is_running(0));
    CHECK(!process_is_running(0xFFFFFFF0U)); // no process has this id
    CHECK(process_is_running(4));            // System: exists, and may refuse the query

    // A process that exited, while a handle keeps its id in use. 259 is STILL_ACTIVE, the
    // exit code that GetExitCodeProcess() gives for a process that runs.
    for (std::wstring cmd : {L"cmd.exe /c exit 0", L"cmd.exe /c exit 259"}) {
        STARTUPINFOW si{};
        si.cb = sizeof(si);
        PROCESS_INFORMATION pi{};
        const BOOL started = CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW,
                                            nullptr, nullptr, &si, &pi);
        CHECK(started);
        if (started) {
            WaitForSingleObject(pi.hProcess, INFINITE);
            CHECK(!process_is_running(pi.dwProcessId));
            CloseHandle(pi.hThread);
            CloseHandle(pi.hProcess);
        }
    }

    CHECK(!SenderNameClaim::is_held("a"));
    {
        SenderNameClaim one;
        SenderNameClaim two;
        CHECK(one.take("a"));
        CHECK(SenderNameClaim::is_held("a"));
        CHECK(!two.take("a")); // held by 'one'
        two.release();         // an empty claim releases nothing
        CHECK(SenderNameClaim::is_held("a"));
        CHECK(two.take("b"));
        CHECK(one.take("c")); // a new name gives up the old one
        CHECK(!SenderNameClaim::is_held("a"));
        CHECK(two.take("a"));
        CHECK(!SenderNameClaim::is_held("b"));
    }
    CHECK(!SenderNameClaim::is_held("a"));
    CHECK(!SenderNameClaim::is_held("c"));
}
#endif

// --- Sender directory (sender_directory.h, sender_directory_win.h) ------------------------
// The records of gen_golden_shm.py (DIRECTORY_RECORDS).
const std::array<std::pair<uint32_t, SenderRecord>, 3> kDirectoryRecords{{
    {0, {0x0A0B0C0DU, SenderKind::Python, 0x0102030405060708ULL, "cudalink_ipc_Python>>TD", "python.exe"}},
    {1, {4242, SenderKind::Tox, 5000, "K\xC3\xA4mera \xE5\xB7\xA6", "TouchDesigner.exe"}},
    {3, {0xFFFFFFFCU, SenderKind::Cpp, 1, std::string(127, 'n'), std::string(63, 'p')}},
}};

bool same_record(const std::optional<SenderRecord>& a, const SenderRecord& b) {
    return a && a->pid == b.pid && a->kind == b.kind && a->claimed_at == b.claimed_at && a->name == b.name &&
           a->program == b.program;
}

Bytes new_directory() {
    Bytes buf(DIRECTORY_TOTAL_SIZE, 0);
    CHECK(init_directory(buf.data()));
    return buf;
}

// A judge for which every process runs and no segment is live, 100 s after the start.
SenderJudge test_judge() {
    return {1, 100000, [](uint32_t) { return true; }, [](const std::string&, uint32_t) { return false; }};
}

void test_directory_fixture() {
    g_ctx = "directory_fixture";
    const Bytes fixture = load_fixture("sender_directory.bin");
    Bytes buf = new_directory();
    for (const auto& [index, record] : kDirectoryRecords) {
        write_sender_record(buf.data(), index, record);
    }
    CHECK(bytes_equal(buf, fixture));
    if (fixture.size() != DIRECTORY_TOTAL_SIZE) return;
    CHECK(directory_is_ours(fixture.data()));
    for (const auto& [index, record] : kDirectoryRecords) {
        CHECK(same_record(read_sender_record(fixture.data(), index), record));
    }
    CHECK(!read_sender_record(fixture.data(), 2));

    for (const auto& [index, record] : kDirectoryRecords) {
        clear_sender_record(buf.data(), index);
    }
    CHECK(buf == new_directory()); // no byte is left behind
}

void test_directory_bad_records() {
    g_ctx = "directory_bad_records";
    // A mapping with another layout is not used, and not changed.
    for (const uint32_t at : {0U, 4U, 8U, 12U}) {
        Bytes other = new_directory();
        other[at] ^= 0xFFU;
        const Bytes before = other;
        CHECK(!directory_is_ours(other.data()));
        CHECK(!init_directory(other.data()));
        CHECK(other == before);
    }

    const SenderRecord good{77, SenderKind::Tox, 5, "name", "program"};
    const size_t at = DIRECTORY_HEADER_SIZE + DIRECTORY_RECORD_SIZE; // record 1
    struct Bad {
        const char* what;
        uint32_t offset;
        std::string bytes;
    };
    const std::array<Bad, 7> bads{{
        {"no pid", DIRECTORY_PID_OFFSET, std::string(4, '\0')},
        {"kind 0", DIRECTORY_KIND_OFFSET, std::string(4, '\0')},
        {"kind 4", DIRECTORY_KIND_OFFSET, std::string("\x04\0\0\0", 4)},
        {"empty name", DIRECTORY_NAME_OFFSET, std::string(1, '\0')},
        {"name without end", DIRECTORY_NAME_OFFSET, std::string(DIRECTORY_NAME_SIZE, 'x')},
        {"name not UTF-8", DIRECTORY_NAME_OFFSET, "\xFF"},
        {"name with a cut character", DIRECTORY_NAME_OFFSET, std::string("ab\xC3\0", 4)},
    }};
    for (const Bad& bad : bads) {
        g_ctx = std::string("directory_bad_records ") + bad.what;
        Bytes buf = new_directory();
        write_sender_record(buf.data(), 1, good);
        CHECK(same_record(read_sender_record(buf.data(), 1), good));
        std::memcpy(buf.data() + at + bad.offset, bad.bytes.data(), bad.bytes.size());
        CHECK(!read_sender_record(buf.data(), 1));
        CHECK(directory_holder(buf.data(), "name", test_judge()) == 0);
    }

    g_ctx = "directory_bad_program"; // a bad program name does not hide the sender
    Bytes buf = new_directory();
    write_sender_record(buf.data(), 1, good);
    std::memset(buf.data() + at + DIRECTORY_PROGRAM_OFFSET, 'x', DIRECTORY_PROGRAM_SIZE);
    const std::optional<SenderRecord> record = read_sender_record(buf.data(), 1);
    CHECK(record && record->name == "name" && record->program.empty());
}

void test_directory_text() {
    g_ctx = "directory_text";
    using detail::is_utf8;
    for (const char* text : {"", "abc", "\xC2\x80", "\xE0\xA0\x80", "\xED\x9F\xBF", "\xEF\xBF\xBF",
                             "\xF0\x90\x80\x80", "\xF4\x8F\xBF\xBF"}) {
        CHECK(is_utf8(text));
    }
    // A lone tail, overlong forms, a surrogate, above U+10FFFF, a cut character, a bad tail.
    for (const char* text : {"\x80", "\xC1\xBF", "\xE0\x9F\xBF", "\xED\xA0\x80", "\xF0\x8F\xBF\xBF",
                             "\xF4\x90\x80\x80", "\xF5\x80\x80\x80", "a\xE5\xB7", "\xE5\xB7z", "\xE5z\xB7"}) {
        CHECK(!is_utf8(text));
    }
    CHECK(fit_text("abc", 4) == "abc");
    CHECK(fit_text("abcd", 4) == "abc");
    CHECK(fit_text("ab\xC3\xA4", 4) == "ab"); // not half a character
    CHECK(fit_text("a\xC3\xA4z", 4) == "a\xC3\xA4");

    CHECK(fits_directory(std::string(127, 'n')));
    CHECK(!fits_directory(std::string(128, 'n')));
    CHECK(!fits_directory(""));
    CHECK(!fits_directory("\xFF"));
}

void test_directory_holder() {
    constexpr uint32_t kOther = 77;
    struct Case {
        const char* what;
        SenderRecord record;
        bool running;
        bool live;
        uint32_t holder;
    };
    const uint64_t now = test_judge().now_ms;
    const uint32_t own = test_judge().own_pid;
    const std::array<Case, 11> cases{{
        {"claimed now", {kOther, SenderKind::Cpp, now, "a", "p"}, true, false, kOther},
        {"claim ahead of the clock", {kOther, SenderKind::Cpp, now + 16, "a", "p"}, true, false, kOther},
        {"last fresh ms", {kOther, SenderKind::Cpp, now - kClaimFreshMs + 1, "a", "p"}, true, false, kOther},
        {"stale claim", {kOther, SenderKind::Cpp, now - kClaimFreshMs, "a", "p"}, true, false, 0},
        {"stale claim far ahead", {kOther, SenderKind::Cpp, now + kClaimFreshMs, "a", "p"}, true, false, 0},
        {"old and live", {kOther, SenderKind::Python, 0, "a", "p"}, true, true, kOther},
        {"ended process", {kOther, SenderKind::Python, now, "a", "p"}, false, true, 0},
        {"another name", {kOther, SenderKind::Python, now, "b", "p"}, true, true, 0},
        {"an Out TOP of this process", {own, SenderKind::Cpp, now, "a", "p"}, true, true, 0},
        {"a .tox Sender of this process", {own, SenderKind::Tox, now, "a", "p"}, true, true, own},
        {"a Python sender of this process", {own, SenderKind::Python, now, "a", "p"}, true, true, own},
    }};
    for (const Case& c : cases) {
        g_ctx = std::string("directory_holder ") + c.what;
        Bytes buf = new_directory();
        write_sender_record(buf.data(), DIRECTORY_MAX_RECORDS - 1, c.record);
        SenderJudge judge = test_judge();
        judge.is_running = [&](uint32_t pid) { return c.running && pid == c.record.pid; };
        judge.is_live = [&](const std::string& name, uint32_t pid) {
            return c.live && name == c.record.name && pid == c.record.pid;
        };
        CHECK(directory_holder(buf.data(), "a", judge) == c.holder);
    }
}

void test_directory_place() {
    g_ctx = "directory_place";
    SenderJudge judge = test_judge();
    Bytes buf = new_directory();
    CHECK(directory_place(buf.data(), "a", judge) == 0U);
    write_sender_record(buf.data(), 0, {77, SenderKind::Cpp, judge.now_ms, "x", "p"});
    CHECK(directory_place(buf.data(), "a", judge) == 1U);
    write_sender_record(buf.data(), 5, {77, SenderKind::Cpp, 0, "a", "p"});
    CHECK(directory_place(buf.data(), "a", judge) == 5U); // the old record of the name

    for (uint32_t i = 0; i < DIRECTORY_MAX_RECORDS; ++i) {
        write_sender_record(buf.data(), i,
                            {100 + i, SenderKind::Cpp, judge.now_ms, "n" + std::to_string(i), ""});
    }
    CHECK(!directory_place(buf.data(), "a", judge)); // full
    judge.is_running = [](uint32_t pid) { return pid != 140; };
    CHECK(directory_place(buf.data(), "a", judge) == 40U); // the record of an ended process

    // A new claim of this process is later than the one it replaces; that of another is not.
    write_sender_record(buf.data(), 0, {judge.own_pid, SenderKind::Cpp, judge.now_ms, "a", ""});
    CHECK(next_claim_time(buf.data(), 0, judge) == judge.now_ms + 1);
    CHECK(next_claim_time(buf.data(), 1, judge) == judge.now_ms);
    clear_sender_record(buf.data(), 0);
    CHECK(next_claim_time(buf.data(), 0, judge) == judge.now_ms);
}

#ifdef _WIN32
using cudalink::common::DirectoryClaim;
using cudalink::common::SenderDirectory;
using cudalink::common::directory_name_holder;
using cudalink::common::list_senders;

// A directory of its own for one test.
void private_directory(const char* test) {
    g_ctx = test;
    const std::string name = "cudalink_topcore_tests_" + std::to_string(GetCurrentProcessId()) + "_" + test;
    cudalink::common::sender_directory_name() = std::wstring(name.begin(), name.end());
}

// A segment with the header, metadata and state of a sender. Open while this object exists.
class TestSegment {
public:
    TestSegment(const std::string& name, uint32_t pid, uint32_t size = SHMLayout(2).total_size())
        : myMapping(CreateFileMappingA(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, size, name.c_str())),
          view(static_cast<uint8_t*>(MapViewOfFile(myMapping, FILE_MAP_ALL_ACCESS, 0, 0, 0))) {
        const SHMLayout layout(2);
        write_init_header(view, layout, 2, pid);
        Metadata{640, 360, 4, FORMAT_KIND_UNSIGNED, 8, 0, 640 * 360 * 4}.pack_into(view, layout);
    }
    ~TestSegment() {
        UnmapViewOfFile(view);
        CloseHandle(myMapping);
    }
    TestSegment(const TestSegment&) = delete;
    TestSegment& operator=(const TestSegment&) = delete;

private:
    HANDLE myMapping;

public:
    uint8_t* view;
};

void test_directory_claim_and_list() {
    private_directory("claim_and_list");
    const uint32_t own = GetCurrentProcessId();
    CHECK(list_senders().empty());
    CHECK(directory_name_holder("a") == 0);

    const std::string first = "cudalink_topcore_seg_b_" + std::to_string(own);
    const std::string second = "cudalink_topcore_seg_a_" + std::to_string(own);
    DirectoryClaim one;
    CHECK(one.take(first) == 0);
    CHECK(one.listed());
    CHECK(list_senders().empty()); // claimed, but no segment yet

    {
        const TestSegment segmentOne(first, own);
        const TestSegment segmentTwo(second, own);
        DirectoryClaim two;
        CHECK(two.take(second) == 0);
        const auto senders = list_senders();
        CHECK(senders.size() == 2);
        if (senders.size() == 2) {
            CHECK(senders[0].name == second && senders[1].name == first); // sorted
            CHECK(senders[0].pid == own && senders[0].width == 640 && senders[0].height == 360);
            CHECK(senders[0].program.find("topcore_tests") == 0);
        }
        set_shutdown(segmentOne.view, SHMLayout(2));
        CHECK(list_senders().size() == 1);
        two.release();
        CHECK(!two.listed());
        CHECK(list_senders().empty());
        two.release(); // again: nothing happens
    }

    // The segment names another process than the record.
    const TestSegment stranger(first, own + 4);
    CHECK(list_senders().empty());
}

void test_directory_same_process() {
    private_directory("same_process");
    const uint32_t own = GetCurrentProcessId();
    const SenderDirectory directory(SenderDirectory::Access::Write);
    CHECK(init_directory(directory.buf()));
    // A .tox Sender of this process that allocates now.
    write_sender_record(directory.buf(), 3, {own, SenderKind::Tox, GetTickCount64(), "a", "p"});
    DirectoryClaim claim;
    CHECK(directory_name_holder("a") == own);
    CHECK(claim.take("a") == own);
    CHECK(!claim.listed());
    CHECK(read_sender_record(directory.buf(), 3)->kind == SenderKind::Tox); // not touched
    clear_sender_record(directory.buf(), 3);
    CHECK(claim.take("a") == 0);
    CHECK(claim.listed());

    // Another Out TOP takes the record over; the older claim must not remove the new one.
    DirectoryClaim newer;
    CHECK(newer.take("a") == 0);
    claim.release();
    CHECK(read_sender_record(directory.buf(), 0).has_value());
    newer.release();
    CHECK(!read_sender_record(directory.buf(), 0));
}

void test_directory_unusable() {
    private_directory("unusable");
    DirectoryClaim claim;
    CHECK(claim.take(std::string(128, 'n')) == 0); // no place for the name: starts unlisted
    CHECK(!claim.listed());
    {
        const SenderDirectory directory(SenderDirectory::Access::Write);
        CHECK(init_directory(directory.buf()));
        for (uint32_t i = 0; i < DIRECTORY_MAX_RECORDS; ++i) {
            write_sender_record(
                directory.buf(), i,
                {GetCurrentProcessId(), SenderKind::Tox, GetTickCount64(), "n" + std::to_string(i), ""});
        }
        CHECK(claim.take("a") == 0);
        CHECK(!claim.listed()); // full
        directory.buf()[0] ^= 0xFFU;
        CHECK(claim.take("n1") == 0);
        CHECK(!claim.listed()); // another layout
        CHECK(directory_name_holder("n1") == 0);
        CHECK(list_senders().empty());
    }

    private_directory("unusable_small");
    HANDLE small = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, 4096,
                                      cudalink::common::sender_directory_name().c_str());
    CHECK(claim.take("a") == 0);
    CHECK(!claim.listed());
    CHECK(list_senders().empty());
    CloseHandle(small);
}

// The Windows half of the admission: two senders of this process and one name.
void test_admission_on_windows() {
    private_directory("admission");
    const uint32_t own = GetCurrentProcessId();
    const std::string name = "cudalink_topcore_admission_" + std::to_string(own);
    const auto clock = [] { return int64_t{0}; };
    using cudalink::common::SenderNameClaim;
    const auto listed = [] {
        const SenderDirectory directory(SenderDirectory::Access::Write);
        return read_sender_record(directory.buf(), 0).has_value();
    };
    SenderAdmission first(cudalink::common::admission_os(clock));
    CHECK(granted(first.ask(name)));
    CHECK(listed());
    CHECK(granted(first.confirm({})));
    CHECK(SenderNameClaim::is_held(name));

    SenderAdmission second(cudalink::common::admission_os(clock));
    CHECK(second.ask(name).state == Admission::State::Refused);
    second.release(); // it has nothing to give back
    CHECK(listed());
    CHECK(SenderNameClaim::is_held(name));
    first.release();
    CHECK(!listed());
    CHECK(!SenderNameClaim::is_held(name));
    CHECK(second.ask(name).state == Admission::State::Waiting);

    // The segment: none, one of a sender of this process, one of a sender that crashed.
    CHECK(cudalink::common::look_at_segment(name).pid == 0);
    CHECK(!cudalink::common::look_at_segment(name).open_error);
    {
        const TestSegment segment(name, own);
        CHECK(cudalink::common::look_at_segment(name).pid == own);
        CHECK(first.ask(name).state == Admission::State::Refused);
        first.reset();
    }
    const TestSegment crashed(name, 0xFFFFFFF0U);
    CHECK(granted(first.ask(name)));
}

void test_directory_mutex() {
    private_directory("mutex");
    const std::string name = "cudalink_topcore_seg_m_" + std::to_string(GetCurrentProcessId());
    const TestSegment segment(name, GetCurrentProcessId());
    DirectoryClaim held;
    CHECK(held.take(name) == 0);
    const std::wstring mutexName = cudalink::common::sender_directory_name() + L"_mutex";
    HANDLE mutex = CreateMutexW(nullptr, FALSE, mutexName.c_str());

    // A thread that ends with the mutex leaves it abandoned, as a killed process does.
    std::thread([&] { WaitForSingleObject(mutex, 5000); }).join();
    DirectoryClaim after;
    CHECK(after.take("after") == 0);
    CHECK(after.listed());

    // Busy: nobody waits long, the list still works, and a sender starts unlisted.
    HANDLE taken = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    HANDLE done = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    std::thread holder([&] {
        WaitForSingleObject(mutex, 5000);
        SetEvent(taken);
        WaitForSingleObject(done, INFINITE);
        ReleaseMutex(mutex);
    });
    WaitForSingleObject(taken, 10000);
    CHECK(list_senders().size() == 1);
    const ULONGLONG start = GetTickCount64();
    CHECK(directory_name_holder(name) == 0);
    CHECK(GetTickCount64() - start < 50); // no wait
    DirectoryClaim busy;
    CHECK(busy.take("busy") == 0);
    CHECK(!busy.listed());
    CHECK(GetTickCount64() - start >= 80); // waited about kDirectoryWriteWaitMs
    SetEvent(done);
    holder.join();
    CloseHandle(taken);
    CloseHandle(done);
    CloseHandle(mutex);
}
#endif

// --- Common page resolver (common_page.h) ------------------------------------------------
// Expected sizes are the Phase 0 probe values TD itself returned (2026-11-18): the Out TOP's
// suggested desc for a 1280x1280 input, and the In TOP's 127x127 placeholder base.
void test_common_resolve_size() {
    g_ctx = "common_resolve_size";
    const Size2 in1280{1280, 1280};
    const Size2 box{640, 360};
    const Size2 sugg{640, 360};
    CHECK((resolve_size(ResMode::Eighth, in1280, box, sugg) == Size2{160, 160}));
    CHECK((resolve_size(ResMode::Quarter, in1280, box, sugg) == Size2{320, 320}));
    CHECK((resolve_size(ResMode::Half, in1280, box, sugg) == Size2{640, 640}));
    CHECK((resolve_size(ResMode::X2, in1280, box, sugg) == Size2{2560, 2560}));
    CHECK((resolve_size(ResMode::Fit, in1280, box, sugg) == Size2{360, 360}));
    CHECK((resolve_size(ResMode::Limit, in1280, box, sugg) == Size2{360, 360}));
    CHECK((resolve_size(ResMode::Custom, in1280, box, sugg) == Size2{640, 360}));
    CHECK((resolve_size(ResMode::ParPanel, in1280, box, Size2{1280, 720}) == Size2{1280, 720}));
    CHECK((resolve_size(ResMode::UseInput, in1280, box, sugg) == in1280));
    // In TOP placeholder base 127: relative modes floor.
    const Size2 b127{127, 127};
    CHECK((resolve_size(ResMode::Eighth, b127, box, sugg) == Size2{15, 15}));
    CHECK((resolve_size(ResMode::Half, b127, box, sugg) == Size2{63, 63}));
    CHECK((resolve_size(ResMode::X2, b127, box, sugg) == Size2{254, 254}));
    CHECK((resolve_size(ResMode::Limit, b127, box, sugg) == Size2{127, 127})); // already fits
    // Non-square base keeps its aspect; never below 1x1.
    CHECK((resolve_size(ResMode::Fit, Size2{1920, 1080}, Size2{640, 640}, sugg) == Size2{640, 360}));
    CHECK((resolve_size(ResMode::Eighth, Size2{4, 4}, box, sugg) == Size2{1, 1}));
    // Menu names.
    CHECK(parse_res_mode("2x") == ResMode::X2);
    CHECK(parse_res_mode("parpanel") == ResMode::ParPanel);
    CHECK(parse_res_mode("bogus") == ResMode::UseInput);
    CHECK(parse_res_mode(nullptr) == ResMode::UseInput);
    CHECK(parse_aspect_mode("custom") == AspectMode::Custom);
    CHECK(parse_aspect_mode("useinput") == AspectMode::UseInput);
    CHECK(parse_aspect_mode("resolution") == AspectMode::Resolution);
    const Aspect2 a = resolve_aspect(AspectMode::Resolution, Size2{640, 360}, Aspect2{1, 1}, Aspect2{16, 9});
    CHECK(a.x == 640.0f && a.y == 360.0f);
    CHECK(resolve_aspect(AspectMode::Custom, Size2{640, 360}, Aspect2{1, 1}, Aspect2{16, 9}).x == 16.0f);
    CHECK(resolve_aspect(AspectMode::UseInput, Size2{640, 360}, Aspect2{1280, 1280}, Aspect2{16, 9}).y ==
          1280.0f);
}

// --- Pixel codec (pixel_codec.h) ---------------------------------------------------------
void test_half_float_bits() {
    g_ctx = "half_float_bits";
    CHECK(float_to_half_bits(0.0f) == 0x0000);
    CHECK(float_to_half_bits(-0.0f) == 0x8000);
    CHECK(float_to_half_bits(1.0f) == 0x3C00);
    CHECK(float_to_half_bits(-2.0f) == 0xC000);
    CHECK(float_to_half_bits(0.5f) == 0x3800);
    CHECK(float_to_half_bits(65504.0f) == 0x7BFF);              // max half
    CHECK(float_to_half_bits(65520.0f) == 0x7C00);              // rounds to inf
    CHECK(float_to_half_bits(6.103515625e-05f) == 0x0400);      // min normal
    CHECK(float_to_half_bits(5.9604645e-08f) == 0x0001);        // min subnormal
    CHECK(float_to_half_bits(1.0f + 1.0f / 2048.0f) == 0x3C00); // tie -> even
    CHECK(float_to_half_bits(1.0f + 3.0f / 2048.0f) == 0x3C02); // tie -> even (up)
    // Every finite half survives half -> float -> half.
    int bad = 0;
    for (uint32_t h = 0; h < 0x10000U; ++h) {
        if ((h & 0x7C00U) == 0x7C00U) continue; // inf / nan
        if (float_to_half_bits(half_bits_to_float(static_cast<uint16_t>(h))) != h) ++bad;
    }
    CHECK(bad == 0);
}

void test_pixel_codec_roundtrip() {
    g_ctx = "pixel_codec_roundtrip";
    struct Fmt {
        uint8_t kind, bits;
        uint16_t flags;
        uint32_t comps;
        float tol;
    };
    const Fmt fmts[] = {
        {FORMAT_KIND_UNSIGNED, 8, FLAGS_BGRA, 4, 0.5f / 255.0f},
        {FORMAT_KIND_UNSIGNED, 8, 0, 4, 0.5f / 255.0f},
        {FORMAT_KIND_UNSIGNED, 8, 0, 1, 0.5f / 255.0f},
        {FORMAT_KIND_UNSIGNED, 16, 0, 4, 0.5f / 65535.0f},
        {FORMAT_KIND_FLOAT, 16, 0, 4, 1e-3f},
        {FORMAT_KIND_FLOAT, 32, 0, 4, 0.0f},
        {FORMAT_KIND_FLOAT, 32, 0, 2, 0.0f},
        {FORMAT_KIND_FLOAT, 32, FLAGS_MONO_ALPHA, 2, 0.0f},
    };
    const Float4 v{0.25f, 0.5f, 0.75f, 0.125f};
    for (const Fmt& f : fmts) {
        const PixelCodec c = make_codec(f.kind, f.bits, f.flags, f.comps);
        g_ctx = "pixel_codec_roundtrip bits=" + std::to_string(f.bits) + " comps=" + std::to_string(f.comps) +
                " flags=" + std::to_string(f.flags);
        CHECK(c.valid);
        CHECK(c.bytes_per_texel() == f.comps * (f.bits / 8U));
        uint8_t buf[16] = {};
        encode_texel(buf, c, v);
        const Float4 o = decode_texel(buf, c);
        auto near = [&](float a, float b) { return std::fabs(a - b) <= f.tol + 1e-7f; };
        CHECK(near(o.r, v.r));
        if (f.comps == 4) {
            CHECK(near(o.g, v.g) && near(o.b, v.b) && near(o.a, v.a));
        } else if (f.comps == 2 && (f.flags & FLAGS_MONO_ALPHA)) {
            CHECK(near(o.g, v.r) && near(o.b, v.r) && near(o.a, v.a));
        } else if (f.comps == 2) {
            CHECK(near(o.g, v.g) && o.b == 0.0f && o.a == 1.0f);
        } else {
            CHECK(near(o.g, v.r) && near(o.b, v.r) && o.a == 1.0f);
        }
    }
}

void test_source_bits() {
    g_ctx = "source_bits";
    auto bits = [](uint8_t kind, uint8_t bits_per_comp, uint16_t flags) {
        Metadata m;
        m.format_kind = kind;
        m.bits_per_comp = bits_per_comp;
        m.flags = flags;
        return m.source_bits();
    };
    CHECK(bits(FORMAT_KIND_FLOAT, 32, FLAGS_FLOAT16_SOURCE) == 16);
    CHECK(bits(FORMAT_KIND_FLOAT, 32, FLAGS_FLOAT16_SOURCE | FLAGS_MONO_ALPHA) == 16);
    CHECK(bits(FORMAT_KIND_FLOAT, 32, FLAGS_MONO_ALPHA) == 32);
    // The flag means nothing on a stream whose data is not float32.
    CHECK(bits(FORMAT_KIND_FLOAT, 16, FLAGS_FLOAT16_SOURCE) == 16);
    CHECK(bits(FORMAT_KIND_UNSIGNED, 32, FLAGS_FLOAT16_SOURCE) == 32);
    CHECK(bits(FORMAT_KIND_UNSIGNED, 8, FLAGS_FLOAT16_SOURCE) == 8);
    // The size of the frame data does not follow the flag.
    Metadata m;
    m.width = 4;
    m.height = 2;
    m.num_comps = 4;
    m.format_kind = FORMAT_KIND_FLOAT;
    m.bits_per_comp = 32;
    m.flags = FLAGS_FLOAT16_SOURCE;
    CHECK(m.expected_size() == 4U * 2U * 4U * 4U);
}

// A float16 value that went over the wire as float32 comes back with the same bits.
void test_float16_through_float32_is_lossless() {
    g_ctx = "float16_through_float32";
    uint32_t wrong = 0;
    for (uint32_t h = 0; h <= 0xFFFFU; ++h) {
        const float f = half_bits_to_float(static_cast<uint16_t>(h));
        if (std::isnan(f)) continue; // a NaN stays a NaN; its payload does not matter
        wrong += float_to_half_bits(f) != h ? 1U : 0U;
    }
    CHECK(wrong == 0);
}

void test_pixel_codec_rules() {
    g_ctx = "pixel_codec_rules";
    // BGRA8 byte order on the wire: B, G, R, A.
    const PixelCodec bgra = make_codec(FORMAT_KIND_UNSIGNED, 8, FLAGS_BGRA, 4);
    uint8_t px[4] = {};
    encode_texel(px, bgra, Float4{1.0f, 0.5f, 0.0f, 1.0f});
    CHECK(px[0] == 0 && px[1] == 128 && px[2] == 255 && px[3] == 255);
    // Fixed formats saturate and map NaN to 0; floats pass through.
    const PixelCodec r8 = make_codec(FORMAT_KIND_UNSIGNED, 8, 0, 1);
    encode_texel(px, r8, Float4{2.0f, 0, 0, 1});
    CHECK(px[0] == 255);
    encode_texel(px, r8, Float4{-1.0f, 0, 0, 1});
    CHECK(px[0] == 0);
    encode_texel(px, r8, Float4{std::nanf(""), 0, 0, 1});
    CHECK(px[0] == 0);
    const PixelCodec f32 = make_codec(FORMAT_KIND_FLOAT, 32, 0, 1);
    uint8_t fb[4] = {};
    encode_texel(fb, f32, Float4{2.5f, 0, 0, 1});
    CHECK(decode_texel(fb, f32).r == 2.5f);
    // Alpha-only 1-comp formats carry alpha, not red (TD's A8..A32), and decode to (0,0,0,a).
    PixelCodec a8 = make_codec(FORMAT_KIND_UNSIGNED, 8, 0, 1);
    a8.alpha_only = true;
    encode_texel(px, a8, Float4{0.0f, 0.0f, 0.0f, 1.0f});
    CHECK(px[0] == 255);
    const Float4 da = decode_texel(px, a8);
    CHECK(da.r == 0.0f && da.g == 0.0f && da.b == 0.0f && da.a == 1.0f);
    // Invalid tuples.
    CHECK(!make_codec(FORMAT_KIND_FLOAT, 16, FLAGS_BFLOAT16, 4).valid);
    CHECK(!make_codec(FORMAT_KIND_UNSIGNED, 32, 0, 4).valid);
    CHECK(!make_codec(FORMAT_KIND_FLOAT, 32, 0, 3).valid);
    CHECK(!make_codec(FORMAT_KIND_FLOAT, 32, FLAGS_BGRA, 4).valid);
    CHECK(!make_codec(FORMAT_KIND_SIGNED, 8, 0, 4).valid);
    CHECK(same_codec(make_codec(FORMAT_KIND_UNSIGNED, 8, FLAGS_BGRA, 4), bgra));
    CHECK(!same_codec(make_codec(FORMAT_KIND_UNSIGNED, 8, 0, 4), bgra));
}

} // namespace

int main(int argc, char** argv) {
#ifdef CUDALINK_FIXTURE_DIR
    g_fixture_dir = CUDALINK_FIXTURE_DIR;
#endif
    if (argc > 1) {
        g_fixture_dir = argv[1];
    }
    if (g_fixture_dir.empty()) {
        std::fprintf(stderr, "usage: topcore_tests <fixture_dir>\n");
        return 2;
    }

    test_layout_sizes();
    test_writer_ring_fixtures();
    test_writer_fresh_fixture();
    test_writer_shutdown_fixture();
    test_metadata_formats();
    test_reader_ring_fixtures();
    test_reader_fresh_fixture();
    test_reader_shutdown_fixture();
    test_v05_segment_magic();
    test_reader_slot_wraparound();
    test_regression_zero_slot_layout();
    test_regression_version_commits_last();
    test_publish_footprint();
    test_frame_step_classification();
    test_info_chop_counter();
    test_frame_wait_slice();
    test_frame_wait_cadence();
    test_doorbell_event_name();
    test_running_sender_pid();
    test_refused_name();
    test_admission_order();
    test_admission_segment();
    test_admission_wait();
    test_admission_confirm();
    test_admission_unfinished_start();
    test_connection_attach();
    test_connection_shows_each_frame_once();
    test_connection_restart();
    test_connection_restart_with_other_slots();
    test_connection_handles_that_do_not_open();
    test_connection_end_of_the_sender();
    test_connection_last_read();
    test_connection_end_while_it_opens();
    test_connection_refuses_a_header();
    test_connection_frame_wait();
    test_node_status_of_a_cook();
    test_node_status_after_a_fatal_error();
    test_retire_queue();
    test_directory_fixture();
    test_directory_bad_records();
    test_directory_text();
    test_directory_holder();
    test_directory_place();
#ifdef _WIN32
    test_sender_names();
    test_directory_claim_and_list();
    test_directory_same_process();
    test_directory_unusable();
    test_admission_on_windows();
    test_directory_mutex();
#endif
    test_common_resolve_size();
    test_half_float_bits();
    test_pixel_codec_roundtrip();
    test_pixel_codec_rules();
    test_source_bits();
    test_float16_through_float32_is_lossless();

    std::printf("topcore_tests: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
