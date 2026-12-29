// in_top_tests -- the real CudaLinkInTOP class without TouchDesigner: a sender that crashes.
//
// The "sender" is a child process that only waits, and this test writes the segment in its
// name. So a test can end the sender at any point, and hold the segment open afterwards as a
// second receiver does. The IPC handles in the segment are zeros, except in the tests whose
// child allocates the slots. A frame is copied only after Node::give_array().
//
// Needs a CUDA device with IPC events: ctest marks the test skipped (exit 77) without one.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <utility>

#include "CudaLinkInTOP.h"
#include "clock.h"
#include "doorbell_name.h"
#include "ring_writer.h"
#include "td_fakes.h"

#undef OpenProcess
#undef cudaStreamWaitEvent

namespace {
std::function<void()> g_before_open; // runs once, just before the next OpenProcess call
bool g_fatal_wait = false;
} // namespace

HANDLE win_hooks::open_process(DWORD access, BOOL inherit, DWORD pid) {
    if (const auto act = std::exchange(g_before_open, nullptr)) {
        act();
    }
    return OpenProcess(access, inherit, pid);
}

cudaError_t win_hooks::stream_wait_event(cudaStream_t stream, cudaEvent_t event, unsigned int flags) {
    // The status alone: the CUDA context of this process stays good.
    return g_fatal_wait ? cudaErrorIllegalAddress : cudaStreamWaitEvent(stream, event, flags);
}

using cudalink::core::SHMLayout;
using namespace td_fakes;

namespace {

const char* const kIdle = "--idle"; // the child: wait until the parent ends it
const char* const kSend = "--send"; // the child: start on the segment of this name, then wait

// The parent ends the child; the limit is for a parent that died.
constexpr DWORD kChildLimitMs = 60000;

// A process that stands for the sender.
class Sender {
public:
    explicit Sender(const std::string& arguments = kIdle) {
        char exe[MAX_PATH] = {};
        GetModuleFileNameA(nullptr, exe, MAX_PATH);
        std::string command = "\"" + std::string(exe) + "\" " + arguments;
        STARTUPINFOA startup{};
        startup.cb = sizeof(startup);
        CHECK(CreateProcessA(nullptr, command.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr,
                             nullptr, &startup, &myInfo));
    }
    ~Sender() {
        end();
        CloseHandle(myInfo.hThread);
        CloseHandle(myInfo.hProcess);
    }
    Sender(const Sender&) = delete;
    Sender& operator=(const Sender&) = delete;

    uint32_t pid() const { return myInfo.dwProcessId; }

    void end() const {
        TerminateProcess(myInfo.hProcess, 1);
        WaitForSingleObject(myInfo.hProcess, 5000);
    }

private:
    PROCESS_INFORMATION myInfo{};
};

// A sender starts on the segment, as CudaLinkOutTOP::reallocate() does. Its handles must be
// there already.
void start_session(uint8_t* view, const SHMLayout& layout, uint32_t pid) {
    cudalink::core::write_init_header(view, layout, layout.num_slots(), pid);
    cudalink::core::Metadata metadata;
    metadata.width = kWidth;
    metadata.height = kHeight;
    metadata.num_comps = 4;
    metadata.format_kind = cudalink::core::FORMAT_KIND_UNSIGNED;
    metadata.bits_per_comp = 8;
    metadata.data_size = kWidth * kHeight * 4;
    metadata.pack_into(view, layout);
    cudalink::core::clear_shutdown(view, layout);
    cudalink::core::commit_version(view, layout, cudalink::core::read_version(view) + 1);
}

// The segment. This test holds it open, so it outlives each sender.
class Segment {
public:
    explicit Segment(const std::string& name) {
        myMapping = CreateFileMappingA(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, layout.total_size(),
                                       name.c_str());
        view = static_cast<uint8_t*>(MapViewOfFile(myMapping, FILE_MAP_ALL_ACCESS, 0, 0, 0));
    }
    ~Segment() {
        UnmapViewOfFile(view);
        CloseHandle(myMapping);
    }
    Segment(const Segment&) = delete;
    Segment& operator=(const Segment&) = delete;

    void start(uint32_t pid) const { start_session(view, layout, pid); }

    // True when a sender has started on the segment. Waits for it, at most 20 s.
    bool wait_for_start() const {
        for (int i = 0; i < 2000 && cudalink::core::read_version(view) == 0; ++i) {
            Sleep(10);
        }
        return cudalink::core::read_version(view) != 0;
    }

    void announce_frame(uint32_t write_idx = 1) const {
        std::memcpy(view + cudalink::core::WRITE_IDX_OFFSET, &write_idx, sizeof(write_idx));
    }

    SHMLayout layout{2};
    uint8_t* view = nullptr;

private:
    HANDLE myMapping = nullptr;
};

// One In TOP node.
class Node {
public:
    explicit Node(const std::string& name) : inputs(nullptr) {
        inputs.name = name;
        myTop = std::make_unique<CudaLinkInTOP>(nullptr, &context);
    }

    // Cooks once and returns the error that TD would show; empty when there is none.
    std::string cook() {
        myTop->execute(&myOutput, &inputs, nullptr);
        FakeString error;
        myTop->getErrorString(&error, nullptr);
        return error.text;
    }

    std::string warning() const {
        FakeString warning;
        myTop->getWarningString(&warning, nullptr);
        return warning.text;
    }

    // Pixel Format of the Common page: the menu name and the format that TD makes of it.
    void pick_format(const char* menu_name, TD::OP_PixelFormat format) {
        inputs.format = menu_name;
        myOutput.suggested = format;
    }
    TD::OP_PixelFormat asked_format() const { return myOutput.asked; }

    // Without it each cook ends at createCUDAArray().
    void give_array() { myOutput.give_array(); }

    std::string status() { return info(1); }
    std::string last_error() { return info(2); }
    TD::TOP_CPlusPlusBase& top() { return *myTop; }

    // The value of an Info CHOP channel; -1 when no channel has this name.
    float channel(const char* name) {
        for (int32_t i = 0; i < myTop->getNumInfoCHOPChans(nullptr); ++i) {
            FakeString chanName;
            TD::OP_InfoCHOPChan chan{};
            chan.name = &chanName;
            myTop->getInfoCHOPChan(i, &chan, nullptr);
            if (chanName.text == name) {
                return chan.value;
            }
        }
        return -1.0f;
    }

    // The entries of the Sender menu, value and label, as TouchDesigner asks for them.
    std::vector<std::pair<std::string, std::string>> menu() {
        class Info : public TD::OP_BuildDynamicMenuInfo {
        public:
            virtual ~Info() = default;
            bool addMenuEntry(const char* value, const char* label) override {
                entries.emplace_back(value, label);
                return true;
            }
            std::vector<std::pair<std::string, std::string>> entries;
        } info;
        info.name = "Sender";
        myTop->buildDynamicMenu(&inputs, &info, nullptr);
        return info.entries;
    }

    FakeContext context;
    FakeInputs inputs;

private:
    std::string info(int32_t row) {
        FakeString key;
        FakeString value;
        TD::OP_String* values[2] = {&key, &value};
        TD::OP_InfoDATEntries entries{};
        entries.values = values;
        myTop->getInfoDATEntries(row, 2, &entries, nullptr);
        return value.text;
    }

    FakeOutput myOutput;
    std::unique_ptr<CudaLinkInTOP> myTop;
};

std::string begin(const char* test) {
    g_ctx = test;
    return "cudalink_in_top_tests_" + std::to_string(GetCurrentProcessId()) + "_" + test;
}

const char* const kWaiting = "Waiting for producer";
const char* const kExited = "Producer exited";
const char* const kCrash = "without a clean close";

void test_a_crash_ends_the_connection() {
    const std::string name = begin("crash");
    const Segment segment(name);
    Node node(name);
    // Twice: after the crash of the first sender the node connects to the next one.
    for (int session = 0; session < 2; ++session) {
        const Sender sender;
        segment.start(sender.pid());
        CHECK(node.cook().empty());
        CHECK(node.cook().empty());
        CHECK(node.status() == kWaiting); // connected, no frame yet

        sender.end();
        CHECK(node.cook().empty());
        CHECK(node.status() == kExited);
        CHECK(contains(node.last_error(), kCrash));
        // The segment is still there, with a dead sender: not a reason to connect again.
        for (int cook = 0; cook < 3; ++cook) {
            CHECK(node.cook().empty());
            CHECK(node.status() == kWaiting);
        }
        CHECK(contains(node.last_error(), kCrash));
    }
}

void test_a_clean_close_is_not_a_crash() {
    const std::string name = begin("clean_close");
    const Segment segment(name);
    const Sender sender;
    segment.start(sender.pid());
    Node node(name);
    CHECK(node.cook().empty());

    cudalink::core::set_shutdown(segment.view, segment.layout);
    sender.end();
    CHECK(node.cook().empty());
    CHECK(node.status() == kExited);
    CHECK(node.last_error().empty());
}

void test_a_dead_sender_is_not_connected() {
    const std::string name = begin("dead_at_connect");
    const Segment segment(name);
    const Sender sender;
    segment.start(sender.pid());
    segment.announce_frame();
    sender.end();

    Node node(name);
    for (int cook = 0; cook < 3; ++cook) {
        CHECK(node.cook().empty()); // without the check: a CUDA error from the dead handles
        CHECK(node.status() == kWaiting);
    }
    CHECK(node.last_error().empty());
}

void test_a_restarted_sender_is_the_one_that_counts() {
    const std::string name = begin("restart");
    const Segment segment(name);
    const Sender first;
    segment.start(first.pid());
    segment.announce_frame();
    Node node(name);
    CHECK(contains(node.cook(), "cudaIpcOpen")); // the handles are zeros

    // The restart comes between two cooks, so the node sees only the new version.
    const Sender second;
    first.end();
    segment.start(second.pid());
    CHECK(contains(node.cook(), "cudaIpcOpen"));
    segment.announce_frame();
    CHECK(contains(node.cook(), "cudaIpcOpen")); // not "exited": the second sender runs

    // This crash leaves a frame that the node never got, so no cook is a no-frame cook.
    second.end();
    CHECK(node.cook().empty());
    CHECK(node.status() == kExited);
    CHECK(contains(node.last_error(), kCrash));
}

void test_a_restart_before_the_first_frame() {
    const std::string name = begin("restart_no_frame");
    const Segment segment(name);
    const Sender first;
    segment.start(first.pid());
    Node node(name);
    CHECK(node.cook().empty());

    const Sender second;
    first.end();
    segment.start(second.pid());
    CHECK(contains(node.cook(), "cudaIpcOpen")); // the new version, not "exited"
    CHECK(!contains(node.last_error(), kCrash));

    second.end();
    CHECK(node.cook().empty());
    CHECK(node.status() == kExited);
    CHECK(contains(node.last_error(), kCrash));
}

void test_a_clean_close_while_the_node_connects() {
    const std::string name = begin("close_at_open");
    const Segment segment(name);
    Sender sender;
    segment.start(sender.pid());
    Node node(name);
    CHECK(node.cook().empty());

    segment.announce_frame();
    g_before_open = [&] {
        cudalink::core::set_shutdown(segment.view, segment.layout);
        sender.end();
    };
    CHECK(node.cook().empty());
    CHECK(!g_before_open);
    CHECK(node.status() == kExited);
    CHECK(node.last_error().empty());
}

void test_a_restart_while_the_node_connects() {
    const std::string name = begin("restart_at_open");
    const Segment segment(name);
    Sender first;
    const Sender second;
    segment.start(first.pid());
    Node node(name);
    CHECK(node.cook().empty());

    segment.announce_frame();
    g_before_open = [&] {
        first.end();
        segment.start(second.pid());
    };
    CHECK(node.cook().empty());
    CHECK(!g_before_open);
    CHECK(node.last_error().empty());
    CHECK(contains(node.cook(), "cudaIpcOpen")); // the handles of the second sender
}

void test_a_sender_in_this_process_after_another_one() {
    const std::string name = begin("same_process");
    const Segment segment(name);
    Sender first;
    segment.start(first.pid());
    Node node(name);
    CHECK(node.cook().empty());

    first.end();
    segment.start(GetCurrentProcessId());
    const char* const kSameProcess = "same process";
    CHECK(contains(node.cook(), kSameProcess));
    CHECK(node.cook().empty()); // no frame yet
    CHECK(node.status() != kExited);
    CHECK(!contains(node.last_error(), kCrash));
    segment.announce_frame();
    CHECK(contains(node.cook(), kSameProcess));
}

void test_a_header_without_a_version() {
    const std::string name = begin("no_version");
    const Segment segment(name);
    const Sender first;
    cudalink::core::write_init_header(segment.view, segment.layout, segment.layout.num_slots(), first.pid());
    Node node(name);
    CHECK(node.cook().empty());
    CHECK(node.status() == kWaiting);

    // The first sender ended before its session was complete: the node was never connected to it.
    const Sender second;
    first.end();
    segment.start(second.pid());
    CHECK(node.cook().empty());
    CHECK(node.last_error().empty());
}

void test_a_frame_that_cannot_be_shown() {
    const std::string name = begin("not_shown");
    const Segment segment(name);
    const Sender sender(std::string(kSend) + " " + name);
    CHECK(segment.wait_for_start());
    Node node(name);
    segment.announce_frame(1);
    // The frame stays pending, so no cook is a no-frame cook.
    const char* const kNoArray = "createCUDAArray failed";
    CHECK(contains(node.cook(), kNoArray));
    CHECK(contains(node.cook(), kNoArray));

    segment.announce_frame(2); // a last frame gets its own try
    sender.end();
    CHECK(contains(node.cook(), kNoArray));
    CHECK(node.cook().empty());
    CHECK(node.status() == kExited);
    CHECK(contains(node.last_error(), kCrash));
}

// Publishes a frame as a sender does, with its slot meta.
void publish_frame(const Segment& segment, uint32_t write_idx, uint64_t producer_frame,
                   uint32_t stream_id = 0) {
    cudalink::core::SlotMeta meta;
    meta.host_timestamp = cudalink::common::now_seconds();
    meta.producer_frame = producer_frame;
    meta.stream_id = stream_id;
    cudalink::core::publish(segment.view, segment.layout, write_idx, meta);
}

void test_a_shown_frame_moves_the_cursor() {
    const std::string name = begin("shown");
    const Segment segment(name);
    const Sender sender(std::string(kSend) + " " + name);
    CHECK(segment.wait_for_start());
    Node node(name);
    node.give_array();
    publish_frame(segment, 1, 100);
    CHECK(node.cook().empty());
    CHECK(node.channel("frames") == 1);
    CHECK(node.channel("write_idx") == 1);
    CHECK(node.channel("read_slot") == 0);
    CHECK(node.channel("num_slots") == 2);
    CHECK(node.channel("producer_frame") == 100);
    CHECK(node.status() == "64x32");

    CHECK(node.cook().empty()); // the same frame is not copied again
    CHECK(node.channel("frames") == 1);

    publish_frame(segment, 2, 101);
    CHECK(node.cook().empty());
    CHECK(node.channel("frames") == 2);
    CHECK(node.channel("read_slot") == 1);
    CHECK(node.channel("frame_gap_count") == 0);
    CHECK(node.channel("producer_skip_count") == 0);
    publish_frame(segment, 4, 103); // 3 was overwritten before this cook
    CHECK(node.cook().empty());
    CHECK(node.channel("frame_gap_count") == 1);
    publish_frame(segment, 5, 106); // the sender skipped two of its frames
    CHECK(node.cook().empty());
    CHECK(node.channel("producer_skip_count") == 1);
    CHECK(node.channel("frames") == 4);

    // Another channel order goes through the kernel of the Common page.
    CHECK(node.channel("converted") == 0);
    node.pick_format("bgra8fixed", TD::OP_PixelFormat::BGRA8Fixed);
    publish_frame(segment, 6, 107);
    CHECK(node.cook().empty());
    CHECK(node.channel("frames") == 5);
    CHECK(node.channel("converted") == 1);
    CHECK(node.status() == "64x32 (converted)");

    // A restart: write_idx begins at 0 again. The handles stay the same in this test.
    segment.start(sender.pid());
    CHECK(node.cook().empty()); // opens the handles, shows nothing
    CHECK(node.channel("write_idx") == 0);
    CHECK(node.channel("frames") == 5);
    publish_frame(segment, 6, 200); // the write_idx that was shown last
    CHECK(node.cook().empty());
    CHECK(node.channel("frames") == 6);
    CHECK(node.channel("frame_gap_count") == 1); // the first frame after a restart is no gap
    CHECK(node.channel("producer_skip_count") == 1);

    sender.end();
    CHECK(node.cook().empty());
    CHECK(node.status() == kExited);
    CHECK(contains(node.last_error(), kCrash));
    CHECK(node.channel("write_idx") == 0);
    CHECK(node.channel("num_slots") == 0);
    CHECK(node.channel("producer_frame") == 200); // this frame is still on the output
}

void test_a_fatal_error_stops_the_node() {
    const std::string name = begin("fatal");
    const Segment segment(name);
    const Sender sender(std::string(kSend) + " " + name);
    CHECK(segment.wait_for_start());
    Node node(name);
    node.give_array();
    publish_frame(segment, 1, 100);
    CHECK(node.cook().empty());
    CHECK(node.status() == "64x32");

    publish_frame(segment, 2, 101);
    g_fatal_wait = true;
    CHECK(contains(node.cook(), "cudaStreamWaitEvent"));
    g_fatal_wait = false;
    for (int cook = 0; cook < 2; ++cook) {
        const std::string error = node.cook();
        CHECK(contains(error, "fatal CUDA error latched"));
        CHECK(contains(error, "cudaStreamWaitEvent"));       // the cause
        CHECK(node.status() == "Stopped: fatal CUDA error"); // not the size of the last frame
    }
    CHECK(node.channel("frames") == 1);
}

// A network finds these by name or by index, so neither may change.
void test_the_info_channels_and_rows() {
    const std::string name = begin("info");
    const Segment segment(name);
    const Sender sender(std::string(kSend) + " " + name);
    CHECK(segment.wait_for_start());
    Node node(name);
    node.give_array();
    node.context.begin_time = std::chrono::milliseconds(20);
    node.context.end_time = std::chrono::milliseconds(60);
    publish_frame(segment, 1, (uint64_t{1} << 24) + 5, 3);
    CHECK(node.cook().empty());

    CHECK((names_of(info_channels(node.top())) == std::vector<std::string>{"frames",
                                                                           "cook_us",
                                                                           "copy_us",
                                                                           "begin_us",
                                                                           "end_us",
                                                                           "write_idx",
                                                                           "read_slot",
                                                                           "num_slots",
                                                                           "event_wait_us",
                                                                           "gpu_copy_us",
                                                                           "noframe_count",
                                                                           "version_changed_count",
                                                                           "rescued_count",
                                                                           "producer_frame",
                                                                           "stream_id",
                                                                           "latency_us",
                                                                           "frame_gap_count",
                                                                           "producer_skip_count",
                                                                           "frame_wait_skipped",
                                                                           "converted"}));
    CHECK(node.channel("producer_frame") == 5); // the row below has the whole number
    CHECK(node.channel("stream_id") == 3);
    CHECK(node.channel("copy_us") > 0);
    CHECK(node.channel("begin_us") > 10000);
    CHECK(node.channel("end_us") > node.channel("begin_us"));
    CHECK(node.channel("cook_us") > node.channel("begin_us") + node.channel("end_us"));
    CHECK(node.channel("latency_us") > 0);

    using Rows = std::vector<std::pair<std::string, std::string>>;
    Rows shown = info_rows(node.top());
    CHECK(shown[4].second.empty() || contains(shown[4].second, "CUDA IPC capability probe"));
    shown[4].second.clear(); // the note about the driver of this machine
    CHECK((shown == Rows{{"ipc_version", "1"},
                         {"status", "64x32"},
                         {"last_error", ""},
                         {"last_error_frame", "0"},
                         {"init_note", ""},
                         {"producer_frame", "16777221"},
                         {"source_timestamp_us", "0"},
                         {"version", CUDALINK_VERSION},
                         {"build", CUDALINK_BUILD_SHA}}));

    publish_frame(segment, 2, 101);
    g_fatal_wait = true;
    const std::string error = node.cook();
    g_fatal_wait = false;
    const auto rows = info_rows(node.top());
    CHECK((rows[2] == std::pair<std::string, std::string>{"last_error", error}));
    CHECK((rows[3] == std::pair<std::string, std::string>{"last_error_frame", "1"}));
}

// topcore_tests has the frame that comes during the wait: with a thread that publishes, this test
// would depend on the load of the machine.
void test_the_frame_wait_uses_the_doorbell() {
    const std::string name = begin("frame_wait");
    const Segment segment(name);
    const Sender sender;
    segment.start(sender.pid());
    Node node(name);
    node.inputs.frame_wait_ms = 8;
    CHECK(node.cook().empty()); // connects; the sender has no doorbell yet

    const auto cook_ms = [&node] {
        const double start = cudalink::common::now_seconds();
        CHECK(node.cook().empty());
        return (cudalink::common::now_seconds() - start) * 1000.0;
    };
    HANDLE doorbell =
        CreateEventW(nullptr, FALSE, FALSE, cudalink::core::doorbell_event_name(name.c_str()).c_str());
    CHECK(cook_ms() >= 8.0);
    SetEvent(doorbell); // from a frame that is gone: does not end the wait
    CHECK(cook_ms() >= 8.0);
    CHECK(WaitForSingleObject(doorbell, 0) == WAIT_TIMEOUT); // the node took the signal
    CHECK(node.channel("frame_wait_skipped") == 0);
    CloseHandle(doorbell);
}

// The .tox Sender shares a 16-bit float TOP as float32 and sets a flag (ADR-0020).
void test_a_float16_source_gets_a_16_bit_texture() {
    using TD::OP_PixelFormat;
    const std::string name = begin("float16_source");
    const Segment segment(name);
    const Sender sender(std::string(kSend) + " " + name);
    CHECK(segment.wait_for_start());
    Node node(name);

    uint32_t frame = 0;
    auto asked = [&](uint32_t comps, uint16_t flags) {
        cudalink::core::Metadata metadata;
        metadata.width = 1; // the buffer of the child must hold it as float32
        metadata.height = 1;
        metadata.num_comps = comps;
        metadata.format_kind = cudalink::core::FORMAT_KIND_FLOAT;
        metadata.bits_per_comp = 32;
        metadata.flags = flags;
        metadata.data_size = comps * 4;
        metadata.pack_into(segment.view, segment.layout);
        cudalink::core::commit_version(segment.view, segment.layout,
                                       cudalink::core::read_version(segment.view) + 1);
        segment.announce_frame(++frame);
        node.cook(); // the new header
        node.cook(); // the frame
        return node.asked_format();
    };
    const uint16_t half = cudalink::core::FLAGS_FLOAT16_SOURCE;
    const uint16_t monoAlpha = cudalink::core::FLAGS_MONO_ALPHA;

    node.pick_format("useinput", OP_PixelFormat::Invalid);
    CHECK(asked(4, 0) == OP_PixelFormat::RGBA32Float);
    CHECK(asked(4, half) == OP_PixelFormat::RGBA16Float);
    CHECK(asked(2, half) == OP_PixelFormat::RG16Float);
    CHECK(asked(1, half) == OP_PixelFormat::Mono16Float);
    CHECK(asked(2, half | monoAlpha) == OP_PixelFormat::MonoA16Float);
    CHECK(node.warning().empty());

    // The user can still ask for the 32 bits of the frame data, or for a third format.
    node.pick_format("rgba32float", OP_PixelFormat::RGBA32Float);
    CHECK(asked(4, half) == OP_PixelFormat::RGBA32Float);
    CHECK(node.warning().empty());
    node.pick_format("rgba8fixed", OP_PixelFormat::RGBA8Fixed);
    CHECK(asked(4, half) == OP_PixelFormat::RGBA8Fixed);
    CHECK(contains(node.warning(), "from rgba16float to rgba8fixed"));
}

void test_a_sender_that_cannot_be_watched() {
    const std::string name = begin("no_watch");
    const Segment segment(name);
    // 0: the sender gave no id. 4: the System process, which nobody may open.
    for (const uint32_t pid : {0U, 4U}) {
        segment.start(pid);
        Node node(name);
        for (int cook = 0; cook < 3; ++cook) {
            CHECK(node.cook().empty());
            CHECK(node.status() == kWaiting);
        }
        CHECK(node.last_error().empty());
    }
}

// --- The Sender menu (ADR-0019) ------------------------------------------------------------

using Entry = std::pair<std::string, std::string>;
const Entry kUseName{"-", "Use IPC Mem Name"};
constexpr DWORD kListMs = 300; // longer than kSenderListMs

// The record that a sender has in the directory while it runs.
class Listed {
public:
    Listed(uint32_t index, uint32_t pid, const std::string& name) : myIndex(index) {
        CHECK(cudalink::core::init_directory(myDirectory.buf()));
        cudalink::core::write_sender_record(
            myDirectory.buf(), index,
            {pid, cudalink::core::SenderKind::Python, GetTickCount64(), name, "python.exe"});
    }
    ~Listed() { cudalink::core::clear_sender_record(myDirectory.buf(), myIndex); }
    Listed(const Listed&) = delete;
    Listed& operator=(const Listed&) = delete;

private:
    cudalink::common::SenderDirectory myDirectory{cudalink::common::SenderDirectory::Access::Write};
    uint32_t myIndex;
};

void test_the_menu_lists_the_running_senders() {
    const std::string name = begin("menu");
    const std::string own = name + "_own";
    Node node("typed");
    CHECK(node.menu() == std::vector<Entry>{kUseName});

    const Segment segment(name);
    const Sender sender;
    segment.start(sender.pid());
    const Listed listed(0, sender.pid(), name);
    const Segment ownSegment(own);
    ownSegment.start(GetCurrentProcessId());
    const Listed ownListed(1, GetCurrentProcessId(), own);
    CHECK(node.menu().size() == 1); // the list is read again only after kSenderListMs
    Sleep(kListMs);
    const Entry entry{name, name + " (python.exe " + std::to_string(sender.pid()) + ", 64x32)"};
    CHECK((node.menu() == std::vector<Entry>{kUseName, entry})); // not the one of this process

    // Selected before it ended: still shown, or the field would be empty.
    node.inputs.sender = name;
    node.cook();
    CHECK((node.menu() == std::vector<Entry>{kUseName, entry}));
    sender.end();
    Sleep(kListMs);
    CHECK((node.menu() == std::vector<Entry>{kUseName, {name, name + " (not running)"}}));

    node.inputs.sender = own;
    node.cook();
    CHECK((node.menu() == std::vector<Entry>{kUseName, {own, own + " (in this process)"}}));
}

void test_a_selected_sender_overrides_the_name() {
    const std::string typed = begin("typed");
    const std::string picked = begin("picked");
    const Segment segment(picked);
    const Sender sender;
    segment.start(sender.pid());
    Node node(typed);
    segment.announce_frame();

    CHECK(node.cook().empty()); // no segment has the typed name
    CHECK(node.inputs.enabled.at("Ipcmemname"));
    node.inputs.sender = picked;
    CHECK(!node.cook().empty()); // connected: the fake handles of the picked one cannot be opened
    CHECK(!node.inputs.enabled.at("Ipcmemname"));
    node.inputs.sender = "-";
    CHECK(node.cook().empty());
    CHECK(node.status() == kWaiting);
    CHECK(node.inputs.enabled.at("Ipcmemname"));
}

// The child with real handles: allocates the slots and starts on the segment.
int send(const char* name) {
    const SHMLayout layout(2);
    HANDLE mapping = OpenFileMappingA(FILE_MAP_ALL_ACCESS, FALSE, name);
    auto* view = static_cast<uint8_t*>(MapViewOfFile(mapping, FILE_MAP_ALL_ACCESS, 0, 0, 0));
    if (view == nullptr) {
        return 1;
    }
    for (uint32_t slot = 0; slot < layout.num_slots(); ++slot) {
        void* memory = nullptr;
        cudaEvent_t event = nullptr;
        cudaIpcMemHandle_t memoryHandle{};
        cudaIpcEventHandle_t eventHandle{};
        if (cudaMalloc(&memory, kWidth * kHeight * 4) != cudaSuccess ||
            cudaEventCreateWithFlags(&event, cudaEventDisableTiming | cudaEventInterprocess) != cudaSuccess ||
            cudaIpcGetMemHandle(&memoryHandle, memory) != cudaSuccess ||
            cudaIpcGetEventHandle(&eventHandle, event) != cudaSuccess) {
            return 1;
        }
        cudalink::core::write_slot_handle(view, layout, slot, reinterpret_cast<const uint8_t*>(&memoryHandle),
                                          reinterpret_cast<const uint8_t*>(&eventHandle));
    }
    start_session(view, layout, GetCurrentProcessId());
    Sleep(kChildLimitMs);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], kIdle) == 0) {
        Sleep(kChildLimitMs);
        return 0;
    }
    if (argc > 2 && std::strcmp(argv[1], kSend) == 0) {
        return send(argv[2]);
    }
    int devices = 0;
    int ipcEvents = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0 ||
        cudaDeviceGetAttribute(&ipcEvents, cudaDevAttrIpcEventSupport, 0) != cudaSuccess || ipcEvents == 0) {
        std::printf("in_top_tests: no CUDA device with IPC events, skipped\n");
        return 77;
    }
    // Not the list of this machine.
    cudalink::common::sender_directory_name() =
        L"cudalink_in_top_tests_" + std::to_wstring(GetCurrentProcessId());
    test_a_crash_ends_the_connection();
    test_a_clean_close_is_not_a_crash();
    test_a_dead_sender_is_not_connected();
    test_a_restarted_sender_is_the_one_that_counts();
    test_a_restart_before_the_first_frame();
    test_a_clean_close_while_the_node_connects();
    test_a_restart_while_the_node_connects();
    test_a_sender_in_this_process_after_another_one();
    test_a_header_without_a_version();
    test_a_frame_that_cannot_be_shown();
    test_a_shown_frame_moves_the_cursor();
    test_a_fatal_error_stops_the_node();
    test_the_info_channels_and_rows();
    test_the_frame_wait_uses_the_doorbell();
    test_a_float16_source_gets_a_16_bit_texture();
    test_a_sender_that_cannot_be_watched();
    test_the_menu_lists_the_running_senders();
    test_a_selected_sender_overrides_the_name();
    std::printf("in_top_tests: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
