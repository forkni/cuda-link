// in_top_tests -- the real CudaLinkInTOP class without TouchDesigner: a sender that crashes.
//
// The "sender" is a child process that only waits, and this test writes the segment in its
// name. So a test can end the sender at any point, and hold the segment open afterwards as a
// second receiver does. The IPC handles in the segment are zeros: no frame is ever copied.
//
// Needs a CUDA device with IPC events: ctest marks the test skipped (exit 77) without one.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>

#include "CudaLinkInTOP.h"
#include "ring_writer.h"
#include "td_fakes.h"

using cudalink::core::SHMLayout;
using namespace td_fakes;

namespace {

const char* const kIdle = "--idle"; // the child: wait until the parent ends it

// A process that stands for the sender.
class Sender {
public:
    Sender() {
        char exe[MAX_PATH] = {};
        GetModuleFileNameA(nullptr, exe, MAX_PATH);
        std::string command = "\"" + std::string(exe) + "\" " + kIdle;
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

    // A sender starts on the segment, as CudaLinkOutTOP::reallocate() does.
    void start(uint32_t pid) const {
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

    void announce_frame() const {
        const uint32_t one = 1;
        std::memcpy(view + cudalink::core::WRITE_IDX_OFFSET, &one, sizeof(one));
    }

    SHMLayout layout{2};
    uint8_t* view = nullptr;

private:
    HANDLE myMapping = nullptr;
};

// One In TOP node.
class Node {
public:
    explicit Node(const std::string& name) : myInputs(nullptr) {
        myInputs.name = name;
        myTop = std::make_unique<CudaLinkInTOP>(nullptr, &myContext);
    }

    // Cooks once and returns the error that TD would show; empty when there is none.
    std::string cook() {
        myTop->execute(&myOutput, &myInputs, nullptr);
        FakeString error;
        myTop->getErrorString(&error, nullptr);
        return error.text;
    }

    std::string status() { return info(1); }
    std::string last_error() { return info(2); }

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

    FakeInputs myInputs;
    FakeContext myContext;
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

} // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], kIdle) == 0) {
        Sleep(60000); // the parent ends this process; the limit is for a parent that died
        return 0;
    }
    int devices = 0;
    int ipcEvents = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0 ||
        cudaDeviceGetAttribute(&ipcEvents, cudaDevAttrIpcEventSupport, 0) != cudaSuccess || ipcEvents == 0) {
        std::printf("in_top_tests: no CUDA device with IPC events, skipped\n");
        return 77;
    }
    test_a_crash_ends_the_connection();
    test_a_clean_close_is_not_a_crash();
    test_a_dead_sender_is_not_connected();
    test_a_restarted_sender_is_the_one_that_counts();
    test_a_sender_that_cannot_be_watched();
    std::printf("in_top_tests: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
