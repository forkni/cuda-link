// out_top_tests -- the real CudaLinkOutTOP class without TouchDesigner: who gets a segment
// name, and when a ring that a receiver can still have open is freed.
//
// Fakes of the TD interfaces give the TOP its parameters and its input texture, and
// cuda_hooks.h makes single CUDA calls fail. That covers the paths that a live test in
// TouchDesigner cannot reach on purpose: a fatal CUDA error, a first connect that fails after
// the header is written, and a sender that starts while this one allocates.
//
// Needs a CUDA device with IPC events: ctest marks the test skipped (exit 77) without one.

#include "cuda_hooks.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>

#include "CudaLinkOutTOP.h"
#include "retire_queue.h"
#include "sender_directory_win.h"
#include "sender_liveness.h"
#include "td_fakes.h"

#include <sddl.h>

// Only here: the headers above must read the same in this file and in CudaLinkOutTOP.cpp,
// because their inline functions call these too.
#undef cudaMalloc // the hooks below call the real functions
#undef cudaFree
#undef cudaEventDestroy
#undef cudaEventRecord
#undef cudaIpcGetEventHandle
#undef Sleep

using cudalink::core::SHMLayout;
using namespace td_fakes;

// --- The hooks ---------------------------------------------------------------------------
namespace {
std::function<void()> g_on_malloc; // runs once, before the next allocation
int g_mallocs = 0;
int g_buffers = 0; // allocated now
int g_frees = 0;
int g_event_destroys = 0;
ULONGLONG g_first_free_at = 0; // GetTickCount64() of the first free after reset_counts()
int g_top_sleeps = 0;          // the calls of the TOP; the waits of the tests do not count
bool g_fatal_record = false;
bool g_fail_event_handle = false;
} // namespace

cudaError_t cuda_hooks::malloc_device(void** ptr, size_t bytes) {
    ++g_mallocs;
    if (g_on_malloc) {
        const std::function<void()> hook = std::move(g_on_malloc);
        g_on_malloc = nullptr;
        hook();
    }
    const cudaError_t status = cudaMalloc(ptr, bytes);
    g_buffers += status == cudaSuccess ? 1 : 0;
    return status;
}

cudaError_t cuda_hooks::free_device(void* ptr) {
    if (g_frees++ == 0) g_first_free_at = GetTickCount64();
    --g_buffers;
    return cudaFree(ptr);
}

cudaError_t cuda_hooks::event_destroy(cudaEvent_t event) {
    ++g_event_destroys;
    return cudaEventDestroy(event);
}

void cuda_hooks::sleep_ms(DWORD ms) {
    ++g_top_sleeps;
    Sleep(ms);
}

cudaError_t cuda_hooks::event_record(cudaEvent_t event, cudaStream_t stream) {
    // The status alone: the CUDA context of this process stays good.
    return g_fatal_record ? cudaErrorIllegalAddress : cudaEventRecord(event, stream);
}

cudaError_t cuda_hooks::ipc_get_event_handle(cudaIpcEventHandle_t* handle, cudaEvent_t event) {
    return g_fail_event_handle ? cudaErrorInvalidValue : cudaIpcGetEventHandle(handle, event);
}

namespace {

// --- One Out TOP node ----------------------------------------------------------------------
class Node {
public:
    Node(const TD::OP_TOPInput* input, const std::string& name) : inputs(input) {
        inputs.name = name;
        myTop = std::make_unique<CudaLinkOutTOP>(nullptr, &context);
    }

    // Cooks once and returns the error that TD would show; empty when there is none.
    std::string cook() {
        myTop->execute(&myOutput, &inputs, nullptr);
        FakeString warningText;
        myTop->getWarningString(&warningText, nullptr);
        warning = warningText.text;
        FakeString error;
        myTop->getErrorString(&error, nullptr);
        return error.text;
    }

    std::string status() {
        FakeString key;
        FakeString value;
        TD::OP_String* values[2] = {&key, &value};
        TD::OP_InfoDATEntries entries{};
        entries.values = values;
        myTop->getInfoDATEntries(1, 2, &entries, nullptr);
        return value.text;
    }

    TD::TOP_CPlusPlusBase& top() { return *myTop; }

    FakeContext context;
    FakeInputs inputs;
    std::string warning;

private:
    FakeOutput myOutput;
    std::unique_ptr<CudaLinkOutTOP> myTop;
};

// A receiver that keeps a segment open.
class Holder {
public:
    explicit Holder(const std::string& name) {
        myMapping = OpenFileMappingA(FILE_MAP_ALL_ACCESS, FALSE, name.c_str());
        if (myMapping) {
            view = static_cast<uint8_t*>(MapViewOfFile(myMapping, FILE_MAP_ALL_ACCESS, 0, 0, 0));
        }
    }
    ~Holder() {
        if (view) UnmapViewOfFile(view);
        if (myMapping) CloseHandle(myMapping);
    }
    Holder(const Holder&) = delete;
    Holder& operator=(const Holder&) = delete;

    // The process that the segment names as its live sender; 0 when it names none.
    uint32_t sender() const { return cudalink::core::running_sender_pid(view, 4096); }

    uint64_t version() const { return cudalink::core::read_version(view); }
    uint32_t write_idx() const { // plain read: the TOP publishes on this thread
        uint32_t idx = 0;
        std::memcpy(&idx, view + cudalink::core::WRITE_IDX_OFFSET, sizeof(idx));
        return idx;
    }

    // How many of the 3 slots have a byte that is not zero (IPC handles or slot meta).
    int slots_in_use() const {
        int used = 0;
        for (uint32_t slot = 0; slot < 3; ++slot) {
            const uint8_t* begin = view + SHMLayout(3).slot_offset(slot);
            used += std::any_of(begin, begin + cudalink::core::SLOT_SIZE, [](uint8_t b) { return b != 0; });
        }
        return used;
    }

    uint8_t* view = nullptr;

private:
    HANDLE myMapping = nullptr;
};

std::string begin(const char* test) {
    g_ctx = test;
    return "cudalink_out_top_tests_" + std::to_string(GetCurrentProcessId()) + "_" + test;
}

const char* const kInProcess = "already has a sender in this process";
const char* const kRefused = "Refused: name in use";

void test_a_second_node_waits_for_the_name(const FakeInput& input) {
    const std::string name = begin("second_node");
    Node first(&input, name);
    CHECK(first.cook().empty());
    const Holder receiver(name);
    CHECK(receiver.sender() == GetCurrentProcessId());

    Node second(&input, name);
    CHECK(contains(second.cook(), kInProcess));
    CHECK(second.status() == kRefused);
    CHECK(first.cook().empty()); // the refusal did not touch the first stream

    first.inputs.active = false;
    CHECK(first.cook().empty());
    CHECK(receiver.sender() == 0);
    CHECK(second.cook().empty());
    CHECK(contains(second.warning, "is free again"));
    CHECK(second.status() == "Waiting for the name");
    CHECK(receiver.sender() == 0); // it waits for 1 second
    Sleep(static_cast<DWORD>(cudalink::core::kRefusedNameFreeMs) + 50);
    CHECK(second.cook().empty());
    CHECK(receiver.sender() == 0); // nobody checked the name during that second
    // Let the start itself fail: the wait is over then, and the status must not say "Waiting".
    g_fail_event_handle = true;
    std::string error;
    for (int cook = 0; cook < 20 && error.empty(); ++cook) {
        Sleep(100);
        error = second.cook();
    }
    g_fail_event_handle = false;
    CHECK(contains(error, "cudaIpcGetEventHandle failed"));
    CHECK(second.status() == "Idle");
    CHECK(second.cook().empty());
    CHECK(receiver.sender() == GetCurrentProcessId());
}

// A network finds these by name or by index, so neither may change.
void test_the_info_channels_and_rows(const FakeInput& input) {
    Node node(&input, begin("info"));
    node.inputs.stream_id = 3;
    node.context.begin_time = std::chrono::milliseconds(20);
    node.context.end_time = std::chrono::milliseconds(60);
    CHECK(node.cook().empty());

    const auto channels = info_channels(node.top());
    CHECK(
        (names_of(channels) == std::vector<std::string>{"frames", "cook_us", "copy_us", "begin_us", "end_us",
                                                        "write_idx", "num_slots", "gpu_ipc_us", "gpu_pass_us",
                                                        "producer_frame", "stream_id", "converted"}));
    CHECK(channels[0].second == 1);
    CHECK(channels[2].second > 0);
    CHECK(channels[3].second > 10000);              // begin_us
    CHECK(channels[4].second > channels[3].second); // end_us
    CHECK(channels[1].second > channels[3].second + channels[4].second);
    CHECK(channels[5].second == 1);
    CHECK(channels[6].second == 3);
    CHECK(channels[10].second == 3); // stream_id

    using Rows = std::vector<std::pair<std::string, std::string>>;
    Rows shown = info_rows(node.top());
    CHECK(shown[4].second.empty() || contains(shown[4].second, "CUDA IPC capability probe"));
    shown[4].second.clear(); // the note about the driver of this machine
    CHECK((shown == Rows{{"ipc_version", "1"},
                         {"status", "64x32"},
                         {"last_error", ""},
                         {"last_error_frame", "0"},
                         {"init_note", ""},
                         {"producer_frame", "0"},
                         {"version", CUDALINK_VERSION},
                         {"build", CUDALINK_BUILD_SHA}}));

    g_fatal_record = true;
    const std::string error = node.cook();
    g_fatal_record = false;
    const auto rows = info_rows(node.top());
    CHECK((rows[2] == std::pair<std::string, std::string>{"last_error", error}));
    CHECK((rows[3] == std::pair<std::string, std::string>{"last_error_frame", "1"}));
}

void test_a_fatal_error_gives_the_name_back(const FakeInput& input) {
    const std::string name = begin("fatal");
    auto broken = std::make_unique<Node>(&input, name);
    CHECK(broken->cook().empty());
    const Holder receiver(name);
    CHECK(receiver.view != nullptr);
    if (!receiver.view) return;
    CHECK(receiver.slots_in_use() == 3);

    g_fatal_record = true;
    CHECK(!broken->cook().empty());
    g_fatal_record = false;
    CHECK(contains(broken->cook(), "fatal CUDA error latched"));
    CHECK(receiver.sender() == 0); // the receivers see a closed sender
    CHECK(receiver.slots_in_use() == 0);
    CHECK(broken->status() == "Stopped: fatal CUDA error");

    // The node that replaces it starts at once, while the broken one still exists.
    Node replacement(&input, name);
    CHECK(replacement.cook().empty());
    CHECK(receiver.sender() == GetCurrentProcessId());

    // More cooks and the delete of the broken node do not touch the new stream.
    CHECK(contains(broken->cook(), "fatal CUDA error latched"));
    CHECK(receiver.sender() == GetCurrentProcessId());
    broken.reset();
    CHECK(receiver.sender() == GetCurrentProcessId());
    CHECK(replacement.cook().empty());

    Node third(&input, name);
    CHECK(contains(third.cook(), kInProcess)); // the replacement holds the name
}

void test_a_sender_that_starts_during_the_allocation(const FakeInput& input) {
    const std::string name = begin("late_sender");
    Node late(&input, name);
    Node slow(&input, name);
    std::string lateError = "not cooked";
    g_on_malloc = [&] { lateError = late.cook(); };
    CHECK(contains(slow.cook(), kInProcess));
    CHECK(lateError.empty());
    CHECK(slow.status() == kRefused);

    const Holder receiver(name);
    CHECK(receiver.sender() == GetCurrentProcessId());
    CHECK(late.cook().empty());
    CHECK(contains(slow.cook(), kInProcess));
}

void test_a_failed_first_connect_does_not_block_its_own_name(const FakeInput& input) {
    const std::string name = begin("failed_connect");
    auto old = std::make_unique<Node>(&input, name);
    CHECK(old->cook().empty());
    const Holder receiver(name); // the segment outlives its sender
    CHECK(receiver.view != nullptr);
    if (!receiver.view) return;
    old.reset();
    CHECK(receiver.sender() == 0);
    // As a crashed sender leaves it: shutdown flag clear, and the id of a process that is gone.
    // With the flag already set, the test could not see if the failed connect sets it.
    const uint32_t gone = 0xFFFFFFF0U;
    std::memcpy(receiver.view + cudalink::core::SENDER_PID_OFFSET, &gone, sizeof(gone));
    receiver.view[SHMLayout(3).shutdown_offset()] = 0;
    CHECK(receiver.sender() == gone);

    Node node(&input, name);
    g_fail_event_handle = true;
    CHECK(contains(node.cook(), "cudaIpcGetEventHandle failed"));
    CHECK(receiver.sender() == 0);
    CHECK(contains(node.cook(), "cudaIpcGetEventHandle failed")); // the same error, no refusal
    g_fail_event_handle = false;
    CHECK(node.cook().empty());
    CHECK(receiver.sender() == GetCurrentProcessId());
}

void test_a_segment_that_may_not_be_opened_is_not_free(const FakeInput& input) {
    const std::string name = begin("denied");
    // An empty access list: nobody may open it, as for the segment of an elevated sender.
    SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, FALSE};
    CHECK(ConvertStringSecurityDescriptorToSecurityDescriptorA("D:", SDDL_REVISION_1,
                                                               &sa.lpSecurityDescriptor, nullptr));
    HANDLE denied = CreateFileMappingA(INVALID_HANDLE_VALUE, &sa, PAGE_READWRITE, 0, 4096, name.c_str());
    CHECK(denied != nullptr);

    Node node(&input, name);
    g_mallocs = 0;
    for (int cook = 0; cook < 3; ++cook) {
        const std::string error = node.cook();
        CHECK(contains(error, name.c_str()));
        CHECK(contains(error, "access denied"));
        CHECK(node.warning.empty()); // not "is free again"
    }
    CHECK(node.status() == kRefused);
    CHECK(g_mallocs == 0);

    node.inputs.connected = false;
    CHECK(node.cook().empty());
    CHECK(contains(node.warning, "no input connected"));
    CHECK(node.status() == "Idle"); // not refused now: it does not ask for the name
    node.inputs.connected = true;

    if (denied) CloseHandle(denied);
    LocalFree(sa.lpSecurityDescriptor);
    CHECK(node.cook().empty());
    CHECK(contains(node.warning, "is free again"));
}

// --- The sender directory (ADR-0019) -----------------------------------------------------
using cudalink::common::SenderDirectory;
using cudalink::core::SenderKind;

// True when a record of the directory has this name.
bool claimed(const std::string& name) {
    const SenderDirectory directory(SenderDirectory::Access::Read);
    for (uint32_t i = 0; directory.buf() && i < cudalink::core::DIRECTORY_MAX_RECORDS; ++i) {
        const auto record = cudalink::core::read_sender_record(directory.buf(), i);
        if (record && record->name == name) {
            return record->pid == GetCurrentProcessId() && record->kind == SenderKind::Cpp;
        }
    }
    return false;
}

void test_the_name_is_claimed_from_the_first_allocation_to_the_close(const FakeInput& input) {
    const std::string name = begin("claimed");
    Node node(&input, name);
    bool duringAllocation = false;
    g_on_malloc = [&] { duringAllocation = claimed(name); };
    CHECK(node.cook().empty());
    CHECK(duringAllocation);
    const auto senders = cudalink::common::list_senders();
    CHECK(senders.size() == 1);
    if (senders.size() == 1) {
        CHECK(senders[0].name == name && senders[0].pid == GetCurrentProcessId());
        CHECK(senders[0].width == kWidth && senders[0].height == kHeight);
    }

    node.inputs.active = false;
    CHECK(node.cook().empty());
    CHECK(!claimed(name));

    node.inputs.active = true;
    Sleep(cudalink::core::kIpcCloseGracePeriodMs + 20); // the old ring is freed first
    g_fail_event_handle = true;                         // a first connect that fails after the allocations
    CHECK(!node.cook().empty());
    g_fail_event_handle = false;
    CHECK(!claimed(name));

    CHECK(node.cook().empty());
    CHECK(claimed(name));
    g_fatal_record = true;
    CHECK(!node.cook().empty());
    g_fatal_record = false;
    node.cook();
    CHECK(!claimed(name));
}

void test_a_tox_sender_that_allocates_keeps_its_name(const FakeInput& input) {
    const std::string name = begin("tox_allocates");
    const SenderDirectory directory(SenderDirectory::Access::Write);
    CHECK(cudalink::core::init_directory(directory.buf()));
    // No segment yet, and the process id is ours: only the kind tells it from an Out TOP.
    cudalink::core::write_sender_record(
        directory.buf(), 9, {GetCurrentProcessId(), SenderKind::Tox, GetTickCount64(), name, "p"});
    Node node(&input, name);
    g_mallocs = 0;
    CHECK(contains(node.cook(), kInProcess));
    CHECK(contains(node.cook(), kInProcess));
    CHECK(node.status() == kRefused);
    CHECK(g_mallocs == 0);

    cudalink::core::clear_sender_record(directory.buf(), 9);
    CHECK(node.cook().empty());
    CHECK(contains(node.warning, "is free again"));
}

// --- The rings that a receiver can still have open ---------------------------------------

constexpr DWORD kGraceMs = static_cast<DWORD>(cudalink::core::kIpcCloseGracePeriodMs);

void reset_counts() {
    g_mallocs = 0;
    g_frees = 0;
    g_event_destroys = 0;
    g_first_free_at = 0;
    g_top_sleeps = 0;
}

void test_a_resize_does_not_wait(const FakeInput& input) {
    const FakeInput second(128, 32);
    const FakeInput third(32, 128);
    const int buffersBefore = g_buffers;
    const std::string name = begin("resize");
    {
        Node node(&input, name);
        CHECK(node.cook().empty());
        const Holder receiver(name);
        CHECK(receiver.view != nullptr);
        if (!receiver.view) return;
        const uint64_t version = receiver.version();

        // The first resize is on the wire at once, and the old ring stays allocated.
        reset_counts();
        node.inputs.connect(&second);
        CHECK(node.cook().empty());
        CHECK(receiver.version() == version + 1);
        CHECK(receiver.write_idx() == 1);
        CHECK(node.status() == "128x32");
        CHECK(g_mallocs == 3);
        CHECK(g_frees == 0);
        CHECK(g_event_destroys == 0);

        // A resize inside the grace period skips the cook: the receivers keep the last frame.
        node.inputs.connect(&third);
        CHECK(node.cook().empty());
        CHECK(node.warning.empty());
        CHECK(receiver.version() == version + 1);
        CHECK(receiver.write_idx() == 1);
        CHECK(receiver.sender() == GetCurrentProcessId());
        CHECK(g_mallocs == 3);
        CHECK(g_frees == 0);

        // Back at the size on the wire there is nothing to allocate: it publishes.
        node.inputs.connect(&second);
        CHECK(node.cook().empty());
        CHECK(receiver.write_idx() == 2);
        CHECK(g_frees == 0);

        // After the grace period: the oldest ring is freed and the resize runs.
        node.inputs.connect(&third);
        Sleep(kGraceMs + 20);
        CHECK(node.cook().empty());
        CHECK(receiver.version() == version + 2);
        CHECK(node.status() == "32x128");
        CHECK(g_frees == 3);
        CHECK(g_event_destroys == 3);
        CHECK(g_mallocs == 6);
        CHECK(g_top_sleeps == 0);
    }
    CHECK(g_buffers == buffersBefore);
}

void test_active_off_does_not_wait(const FakeInput& input) {
    const FakeInput second(128, 32);
    const int buffersBefore = g_buffers;
    const std::string name = begin("active_off");
    Node node(&input, name);
    CHECK(node.cook().empty());
    const Holder receiver(name);
    CHECK(receiver.view != nullptr);
    if (!receiver.view) return;

    // A resize and Active Off right after it: two rings wait at the same time.
    reset_counts();
    node.inputs.connect(&second);
    CHECK(node.cook().empty());
    node.inputs.active = false;
    CHECK(node.cook().empty());
    CHECK(receiver.sender() == 0); // the receivers see a closed sender at once
    CHECK(receiver.slots_in_use() == 0);
    CHECK(g_frees == 0);
    CHECK(g_buffers == buffersBefore + 6);

    // Active On inside the grace period starts nothing yet; a second Off adds no ring.
    node.inputs.active = true;
    CHECK(node.cook().empty());
    CHECK(receiver.sender() == 0);
    node.inputs.active = false;
    CHECK(node.cook().empty());
    CHECK(g_frees == 0);
    CHECK(g_mallocs == 3);

    // The cooks of a TOP that is not Active free the rings.
    Sleep(kGraceMs + 20);
    CHECK(node.cook().empty());
    CHECK(g_frees == 6);
    CHECK(g_event_destroys == 6);
    CHECK(g_buffers == buffersBefore);

    node.inputs.active = true;
    CHECK(node.cook().empty());
    CHECK(receiver.sender() == GetCurrentProcessId());
    CHECK(g_top_sleeps == 0);
}

void test_a_new_name_does_not_wait(const FakeInput& input) {
    const std::string name = begin("rename");
    Node node(&input, name);
    CHECK(node.cook().empty());
    const Holder receiver(name);
    CHECK(receiver.view != nullptr);
    if (!receiver.view) return;

    reset_counts();
    node.inputs.name = name + "_new";
    CHECK(node.cook().empty());
    CHECK(receiver.sender() == 0);
    CHECK(g_frees == 0);
    CHECK(g_top_sleeps == 0);
    Sleep(kGraceMs + 20);
    CHECK(node.cook().empty());
    CHECK(g_frees == 3);
    const Holder renamed(name + "_new");
    CHECK(renamed.view != nullptr);
    if (!renamed.view) return;
    CHECK(renamed.sender() == GetCurrentProcessId());
}

void test_the_delete_waits_for_the_rings(const FakeInput& input) {
    const int buffersBefore = g_buffers;
    const std::string name = begin("delete");
    auto node = std::make_unique<Node>(&input, name);
    CHECK(node->cook().empty());
    const Holder receiver(name);
    CHECK(receiver.view != nullptr);
    if (!receiver.view) return;

    // No cook comes after the delete, so it is the one place that waits.
    reset_counts();
    const ULONGLONG closedAt = GetTickCount64();
    node.reset();
    CHECK(receiver.sender() == 0);
    CHECK(g_frees == 3);
    CHECK(g_event_destroys == 3);
    CHECK(g_buffers == buffersBefore);
    CHECK(g_top_sleeps > 0);
    // GetTickCount64() moves in steps of up to 16 ms.
    CHECK(g_first_free_at - closedAt + 16 >= kGraceMs);
}

void test_a_fatal_error_frees_nothing_before_the_delete(const FakeInput& input) {
    const FakeInput second(128, 32);
    const int buffersBefore = g_buffers;
    auto node = std::make_unique<Node>(&input, begin("fatal_ring"));
    CHECK(node->cook().empty());
    node->inputs.connect(&second);
    reset_counts();
    g_fatal_record = true;
    CHECK(!node->cook().empty()); // the resize runs, then the copy of the frame fails
    g_fatal_record = false;
    CHECK(g_mallocs == 3);
    Sleep(kGraceMs + 20);
    CHECK(contains(node->cook(), "fatal CUDA error latched"));
    CHECK(g_frees == 0); // no CUDA call in a cook after a fatal error
    node.reset();
    CHECK(g_frees == 6);
    CHECK(g_buffers == buffersBefore);
}

} // namespace

int main() {
    int devices = 0;
    int ipcEvents = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0 ||
        cudaDeviceGetAttribute(&ipcEvents, cudaDevAttrIpcEventSupport, 0) != cudaSuccess || ipcEvents == 0) {
        std::printf("out_top_tests: no CUDA device with IPC events, skipped\n");
        return 77;
    }
    // Not the list of this machine.
    cudalink::common::sender_directory_name() =
        L"cudalink_out_top_tests_" + std::to_wstring(GetCurrentProcessId());
    {
        const FakeInput input;
        test_a_second_node_waits_for_the_name(input);
        test_a_fatal_error_gives_the_name_back(input);
        test_the_info_channels_and_rows(input);
        test_a_sender_that_starts_during_the_allocation(input);
        test_a_failed_first_connect_does_not_block_its_own_name(input);
        test_a_segment_that_may_not_be_opened_is_not_free(input);
        test_the_name_is_claimed_from_the_first_allocation_to_the_close(input);
        test_a_tox_sender_that_allocates_keeps_its_name(input);
        test_a_resize_does_not_wait(input);
        test_active_off_does_not_wait(input);
        test_a_new_name_does_not_wait(input);
        test_the_delete_waits_for_the_rings(input);
        test_a_fatal_error_frees_nothing_before_the_delete(input);
    }
    std::printf("out_top_tests: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
