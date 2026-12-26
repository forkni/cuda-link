// out_top_tests -- the real CudaLinkOutTOP class without TouchDesigner: who gets a segment name.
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
#include "sender_liveness.h"

#include <sddl.h>

// Only here: the headers above must read the same in this file and in CudaLinkOutTOP.cpp,
// because their inline functions call these too.
#undef cudaMalloc // the hooks below call the real functions
#undef cudaEventRecord
#undef cudaIpcGetEventHandle

using cudalink::core::SHMLayout;

// --- The hooks ---------------------------------------------------------------------------
namespace {
std::function<void()> g_on_malloc; // runs once, before the next allocation
int g_mallocs = 0;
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
    return cudaMalloc(ptr, bytes);
}

cudaError_t cuda_hooks::event_record(cudaEvent_t event, cudaStream_t stream) {
    // The status alone: the CUDA context of this process stays good.
    return g_fatal_record ? cudaErrorIllegalAddress : cudaEventRecord(event, stream);
}

cudaError_t cuda_hooks::ipc_get_event_handle(cudaIpcEventHandle_t* handle, cudaEvent_t event) {
    return g_fail_event_handle ? cudaErrorInvalidValue : cudaIpcGetEventHandle(handle, event);
}

namespace {

constexpr uint32_t kWidth = 64;
constexpr uint32_t kHeight = 32;

// --- Fakes of the TouchDesigner interfaces -----------------------------------------------
class FakeString : public TD::OP_String {
public:
    ~FakeString() override = default;
    void setString(const char* val) override { text = val; }
    std::string text;
};

class FakeContext : public TD::TOP_Context {
public:
    PyObject* createArgumentsTuple(int, void*) override { return nullptr; }
    PyObject* callPythonCallback(const char*, PyObject*, PyObject*, void*) override { return nullptr; }
    bool beginCUDAOperations(void*) override { return true; }
    void endCUDAOperations(void*) override {}
    TD::OP_SmartRef<TD::TOP_Buffer> createOutputBuffer(uint64_t, TD::TOP_BufferFlags, void*) override {
        return {};
    }
    void returnBuffer(TD::OP_SmartRef<TD::TOP_Buffer>*) override {}
    int getCUDADeviceIndex(void*) override { return 0; }

protected:
    void* reservedFunc0() override { return nullptr; }
    void* reservedFunc1() override { return nullptr; }
    void* reservedFunc2() override { return nullptr; }
    void* reservedFunc3() override { return nullptr; }
    void* reservedFunc4() override { return nullptr; }
    void* reservedFunc5() override { return nullptr; }
    void* reservedFunc6() override { return nullptr; }
    void* reservedFunc7() override { return nullptr; }
    void* reservedFunc8() override { return nullptr; }
    void* reservedFunc9() override { return nullptr; }
    void* reservedFunc10() override { return nullptr; }
    void* reservedFunc11() override { return nullptr; }
    void* reservedFunc12() override { return nullptr; }
    void* reservedFunc13() override { return nullptr; }
    void* reservedFunc14() override { return nullptr; }
    void reserved1() override {}
    void reserved2() override {}
    void reserved3() override {}
    void reserved4() override {}
    void reserved5() override {}
    void reserved6() override {}
    void reserved7() override {}
    void reserved8() override {}
    void reserved9() override {}
};

class FakeInput : public TD::OP_TOPInput {
public:
    FakeInput() {
        opPath = "/input";
        opId = 1;
        totalCooks = 0;
        customOP = nullptr;
        const cudaChannelFormatDesc desc = cudaCreateChannelDesc<uchar4>();
        cudaMallocArray(&myInfo.cudaArray, &desc, kWidth, kHeight);
        textureDesc.width = kWidth;
        textureDesc.height = kHeight;
        textureDesc.pixelFormat = TD::OP_PixelFormat::BGRA8Fixed;
        myInfo.textureDesc = textureDesc;
    }
    ~FakeInput() override { cudaFreeArray(myInfo.cudaArray); }
    FakeInput(const FakeInput&) = delete;
    FakeInput& operator=(const FakeInput&) = delete;

    TD::OP_SmartRef<TD::OP_TOPDownloadResult> downloadTexture(const TD::OP_TOPInputDownloadOptions&,
                                                              void*) const override {
        return {};
    }
    const TD::OP_CUDAArrayInfo* getCUDAArray(const TD::OP_CUDAAcquireInfo&, void*) const override {
        return &myInfo;
    }

protected:
    void* reserved0() override { return nullptr; }
    void* reserved1() override { return nullptr; }
    void* reserved2() override { return nullptr; }
    void* reserved3() override { return nullptr; }
    void* reserved4() override { return nullptr; }

private:
    TD::OP_CUDAArrayInfo myInfo;
};

class FakeOutput : public TD::TOP_Output {
public:
    ~FakeOutput() override = default;
    void uploadBuffer(TD::OP_SmartRef<TD::TOP_Buffer>*, const TD::TOP_UploadInfo&, void*) override {}
    // No array: the display copy is optional for the TOP.
    const TD::OP_CUDAArrayInfo* createCUDAArray(const TD::TOP_CUDAOutputInfo&, void*) override {
        return nullptr;
    }
    // Width 0: the TOP then uses the size of its input.
    void getSuggestedOutputDesc(TD::OP_TextureDesc* desc, void*) override { *desc = TD::OP_TextureDesc(); }

private:
    void reserved1() override {}
    void reserved2() override {}
    void reserved3() override {}
    void reserved4() override {}
    void reserved5() override {}
    void reserved6() override {}
    void reserved7() override {}
    void reserved8() override {}
    void reserved9() override {}
};

class FakeInputs : public TD::OP_Inputs {
public:
    explicit FakeInputs(const TD::OP_TOPInput* input) : myInput(input) {}

    std::string name;
    bool active = true;
    bool connected = true;

    int32_t getNumInputs() const override { return 1; }
    int32_t getParInt(const char* par, int32_t) const override {
        const std::string p = par;
        return p == "Active" ? (active ? 1 : 0) : (p == "Numslots" ? 1 : 0); // menu index 1: 3 slots
    }
    const char* getParString(const char* par) const override {
        return std::string(par) == "Ipcmemname" ? name.c_str() : "";
    }
    const TD::OP_TOPInput* getInputTOP(int32_t) const override { return connected ? myInput : nullptr; }
    const TD::OP_TimeInfo* getTimeInfo() const override { return nullptr; }
    void enablePar(const char*, bool) const override {}

    const TD::OP_CHOPInput* getInputCHOP(int32_t) const override { return nullptr; }
    const TD::OP_DATInput* getParDAT(const char*) const override { return nullptr; }
    const TD::OP_CHOPInput* getParCHOP(const char*) const override { return nullptr; }
    const TD::OP_ObjectInput* getParObject(const char*) const override { return nullptr; }
    double getParDouble(const char*, int32_t) const override { return 0.0; }
    bool getParDouble2(const char*, double&, double&) const override { return false; }
    bool getParDouble3(const char*, double&, double&, double&) const override { return false; }
    bool getParDouble4(const char*, double&, double&, double&, double&) const override { return false; }
    bool getParInt2(const char*, int32_t&, int32_t&) const override { return false; }
    bool getParInt3(const char*, int32_t&, int32_t&, int32_t&) const override { return false; }
    bool getParInt4(const char*, int32_t&, int32_t&, int32_t&, int32_t&) const override { return false; }
    const char* getParFilePath(const char*) const override { return ""; }
    bool getRelativeTransform(const char*, const char*, double[4][4]) const override { return false; }
    const TD::OP_DATInput* getDAT(const char*) const override { return nullptr; }
    const TD::OP_CHOPInput* getCHOP(const char*) const override { return nullptr; }
    const TD::OP_ObjectInput* getObject(const char*) const override { return nullptr; }
    const TD::OP_SOPInput* getParSOP(const char*) const override { return nullptr; }
    const TD::OP_SOPInput* getInputSOP(int32_t) const override { return nullptr; }
    const TD::OP_SOPInput* getSOP(const char*) const override { return nullptr; }
    const TD::OP_DATInput* getInputDAT(int32_t) const override { return nullptr; }
    PyObject* getParPython(const char*) const override { return nullptr; }
    const TD::OP_TOPInput* getTOP(const char*) const override { return nullptr; }
    const TD::OP_TOPInput* getParTOP(const char*) const override { return nullptr; }
    const TD::OP_POPInput* getInputPOP(int32_t) const override { return nullptr; }
    const TD::OP_POPInput* getParPOP(const char*) const override { return nullptr; }
    bool getParRGB(const char*, double&, double&, double&) const override { return false; }
    bool getParRGBA(const char*, double&, double&, double&, double&) const override { return false; }
    const TD::OP_POPInput* getPOP(const char*) const override { return nullptr; }

private:
    const TD::OP_TOPInputOpenGL* getInputTOPOpenGL(int32_t) const override { return nullptr; }
    const TD::OP_TOPInputOpenGL* getParTOPOpenGL(const char*) const override { return nullptr; }
    const TD::OP_TOPInputOpenGL* getTOPOpenGL(const char*) const override { return nullptr; }
    void* getTOPDataInCPUMemory(const TD::OP_TOPInputOpenGL*,
                                const TD::OP_TOPInputDownloadOptionsOpenGL*) const override {
        return nullptr;
    }

    const TD::OP_TOPInput* myInput;
};

// --- One Out TOP node ----------------------------------------------------------------------
class Node {
public:
    Node(const TD::OP_TOPInput* input, const std::string& name) : inputs(input) {
        inputs.name = name;
        myTop = std::make_unique<CudaLinkOutTOP>(nullptr, &myContext);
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

    FakeInputs inputs;
    std::string warning;

private:
    FakeContext myContext;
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

int g_checks = 0;
int g_failures = 0;
std::string g_ctx;

#define CHECK(expr)                                                                                          \
    do {                                                                                                     \
        ++g_checks;                                                                                          \
        if (!(expr)) {                                                                                       \
            ++g_failures;                                                                                    \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s [%s]\n", __FILE__, __LINE__, #expr,                \
                         g_ctx.c_str());                                                                     \
        }                                                                                                    \
    } while (0)

std::string begin(const char* test) {
    g_ctx = test;
    return "cudalink_out_top_tests_" + std::to_string(GetCurrentProcessId()) + "_" + test;
}

bool contains(const std::string& text, const char* part) {
    return text.find(part) != std::string::npos;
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

} // namespace

int main() {
    int devices = 0;
    int ipcEvents = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0 ||
        cudaDeviceGetAttribute(&ipcEvents, cudaDevAttrIpcEventSupport, 0) != cudaSuccess || ipcEvents == 0) {
        std::printf("out_top_tests: no CUDA device with IPC events, skipped\n");
        return 77;
    }
    {
        const FakeInput input;
        test_a_second_node_waits_for_the_name(input);
        test_a_fatal_error_gives_the_name_back(input);
        test_a_sender_that_starts_during_the_allocation(input);
        test_a_failed_first_connect_does_not_block_its_own_name(input);
        test_a_segment_that_may_not_be_opened_is_not_free(input);
    }
    std::printf("out_top_tests: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
