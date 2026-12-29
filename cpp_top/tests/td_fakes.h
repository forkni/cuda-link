// td_fakes.h -- fakes of the TouchDesigner interfaces, and CHECK, for the node tests.
//
// They give a TOP its parameters and its input texture. Every call that the TOPs do not make
// returns nothing.
//
// A test can cook a TOP with FakeInputs::connected = false. TouchDesigner does not: it shows "Not
// enough sources specified" and does not call execute(). Such a test proves nothing about the live
// node (docs/CPP_TOP.md, "One sender per name").

#pragma once

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "CPlusPlus_Common.h"
#include "TOP_CPlusPlusBase.h"

namespace td_fakes {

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
    bool beginCUDAOperations(void*) override {
        std::this_thread::sleep_for(begin_time);
        return true;
    }
    void endCUDAOperations(void*) override { std::this_thread::sleep_for(end_time); }
    TD::OP_SmartRef<TD::TOP_Buffer> createOutputBuffer(uint64_t, TD::TOP_BufferFlags, void*) override {
        return {};
    }
    void returnBuffer(TD::OP_SmartRef<TD::TOP_Buffer>*) override {}
    int getCUDADeviceIndex(void*) override { return 0; }

    // How long the two calls take, so that a test can tell their times apart.
    std::chrono::milliseconds begin_time{0};
    std::chrono::milliseconds end_time{0};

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
    explicit FakeInput(uint32_t width = kWidth, uint32_t height = kHeight) {
        opPath = "/input";
        opId = 1;
        totalCooks = 0;
        customOP = nullptr;
        const cudaChannelFormatDesc desc = cudaCreateChannelDesc<uchar4>();
        cudaMallocArray(&myInfo.cudaArray, &desc, width, height);
        textureDesc.width = width;
        textureDesc.height = height;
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
    FakeOutput() = default;
    ~FakeOutput() override {
        if (myInfo.cudaArray != nullptr) {
            cudaFreeArray(myInfo.cudaArray);
        }
    }
    FakeOutput(const FakeOutput&) = delete;
    FakeOutput& operator=(const FakeOutput&) = delete;

    // From now on a cook gets a real RGBA8 texture of kWidth x kHeight and can finish its copy.
    void give_array() {
        const cudaChannelFormatDesc desc = cudaCreateChannelDesc<uchar4>();
        cudaMallocArray(&myInfo.cudaArray, &desc, kWidth, kHeight);
    }

    void uploadBuffer(TD::OP_SmartRef<TD::TOP_Buffer>*, const TD::TOP_UploadInfo&, void*) override {}
    // No array without give_array(): the display copy is optional for the Out TOP, and a cook of
    // the In TOP ends here.
    const TD::OP_CUDAArrayInfo* createCUDAArray(const TD::TOP_CUDAOutputInfo& info, void*) override {
        asked = info.textureDesc.pixelFormat;
        return myInfo.cudaArray != nullptr ? &myInfo : nullptr;
    }
    // Width 0: the TOP then uses the size of its input.
    void getSuggestedOutputDesc(TD::OP_TextureDesc* desc, void*) override {
        *desc = TD::OP_TextureDesc();
        desc->pixelFormat = suggested;
    }

    TD::OP_PixelFormat suggested = TD::OP_PixelFormat::Invalid; // the format of the Common page
    TD::OP_PixelFormat asked = TD::OP_PixelFormat::Invalid;     // the last texture the TOP asked for

private:
    TD::OP_CUDAArrayInfo myInfo;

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

    void connect(const TD::OP_TOPInput* input) { myInput = input; }

    std::string name;
    std::string sender = "-"; // the Sender menu of the In TOP
    std::string format;       // Pixel Format of the Common page
    bool active = true;
    bool connected = true;
    int32_t stream_id = 0;                       // Streamid of the Out TOP
    int32_t frame_wait_ms = 0;                   // Framewaitms of the In TOP
    mutable std::map<std::string, bool> enabled; // the last enablePar() of each parameter

    int32_t getNumInputs() const override { return 1; }
    int32_t getParInt(const char* par, int32_t) const override {
        const std::string p = par;
        if (p == "Framewaitms") return frame_wait_ms;
        if (p == "Streamid") return stream_id;
        return p == "Active" ? (active ? 1 : 0) : (p == "Numslots" ? 1 : 0); // menu index 1: 3 slots
    }
    const char* getParString(const char* par) const override {
        const std::string p = par;
        if (p == "format") return format.c_str();
        return p == "Ipcmemname" ? name.c_str() : (p == "Sender" ? sender.c_str() : "");
    }
    const TD::OP_TOPInput* getInputTOP(int32_t) const override { return connected ? myInput : nullptr; }
    const TD::OP_TimeInfo* getTimeInfo() const override { return nullptr; }
    void enablePar(const char* par, bool on) const override { enabled[par] = on; }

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

// --- What a TOP shows in an Info CHOP and in an Info DAT, in order --------------------------
inline std::vector<std::pair<std::string, float>> info_channels(TD::TOP_CPlusPlusBase& top) {
    std::vector<std::pair<std::string, float>> channels;
    for (int32_t i = 0; i < top.getNumInfoCHOPChans(nullptr); ++i) {
        FakeString name;
        TD::OP_InfoCHOPChan chan{};
        chan.name = &name;
        top.getInfoCHOPChan(i, &chan, nullptr);
        channels.emplace_back(name.text, chan.value);
    }
    return channels;
}

inline std::vector<std::pair<std::string, std::string>> info_rows(TD::TOP_CPlusPlusBase& top) {
    std::vector<std::pair<std::string, std::string>> rows;
    TD::OP_InfoDATSize size{};
    top.getInfoDATSize(&size, nullptr);
    for (int32_t i = 0; i < size.rows; ++i) {
        FakeString name;
        FakeString value;
        TD::OP_String* values[2] = {&name, &value};
        TD::OP_InfoDATEntries entries{};
        entries.values = values;
        top.getInfoDATEntries(i, size.cols, &entries, nullptr);
        rows.emplace_back(name.text, value.text);
    }
    return rows;
}

template <class Value>
std::vector<std::string> names_of(const std::vector<std::pair<std::string, Value>>& entries) {
    std::vector<std::string> names;
    names.reserve(entries.size());
    for (const auto& entry : entries) {
        names.push_back(entry.first);
    }
    return names;
}

// --- Checks -------------------------------------------------------------------------------
inline int g_checks = 0;
inline int g_failures = 0;
inline std::string g_ctx;

#define CHECK(expr)                                                                                          \
    do {                                                                                                     \
        ++g_checks;                                                                                          \
        if (!(expr)) {                                                                                       \
            ++g_failures;                                                                                    \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s [%s]\n", __FILE__, __LINE__, #expr,                \
                         g_ctx.c_str());                                                                     \
        }                                                                                                    \
    } while (0)

inline bool contains(const std::string& text, const char* part) {
    return text.find(part) != std::string::npos;
}

} // namespace td_fakes
