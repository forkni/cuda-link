// CudaLinkOutTOP -- sender TOP: publishes a texture into shared memory for zero-copy
// CUDA IPC consumption by other processes/TOPs.
// opType "Cudalinkout", 1 input, TOP_ExecuteMode::CUDA.

#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

#include "CPlusPlus_Common.h"
#include "TOP_CPlusPlusBase.h"

#include "../common/common_page_td.h"
#include "../common/gpu_timer.h"
#include "../common/node_shell.h"
#include "../common/raii_handles.h"
#include "../core/retire_queue.h"
#include "../core/ring_writer.h"
#include "../core/sender_admission.h"
#include "../core/shm_layout.h"
#include "pixel_format_map.h"

class CudaLinkOutTOP : public TD::TOP_CPlusPlusBase {
public:
    CudaLinkOutTOP(const TD::OP_NodeInfo* info, TD::TOP_Context* context);
    ~CudaLinkOutTOP() override;

    // This class owns raw HANDLE/cudaStream_t/IPC resources with a user-declared
    // destructor -- an implicitly-defaulted copy would shallow-copy those and double-free
    // them in ~CudaLinkOutTOP(). TD constructs this class exactly once and never copies or
    // moves it, so deleting all four is correct, not just defensive.
    CudaLinkOutTOP(const CudaLinkOutTOP&) = delete;
    CudaLinkOutTOP& operator=(const CudaLinkOutTOP&) = delete;
    CudaLinkOutTOP(CudaLinkOutTOP&&) = delete;
    CudaLinkOutTOP& operator=(CudaLinkOutTOP&&) = delete;

    void getGeneralInfo(TD::TOP_GeneralInfo* ginfo, const TD::OP_Inputs* inputs, void* reserved1) override;
    void execute(TD::TOP_Output* output, const TD::OP_Inputs* inputs, void* reserved1) override;

    int32_t getNumInfoCHOPChans(void* reserved1) override;
    void getInfoCHOPChan(int32_t index, TD::OP_InfoCHOPChan* chan, void* reserved1) override;
    bool getInfoDATSize(TD::OP_InfoDATSize* infoSize, void* reserved1) override;
    void getInfoDATEntries(int32_t index, int32_t nEntries, TD::OP_InfoDATEntries* entries,
                           void* reserved1) override;

    void getErrorString(TD::OP_String* error, void* reserved1) override;
    void getWarningString(TD::OP_String* warning, void* reserved1) override;
    void getInfoPopupString(TD::OP_String* info, void* reserved1) override;

    void setupParameters(TD::OP_ParameterManager* manager, void* reserved1) override;
    void pulsePressed(const char* name, void* reserved1) override;

private:
    struct InfoTables; // the Info CHOP channels and the Info DAT rows

    // Diffs Active/Ipcmemname/Numslots against their cached values at the top of every
    // execute() -- no push-based parameter-change notification exists in the Custom TOP
    // API, so this is the only way to detect an edit (same approach as
    // CudaLinkInTOP::checkParameterChanges).
    void checkParameterChanges(const TD::OP_Inputs* inputs);

    // Publishes shutdown_flag=1 (if a segment is open), gives the SHM resources back and
    // retires the ring: a later cook, or the destructor, frees it. Called on Active On->Off,
    // on parameter changes that require a fresh session, and from the destructor.
    void teardown();

    // Moves the live ring to myRetired: a receiver can still have it open, so it is freed
    // kIpcCloseGracePeriodMs later. Does nothing without a ring.
    void retireRing();

    // Frees the retired rings whose grace period is over. Never waits for one.
    void freeRetiredRings();

    // The part of teardown() without CUDA calls: shutdown flag, doorbell, zeroed handles, then
    // the mapping, the doorbell and the name are given back. Also for a TOP with a latched
    // fatal error, which keeps its device buffers until the node is deleted.
    void closeSegment();

    // (Re)allocates device buffers/events, exports their IPC handles, creates/re-creates
    // the named SHM mapping + doorbell, and writes the initial header + slot handles +
    // metadata. Called on first cook and whenever resolution/format/numslots changes.
    // Returns false (myNode.error or myNode.warning set) on any allocation/export failure, and when
    // another live sender holds the name.
    bool reallocate(uint32_t width, uint32_t height, const cudalink::out_top::WireFormat& fmt, int numSlots,
                    const char* name);

    // Creates the named segment, or opens the one that an earlier session left, into 'segment',
    // and asks myAdmission again. Returns false (myNode.error set) when it cannot, or when another
    // sender has the name now.
    bool openSegment(const char* name, const cudalink::core::SHMLayout& layout,
                     cudalink::common::ShmViewGuard& segment);

    // Shows the answer of myAdmission: the error or the warning, and the status. True when this
    // TOP may start.
    bool admitted(const cudalink::core::Admission& answer);

    TD::TOP_Context* myContext;
    cudaStream_t myStream = nullptr;

    // Error, warning, status, the fatal error that stops this node, frame count, cook times, log.
    cudalink::common::NodeShell myNode{"Idle", "cudalink_out_top_debug.log"};

    // Cached parameter values for the change-detection diff above.
    bool myFirstCook = true;
    bool myCachedActive = false;
    std::string myCachedIpcmemname;
    int myCachedNumslots = 0;

    // SHM connection state.
    void* myShmHandle = nullptr;      // HANDLE, void* to avoid <windows.h> in the header
    void* myDoorbellHandle = nullptr; // HANDLE
    uint8_t* myShmView = nullptr;
    // Has the name from the first allocation of a session until closeSegment().
    cudalink::core::SenderAdmission myAdmission;
    cudalink::core::SHMLayout myLayout{0};
    uint64_t myVersion = 0;
    uint32_t myWriteIdx = 0;
    // Slot meta of the last publish (Info CHOP / DAT).
    uint64_t myProducerFrame = 0;
    uint32_t myStreamId = 0;
    bool myAllocated = false;

    // Cached geometry/format this allocation was built for -- a change in any of these
    // (or Numslots) triggers reallocate().
    uint32_t myWidth = 0;
    uint32_t myHeight = 0;
    cudalink::core::Metadata myMetadata;

    // Per-slot device resources, sized to myLayout.num_slots() once allocated.
    std::vector<void*> mySlotDevPtrs;
    std::vector<cudaEvent_t> mySlotEvents;

    // Rings that this TOP stopped using, until no receiver can have them open. At most two: a
    // resize runs only when the queue is empty, and a teardown can follow it at once.
    struct RetiredRing {
        std::vector<void*> devPtrs;
        std::vector<cudaEvent_t> events;
    };
    cudalink::core::RetireQueue<RetiredRing> myRetired;

    // Common page path: linear copy of the input for the resize/convert kernel (grows
    // only; freed in teardown), and whether the last cook took that path (Info CHOP).
    cudalink::common::ScratchBuffer myConvertScratch;
    bool myConverted = false;

    // Debug-gated GPU-side timing (see gpu_timer.h): the CPU times in myNode only cover
    // async enqueues, so the actual GPU copy cost (4x bigger on float32) is invisible to them.
    // myIpcTimer brackets the IPC-slot copy + interprocess event-record; myPassTimer brackets
    // the optional
    // pass-through display copy. Both are lazily created on the first Debug-on cook and are
    // slot-independent local events, untouched by reallocate(). When Debug is off, none of
    // this is created or recorded -- the hot path is byte-identical to before.
    cudalink::common::GpuTimerRing myIpcTimer;
    cudalink::common::GpuTimerRing myPassTimer;
    float myGpuIpcUs = 0.0f;
    float myGpuPassUs = 0.0f;
    bool myGpuTimingUnavailable = false; // sticky once-only "timing unavailable" log guard
};
