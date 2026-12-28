// CudaLinkInTOP -- receiver TOP: attaches to a sender's shared-memory segment and imports
// its published texture via zero-copy CUDA IPC.
// opType "Cudalinkin", 0 inputs, TOP_ExecuteMode::CUDA.

#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "CPlusPlus_Common.h"
#include "TOP_CPlusPlusBase.h"

#include "../common/bench_accumulator.h"
#include "../common/cadence_counters.h"
#include "../common/common_page_td.h"
#include "../common/debug_log.h"
#include "../common/gpu_timer.h"
#include "../common/process_watch.h"
#include "../common/raii_handles.h"
#include "../common/sender_directory_win.h"
#include "../core/sender_connection.h"

class CudaLinkInTOP : public TD::TOP_CPlusPlusBase {
public:
    CudaLinkInTOP(const TD::OP_NodeInfo* info, TD::TOP_Context* context);
    ~CudaLinkInTOP() override;

    // This class owns raw HANDLE/cudaStream_t/IPC resources with a user-declared
    // destructor -- an implicitly-defaulted copy would shallow-copy those and double-free
    // them in ~CudaLinkInTOP(). TD constructs this class exactly once and never copies or
    // moves it, so deleting all four is correct, not just defensive.
    CudaLinkInTOP(const CudaLinkInTOP&) = delete;
    CudaLinkInTOP& operator=(const CudaLinkInTOP&) = delete;
    CudaLinkInTOP(CudaLinkInTOP&&) = delete;
    CudaLinkInTOP& operator=(CudaLinkInTOP&&) = delete;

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
    // Fills the Sender menu. TouchDesigner calls it on each frame while a parameter window is open.
    void buildDynamicMenu(const TD::OP_Inputs* inputs, TD::OP_BuildDynamicMenuInfo* info,
                          void* reserved1) override;

private:
    // Parameter-change detection -- the Custom TOP API has no push notification for
    // parameter edits, so this diffs the values we care about against last cook's cache.
    void checkParameterChanges(const TD::OP_Inputs* inputs);

    // Full teardown: closes IPC handles, drops the SHM mapping, resets all connection
    // state to fresh-connect defaults. Called on Active On<->Off transitions and on
    // SHUTDOWN.
    void teardown();

    // teardown() for a producer whose process ended without a shutdown flag. The reason goes
    // to the last_error row of the Info DAT: the status text lasts only one cook.
    void onProducerCrash();

    // Closes only the currently-open IPC mem/event handles (not the SHM mapping itself).
    // Called when the sender started again, before the new handles are opened.
    void closeHandles();

    // Opens the SHM mapping named by 'name' and attaches myConnection to it. Returns false
    // (status set to "Waiting for producer") if the mapping doesn't exist yet, or if its
    // producer crashed and another process still holds it -- normal, retried every cook.
    bool openSHM(const char* name);

    // The answers of the OS for myConnection.
    cudalink::core::SenderOs senderOs();

    // One wait on the producer's publish doorbell, at most 'ms' (Framewaitms, the C4 stutter
    // fix). False when there is no doorbell. See the .cpp definition for the caveats.
    bool waitDoorbell(uint32_t ms);

    // Steps of a cook up to the frame: parameter changes, the SHM mapping, the question to
    // myConnection and the slot handles. Empty when there is nothing to show; the status or
    // myError then says why. After a frame, the handles of its slot are open.
    std::optional<cudalink::core::Look> nextFrame(const TD::OP_Inputs* inputs);

    // Resolves the Common page against the frame that nextFrame() found. Empty when this TOP cannot
    // make that texture; myWarning or myError then says why.
    struct OutputPlan;
    std::optional<OutputPlan> planOutput(TD::TOP_Output* output, const TD::OP_Inputs* inputs);

    // Waits for the sender's event and copies the slot myReadSlot to the output, all on myStream.
    // Each failure sets myError.
    void copyFrame(const OutputPlan& plan, const TD::OP_CUDAArrayInfo& outputInfo);
    // The copy through the resize/convert kernel. 'rowBytes' is one row of the slot.
    void convertSlot(const OutputPlan& plan, size_t rowBytes, cudaArray* target);
    // Reads the last GPU times and says whether this cook records new ones (Debug only).
    bool armGpuTimers();

    // The error text and the status of a cook after myFatal was set.
    void reportLatchedError();
    void logInitNoteOnce();

    // Counts the answer of this cook for the cadence log and channels (Debug only).
    void tallyCadence(const cudalink::core::Look& look);

    // Tells myConnection that the frame of 'look' is on the output, stores its slot meta for the
    // Info CHOP/DAT and counts the write_idx / producer_frame gaps. Call after a successful copy.
    void recordShownFrame(const cudalink::core::Look& look);

    // Opens cudaIpcMemHandle/cudaIpcEventHandle for every slot of myConnection.layout(). Called
    // once for each start of a sender; on failure (myError set) the next frame tries again.
    bool openSlotHandles();

    // Debug-gated diagnostics: the receiver's own transient error badge (e.g. during a
    // sender format/resolution switch) can disappear before it's read, so this gives an
    // opt-in persistent trace. Forwards to myDebugLog, which handles the lazy
    // file-open/gating itself; this wrapper just supplies the current frame number.
    void debugLog(const std::string& msg) { myDebugLog.log(msg, myFrameCount); }

    TD::TOP_Context* myContext;
    cudaStream_t myStream = nullptr;

    // Latched fatal-error flag: set once by the ctor's device/IPC-capability checks or by
    // a CUDALINK_CUDA_CHECK_FATAL failure on the per-frame hot path. Once set,
    // execute() short-circuits every subsequent cook instead of retrying CUDA calls against a
    // stream/context that documented behavior says may now be corrupted for the rest of the
    // process (cudaDeviceReset() is NOT an option here -- it destroys all CUDA resources in
    // this process, which would also kill TD's own CUDA state).
    bool myFatal = false;
    // The error that set myFatal: the ctor reason, or the hot-path error, taken on the first
    // latched cook from myError (or from myLastError when getErrorString() already moved it).
    // Shown in the latch message and in last_error.
    std::string myFatalError;

    // Cached parameter values for the change-detection diff above.
    bool myFirstCook = true;
    bool myCachedActive = false;
    std::string myCachedIpcmemname; // the name in use: mySelectedSender, else Ipcmemname

    // The sender selected in the menu at the last cook; empty for none. buildDynamicMenu() must
    // not read the parameter itself: it can be empty there, and the field then shows no text.
    std::string mySelectedSender;
    // The list for the menu, read at most every kSenderListMs.
    std::vector<cudalink::common::SenderInfo> mySenders;
    uint64_t mySendersReadAt = 0; // GetTickCount64(); 0: not read yet

    // SHM connection state.
    void* myShmHandle = nullptr; // HANDLE, void* to avoid <windows.h> in the header

    // Producer's publish doorbell (named auto-reset event, "Local\cudalink_db_<Ipcmemname>"),
    // opened lazily by waitDoorbell() on the first Framewaitms-enabled NoFrame cook and
    // held until teardown(). The name depends only on Ipcmemname, so it deliberately survives
    // VERSION_CHANGED (closeHandles()) -- a restarted producer re-creates/reuses the same
    // named object. HANDLE as void*, same convention as myShmHandle.
    void* myDoorbellHandle = nullptr;
    uint8_t* myShmView = nullptr;
    // The producer's process: tells a crash, which leaves no shutdown flag. myConnection says
    // which process to watch.
    cudalink::common::ProcessWatch myProducerWatch;
    int myFrameWaitMs = 0; // Framewaitms of this cook
    // What this TOP knows of its sender: layout, version, the last frame shown.
    cudalink::core::SenderConnection myConnection{senderOs()};

    // Per-slot IPC resources, one for each slot of myConnection.layout() once handles are open.
    std::vector<void*> mySlotDevPtrs;
    std::vector<cudaEvent_t> mySlotEvents;

    // Common page path: linear target frame for the resize/convert kernel (grows only;
    // freed in teardown), and whether the last cook took that path (Info CHOP).
    cudalink::common::ScratchBuffer myConvertScratch;
    bool myConverted = false;

    // Status/error/warning surfaces.
    std::string myError;
    std::string myWarning;
    std::string myStatus = "Waiting for producer";

    // Sticky last-error capture (live-test finding: cookEveryFrame=true clears myError
    // every ~16ms, so a real one-cook error's badge -- e.g. during the sender's
    // VERSION_CHANGED window -- vanishes before it can be read). Updated only in
    // getErrorString() -- never auto-cleared, only overwritten.
    std::string myLastError;
    uint64_t myLastErrorFrame = 0;

    // Non-fatal diagnostic from CudaDeviceSession's ctor-time probe (skipped/failed IPC
    // capability query, WDDM/TCC support-envelope note, ...). Persists for the lifetime of
    // this instance (unlike myError/myWarning) so it stays reachable via the init_note Info
    // DAT row even long after the one-time debugLog() emission on the first cook.
    std::string myInitNote;
    bool myInitNoteLogged = false;

    // Debug-gated diagnostics (see debugLog()). Enabled state is refreshed once per cook
    // from Parameters::evalDebug() so other methods don't need OP_Inputs threaded through.
    cudalink::common::DebugLogger myDebugLog{"cudalink_in_top_debug.log"};

    // Stats (Info CHOP channels): frames, cook_us, copy_us, write_idx/read_slot,
    // ipc_version, and num_slots (a read-only receiver-side display -- surfaced here, not
    // as a parameter, since the Custom TOP API has no mechanism for a plugin to write a
    // parameter's displayed value).
    uint64_t myFrameCount = 0;
    float myCookUs = 0.0f;
    float myCopyUs = 0.0f;

    // myCopyUs measures only the wait-event + D2D-copy enqueue inside the CUDA-ops
    // bracket; myBeginUs/myEndUs separately time entering/leaving that bracket
    // (beginCUDAOperations()/endCUDAOperations()) so the two costs can be told apart.
    float myBeginUs = 0.0f;
    float myEndUs = 0.0f;

    // Periodic bench-log accumulator (Debug-gated, reported every 97 frames -- mirrors
    // CudaLinkOutTOP's cadence so sender and receiver logs line up for a side-by-side
    // comparison). Shared with CudaLinkOutTOP (see bench_accumulator.h).
    cudalink::common::BenchAccumulator myBench;

    // Debug-gated GPU-side timing (see gpu_timer.h). myWaitTimer brackets the
    // cudaStreamWaitEvent on the producer's interprocess ready-event -- event_wait_us is
    // how long that wait actually stalled this stream on the GPU, i.e. how late the
    // producer's event fired (the receiver-visible stutter suspect that no CPU-side channel
    // can see). myCopyTimer brackets the D2D copy into the output array (gpu_copy_us).
    // Both are lazily created on the first Debug-on cook; local, slot-independent events,
    // unrelated to the imported interprocess mySlotEvents (which disable timing).
    cudalink::common::GpuTimerRing myWaitTimer;
    cudalink::common::GpuTimerRing myCopyTimer;
    float myEventWaitUs = 0.0f;
    float myGpuCopyUs = 0.0f;
    bool myGpuTimingUnavailable = false; // sticky once-only "timing unavailable" log guard

    // Debug-gated frame-cadence tally (see cadence_counters.h): counts every classified
    // cook -- including the NoFrame/VersionChanged early returns that BenchAccumulator never
    // sees -- because a NoFrame cook re-displays the previous texture (a repeat frame, the
    // visible-stutter mechanism the timing channels can't show). The running totals feed the
    // noframe_count/version_changed_count Info CHOP channels.
    cudalink::common::CadenceCounters myCadence;
    uint64_t myTotalNoFrame = 0;
    uint64_t myTotalVersionChanged = 0;

    // Session-lifetime count of doorbell-rescued frames: cooks initially classified NoFrame
    // that the doorbell wait converted into a fresh NewFrame within the Framewaitms budget
    // (each one a repeat frame the viewer never saw). Debug-gated increments, mirroring
    // myTotalNoFrame; feeds the rescued_count Info CHOP channel.
    uint64_t myTotalRescued = 0;

    uint32_t myReadSlot = 0;

    // Slot meta of the frame on the output (Info CHOP / DAT), set by recordShownFrame() after a
    // successful copy. The gap counters are session-lifetime, like myTotalNoFrame.
    uint64_t myProducerFrame = 0;
    uint64_t mySourceTimestampUs = 0;
    uint32_t myStreamId = 0;
    float myLatencyUs = 0.0f;
    uint64_t myFrameGapCount = 0;
    uint64_t myProducerSkipCount = 0;

    // Framewaitms guard: the session count of no-frame cooks that skipped the wait because it
    // could not succeed.
    uint64_t myFrameWaitSkipCount = 0;
};
