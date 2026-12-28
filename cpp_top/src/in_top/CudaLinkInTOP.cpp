#include "CudaLinkInTOP.h"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <algorithm>
#include <windows.h>

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <utility>

#include "Parameters.h"
#include "pixel_format_map.h"
#include "../common/cuda_check.h"
#include "../common/common_page_td.h"
#include "../common/info_page.h"
#include "../common/resize_convert.h"
#include "../core/common_page.h"
#include "../core/doorbell_name.h"
#include "../core/pixel_codec.h"
#include "../out_top/pixel_format_map.h" // OP_PixelFormat -> wire tuple, for the Common target
#include "../common/cuda_device_session.h"
#include "../common/cuda_op_scope.h"
#include "../common/raii_handles.h"
#include "../common/clock.h"
#include "../common/win_util.h"
#include "../core/frame_step.h"

using cudalink::common::asHandle;
using cudalink::common::now_seconds;
using cudalink::common::widen;
using cudalink::core::Attached;
using cudalink::core::Look;
using cudalink::core::Metadata;
using cudalink::core::SHMLayout;
using cudalink::core::SlotState;
using cudalink::core::info_chop_counter;
using cudalink::core::kSameProcessMessage;

namespace {
// Names the Info CHOP/DAT counts returned by getNumInfoCHOPChans()/getInfoDATSize() --
// must stay in sync with the number of `case` labels / index branches in
// getInfoCHOPChan()/getInfoDATEntries() below.
constexpr int32_t kNumInfoCHOPChans = 20; // frames, cook_us, copy_us, begin_us, end_us, write_idx, read_slot,
                                          // num_slots, event_wait_us, gpu_copy_us, noframe_count,
                                          // version_changed_count, rescued_count,
                                          // producer_frame, stream_id, latency_us, frame_gap_count,
                                          // producer_skip_count, frame_wait_skipped, converted
constexpr int32_t kNumOwnInfoDATRows = 7; // ipc_version, status, last_error, last_error_frame, init_note,
                                          // producer_frame, source_timestamp_us
// ... then the shared version and build rows (info_page.h).
constexpr int32_t kNumInfoDATRows = kNumOwnInfoDATRows + cudalink::common::kNumBuildInfoDATRows;

// The Sender menu reads the sender directory at most this often: TouchDesigner asks for the
// menu on each frame. The .tox Receiver has the same limit (_SENDER_MENU_READ_S).
constexpr uint64_t kSenderListMs = 250;

// CUDA IPC cannot open a handle in the process that exported it. Probed 2026-11-16 (runtime
// 12.8, driver 13.05, RTX 4090): cudaIpcOpenMemHandle and cudaIpcOpenEventHandle on own-process
// handles both return cudaErrorDeviceUninitialized (201, "invalid device context"). The error is
// not sticky. The In TOP always opens with a current context (CudaDeviceSession), so 201 here
// names the same-process case; the raw status name stays in the message. Since v0.6 the
// sender_pid header field catches this case first (SenderConnection::look); 201 is the
// fallback only for a sender that writes sender_pid 0 (unknown). With a known, different
// sender_pid, 201 is a real context error and keeps the generic message.
//
// Like CUDALINK_CUDA_CHECK_BOOL (same "(file:line)" suffix), but turns status 201 into
// kSameProcessMessage when the sender's PID is unknown. 'line' is the call site's __LINE__.
bool checkIpcOpen(cudaError_t status, const char* call, bool senderPidUnknown, int line, std::string& err) {
    if (status == cudaSuccess) {
        return true;
    }
    (void)cudaGetLastError(); // clear the non-sticky error so later calls do not report it
    const std::string where = std::string(" (") + __FILE__ + ":" + std::to_string(line) + ")";
    if (status == cudaErrorDeviceUninitialized && senderPidUnknown) {
        err = std::string(kSameProcessMessage) + " (" + call + ": " + cudaGetErrorName(status) + ")" + where;
    } else {
        err = std::string(call) + " failed: " + cudaGetErrorString(status) + where;
    }
    return false;
}
} // namespace

extern "C" {

DLLEXPORT
void FillTOPPluginInfo(TD::TOP_PluginInfo* info) {
    if (!info->setAPIVersion(TD::TOPCPlusPlusAPIVersion)) return;

    info->executeMode = TD::TOP_ExecuteMode::CUDA;

    TD::OP_CustomOPInfo& customInfo = info->customOPInfo;
    customInfo.opType->setString("Cudalinkin");
    customInfo.opLabel->setString("CUDA Link In");
    customInfo.opIcon->setString("CLI");
    customInfo.authorName->setString("forkni");
    customInfo.authorEmail->setString("forkni@gmail.com");
    // Operator Help button.
    cudalink::common::setOpHelpUrl(customInfo, "in-top-parameters");

    customInfo.minInputs = 0;
    customInfo.maxInputs = 0;

    // Required alongside cookEveryFrame=true (getGeneralInfo) or every-frame cooking
    // never kick-starts for a node with no inputs and nothing initially viewing it.
    customInfo.cookOnStart = true;

    // 2: Info page added (Semverversion/Semverbuild/Semverauthor/Semvershowhelp).
    // 3: Semverversion/Semverbuild removed (a saved value hid the loaded build); version and
    //    build moved to the Info page header label and the Info DAT.
    // 4: Sender added. An older DLL does not have it and connects to Ipcmemname.
    customInfo.minorVersion = 4;
}

DLLEXPORT
TD::TOP_CPlusPlusBase* CreateTOPInstance(const TD::OP_NodeInfo* info, TD::TOP_Context* context) {
    // A std::bad_alloc (or any other exception) out of the constructor must not cross the
    // ABI back into TD -- report failure as null rather than let it propagate.
    try {
        return new CudaLinkInTOP(info, context);
    } catch (...) {
        return nullptr;
    }
}

DLLEXPORT
void DestroyTOPInstance(TD::TOP_CPlusPlusBase* instance, TD::TOP_Context* context) {
    // static_cast, not a C-style cast -- this is a safe downcast to the concrete type
    // CreateTOPInstance actually returned.
    delete static_cast<CudaLinkInTOP*>(instance);
}

} // extern "C"

CudaLinkInTOP::CudaLinkInTOP(const TD::OP_NodeInfo*, TD::TOP_Context* context) : myContext(context) {
    // Device alignment + IPC-capability probe + stream creation is shared with
    // CudaLinkOutTOP (see cuda_device_session.h) -- the receiver has no need for a
    // priority stream (no Python-exporter-parity concern on this side), hence false here.
    const cudalink::common::CudaDeviceSession session(context, /*highPriorityStream=*/false);
    myStream = session.stream;
    myError = session.error;
    myFatal = session.fatal;
    if (myFatal) {
        myFatalError = session.error;
    }
    myInitNote = session.note;
}

CudaLinkInTOP::~CudaLinkInTOP() {
    // A destructor is implicitly noexcept -- anything escaping here (e.g. a std::string
    // std::bad_alloc from teardown()'s debugLog()/myError plumbing) would call
    // std::terminate() and crash the whole TD host process, not just this plugin. Same ABI
    // fence discipline as the other catch (...) sites in this file.
    try {
        teardown();
        if (myStream) {
            cudaStreamDestroy(myStream);
        }
    } catch (...) { // NOLINT(bugprone-empty-catch) -- deliberate ABI fence, see comment above
    }
}

void CudaLinkInTOP::getGeneralInfo(TD::TOP_GeneralInfo* ginfo, const TD::OP_Inputs*, void*) {
    // The producer is external to TD; nothing in TD's dependency graph (no inputs, no
    // changing parameters most cooks) would otherwise trigger a re-cook when a new
    // frame arrives. Must poll every frame while Active.
    ginfo->cookEveryFrame = true;
}

void CudaLinkInTOP::setupParameters(TD::OP_ParameterManager* manager, void*) {
    // Parameters::setup() builds parameter strings; a std::bad_alloc must not cross the ABI
    // back into TD.
    try {
        Parameters::setup(manager);
        cudalink::common::appendInfoPage(manager, "CudaLinkInTOP");
    } catch (...) { // NOLINT(bugprone-empty-catch) -- deliberate ABI fence, see comment above
    }
}

// ---------------------------------------------------------------------------
// Parameter-change detection -- the Custom TOP API has no push notification for
// parameter edits, so this diffs the values we care about against last cook's cache.
// ---------------------------------------------------------------------------

void CudaLinkInTOP::pulsePressed(const char* name, void*) {
    cudalink::common::handleInfoPulse(name);
}

void CudaLinkInTOP::buildDynamicMenu(const TD::OP_Inputs*, TD::OP_BuildDynamicMenuInfo* info, void*) {
    if (std::strcmp(info->name, SenderName) != 0) {
        return;
    }
    const uint64_t now = GetTickCount64();
    if (mySendersReadAt == 0 || now - mySendersReadAt >= kSenderListMs) {
        mySenders = cudalink::common::list_senders();
        mySendersReadAt = now;
    }
    info->addMenuEntry(kNoSender, kNoSenderLabel);
    bool selectedListed = mySelectedSender.empty();
    for (const cudalink::common::SenderInfo& sender : mySenders) {
        const bool selected = sender.name == mySelectedSender;
        const bool own = sender.pid == GetCurrentProcessId();
        if (own && !selected) {
            continue; // CUDA IPC does not work inside one process
        }
        const std::string label =
            sender.name +
            (own ? std::string(" (in this process)")
                 : " (" + sender.program + " " + std::to_string(sender.pid) + ", " +
                       std::to_string(sender.width) + "x" + std::to_string(sender.height) + ")");
        info->addMenuEntry(sender.name.c_str(), label.c_str());
        selectedListed = selectedListed || selected;
    }
    if (!selectedListed) {
        info->addMenuEntry(mySelectedSender.c_str(), (mySelectedSender + " (not running)").c_str());
    }
}

void CudaLinkInTOP::checkParameterChanges(const TD::OP_Inputs* inputs) {
    cudalink::common::greyInfoPage(inputs);
    const bool active = Parameters::evalActive(inputs);
    mySelectedSender = Parameters::evalSender(inputs);
    inputs->enablePar(IpcmemnameName, mySelectedSender.empty());
    std::string ipcmemname = mySelectedSender;
    if (ipcmemname.empty()) {
        const char* typed = Parameters::evalIpcmemname(inputs);
        ipcmemname = typed ? typed : "";
    }

    // Refreshed once per cook so other methods pick up the current Debug toggle
    // without needing OP_Inputs threaded through (mirrors the sender side).
    myDebugLog.setEnabled(Parameters::evalDebug(inputs));

    if (myFirstCook) {
        myCachedActive = active;
        myCachedIpcmemname = ipcmemname;
        myFirstCook = false;
        return;
    }

    // Active edge (either direction): full teardown. Off->On must behave as a fresh
    // connection, never resuming stale state; On->Off must free everything immediately.
    if (active != myCachedActive) {
        teardown();
    }
    // The name changed while running: drop the current connection so step 1 attempts
    // the new name this very cook (mirrors request_immediate_reconnect() -- there is no
    // backoff timer here to reset, since a Custom TOP's execute() already retries every
    // cook, unlike Python's exponential-backoff retry state machine).
    else if (ipcmemname != myCachedIpcmemname) {
        teardown();
    }

    myCachedActive = active;
    myCachedIpcmemname = ipcmemname;
}

// ---------------------------------------------------------------------------
// Teardown / handle lifecycle
// ---------------------------------------------------------------------------

void CudaLinkInTOP::closeHandles() {
    for (auto* devPtr : mySlotDevPtrs) {
        if (devPtr) {
            // Non-fatal: closeHandles()/teardown() must run to completion and reset state
            // regardless of a single slot's cleanup failure. Logged only (Debug-gated) so a
            // stuck/corrupted handle doesn't silently vanish, but myError is never latched
            // here -- this is not actionable by the user, and latching would block the
            // state reset that follows.
            const cudaError_t err = cudaIpcCloseMemHandle(devPtr);
            if (err != cudaSuccess) {
                debugLog(std::string("closeHandles: cudaIpcCloseMemHandle failed: ") +
                         cudaGetErrorString(err));
            }
        }
    }
    mySlotDevPtrs.clear();
    for (auto* evt : mySlotEvents) {
        if (evt) {
            const cudaError_t err = cudaEventDestroy(evt);
            if (err != cudaSuccess) {
                debugLog(std::string("closeHandles: cudaEventDestroy failed: ") + cudaGetErrorString(err));
            }
        }
    }
    mySlotEvents.clear();
}

void CudaLinkInTOP::teardown() {
    debugLog("teardown: begin");
    myConvertScratch.release();
    myConverted = false;
    closeHandles();
    myConnection.detach(); // before the unmap: it holds the view
    if (myShmView) {
        UnmapViewOfFile(myShmView);
        myShmView = nullptr;
    }
    if (myShmHandle) {
        CloseHandle(asHandle(myShmHandle));
        myShmHandle = nullptr;
    }
    if (myDoorbellHandle) {
        CloseHandle(asHandle(myDoorbellHandle));
        myDoorbellHandle = nullptr;
    }
    myStatus = "Waiting for producer";
    debugLog("teardown: complete");
}

void CudaLinkInTOP::onProducerCrash() {
    teardown();
    myStatus = "Producer exited";
    myLastError = "the producer's process ended without a clean close (crash or forced end)";
    myLastErrorFrame = myFrameCount;
    debugLog("ERROR: " + myLastError);
}

// This function's CUDA calls (cudaIpcOpenMemHandle, cudaEventCreate, cudaIpcOpenEventHandle)
// never touch a TD-owned Vulkan-interop cudaArray, so they don't need a
// begin/endCUDAOperations() bracket -- same reasoning and same primary-source confirmation
// (TD's vendored CudaTOP sample) as documented at CudaLinkOutTOP.cpp's reallocate().
// copyFrame() (the actual interop copy) is the only place that needs -- and has -- the
// bracket.
bool CudaLinkInTOP::openSHM(const char* name) {
    // widen() is a naive byte-widening, not a general UTF-8 decoder -- correct for the
    // ASCII SHM names this protocol uses in practice (matches Python's CreateFileMapping
    // tagname verbatim-and-unprefixed contract). Shared with CudaLinkOutTOP (win_util.h).
    HANDLE h = OpenFileMappingW(FILE_MAP_ALL_ACCESS, FALSE, widen(name).c_str());
    if (!h) {
        myStatus = "Waiting for producer";
        return false;
    }
    // Map generously; the mapping size is not stored anywhere on the wire, so Python
    // attachers observe a page-rounded size and this side does the same by mapping 0 bytes
    // (maps the whole underlying section).
    void* v = MapViewOfFile(h, FILE_MAP_ALL_ACCESS, 0, 0, 0);
    if (!v) {
        CloseHandle(h);
        myError = "MapViewOfFile failed";
        return false;
    }
    // From here on, every remaining failure path below returns through this guard's
    // destructor instead of a hand-duplicated UnmapViewOfFile+CloseHandle pair (see
    // src/common/raii_handles.h).
    cudalink::common::ShmViewGuard guard(h, static_cast<uint8_t*>(v));

    // Query the mapping's actual accessible size (same technique Python attachers use --
    // the mapping size is not stored anywhere on the wire). The connection checks the slot
    // count against it: named SHM is attachable by any process that knows the name, so its
    // contents are untrusted input.
    MEMORY_BASIC_INFORMATION mbi{};
    if (VirtualQuery(guard.view(), &mbi, sizeof(mbi)) == 0) {
        myError = "VirtualQuery failed";
        return false;
    }

    const Attached attached = myConnection.attach(guard.view(), mbi.RegionSize);
    myError = attached.error;
    if (attached.state == Attached::State::Waiting) {
        myStatus = "Waiting for producer";
    }
    if (attached.state != Attached::State::Connected) {
        return false;
    }
    myShmHandle = guard.mapping();
    myShmView = guard.view();
    guard.release(); // ownership transferred to myShmHandle/myShmView above
    return true;
}

// The answers for myConnection. TD never moves this object, so the functions can hold 'this'.
cudalink::core::SenderOs CudaLinkInTOP::senderOs() {
    return {
        .own_pid = GetCurrentProcessId(),
        .watch = [this](uint32_t pid) { myProducerWatch = cudalink::common::ProcessWatch(pid); },
        .exited = [this] { return myProducerWatch.exited(); },
        .wait_publish = [this](uint32_t ms) { return waitDoorbell(ms); },
        .now_s = now_seconds,
    };
}

// ---------------------------------------------------------------------------
// C4 stutter fix: bounded doorbell wait on NoFrame cooks (Framewaitms, default 3 ms).
//
// Root cause being addressed: producer and receiver TD processes both cook vsync-locked at
// the same rate, so the publish-vs-read phase offset inside each display frame is
// quasi-stationary. When the producer's publish lands just *after* this cook's
// read of the segment, ordinary ms-level jitter flips the classification between repeat
// and skip cook after cook -- a continuous judder that a producer restart re-rolls
// (live-confirmed 2026-07-06: noframe_ratio 9-31% on 32F dropped to 0.000 across 8
// consecutive windows after re-enabling the producer). Waiting a few ms for the publish
// doorbell converts those repeats into slightly-later fresh frames, which is phase-immune.
//
// The loop is SenderConnection::wait_for_fresh_frame(). This TOP gives it one wait on the
// doorbell, waitDoorbell(). Caveats, all deliberate:
// - The doorbell is an auto-reset event, so a stale signal from a publish this side already
//   consumed can wake the wait spuriously; the loop reads the segment after every wake and
//   re-waits with the remaining budget.
// - Auto-reset also wakes exactly ONE waiter: a second consumer of the same Ipcmemname (a
//   second In TOP, or a Python consumer with CUDALINK_DOORBELL) can take the signal this TOP
//   waits for. The wait therefore runs in slices of kFrameWaitSliceMs (1 ms) and reads the
//   segment after each, so a lost signal costs at most one slice, not the budget.
// - Default 3 ms: the real budget of the Phase 5 sync-kit setting (old "4", which truncated
//   to ~3 ms; 0.19 % mismatches). 2026-11-17 dev-box sweeps, 1280x720: duplicates 4-6 % at 0
//   -> about 1 % at 3. The cost depends on the A/B phase: a read just before the publish
//   waits for it (mean cook 0.2-1.3 ms at 3-4 ms). 0 turns the wait off.
// - This blocks TD's cook thread for up to waitMs (<= kFramewaitMax, 8 ms) -- the entire
//   point of the fix: trade a bounded CPU wait for a fresh frame instead of a repeat.
// - Guard (cadence_wait_useful, core/frame_wait.h): the wait is skipped when the next
//   publish is not expected within the budget (a sender slower than this TOP, for example a
//   30 fps camera into 60 fps) or the sender is paused. Counted in frame_wait_skipped.
// ---------------------------------------------------------------------------

void CudaLinkInTOP::recordShownFrame(const Look& look) {
    using cudalink::core::FrameStep;
    const FrameStep step = myConnection.shown(look);
    if (step == FrameStep::FrameGap) {
        ++myFrameGapCount;
    } else if (step == FrameStep::ProducerSkip) {
        ++myProducerSkipCount;
    }
    const cudalink::core::SlotMeta& meta = look.meta;
    myProducerFrame = meta.producer_frame;
    mySourceTimestampUs = meta.source_timestamp_us;
    myStreamId = meta.stream_id;
    myLatencyUs =
        meta.host_timestamp > 0.0 ? static_cast<float>((now_seconds() - meta.host_timestamp) * 1e6) : 0.0f;
}

bool CudaLinkInTOP::waitDoorbell(uint32_t ms) {
    // Lazy open, retried on every waiting cook until the producer has created the event
    // (CudaLinkOutTOP::reallocate() creates it before its first commit_version; a producer
    // DLL predating the doorbell never will, in which case this stays null and the classic
    // instant-repeat path below is preserved). The producer builds the name with the same
    // function (core/doorbell_name.h).
    if (!myDoorbellHandle) {
        const std::wstring wDoorbell = cudalink::core::doorbell_event_name(myCachedIpcmemname.c_str());
        myDoorbellHandle = OpenEventW(SYNCHRONIZE, FALSE, wDoorbell.c_str());
        if (myDoorbellHandle) {
            debugLog("doorbell opened (Framewaitms=" + std::to_string(myFrameWaitMs) + ")");
        }
    }
    if (!myDoorbellHandle) {
        return false;
    }
    // WAIT_OBJECT_0: the doorbell rang. WAIT_TIMEOUT: the time ran out, but another consumer may
    // have taken the signal. WAIT_FAILED / WAIT_ABANDONED: give up until the next cook.
    const DWORD wake = WaitForSingleObject(asHandle(myDoorbellHandle), static_cast<DWORD>(ms));
    return wake == WAIT_OBJECT_0 || wake == WAIT_TIMEOUT;
}

bool CudaLinkInTOP::openSlotHandles() {
    // Nothing is open here, unless an exception ended the cook that saw the restart before it
    // closed the old handles.
    closeHandles();
    const SHMLayout& layout = myConnection.layout();
    const uint32_t numSlots = layout.num_slots();
    const bool senderPidUnknown = myConnection.sender_pid() == 0;

    // Build into local guards first and only commit to the class members
    // (mySlotDevPtrs/mySlotEvents) on full-loop success. Previously
    // this loop wrote straight into the class members via .assign(), so a mid-loop
    // CUDALINK_CUDA_CHECK_BOOL failure (e.g. slot 2 of 4) left slots 0-1's already-opened IPC
    // imports dangling in the members -- silently leaked on the next retry's .assign()
    // overwrite. Local guards make that leak structurally impossible: on early return here,
    // every guard already constructed in newDevPtrs/newEvents destructs and closes its handle.
    std::vector<cudalink::common::CudaIpcMemGuard> newDevPtrs(numSlots);
    std::vector<cudalink::common::CudaEventGuard> newEvents(numSlots);

    for (uint32_t slot = 0; slot < numSlots; ++slot) {
        cudaIpcMemHandle_t memHandle;
        std::memcpy(&memHandle, myShmView + layout.mem_handle_offset(slot), sizeof(memHandle));
        void* rawDevPtr = nullptr;
        if (!checkIpcOpen(cudaIpcOpenMemHandle(&rawDevPtr, memHandle, cudaIpcMemLazyEnablePeerAccess),
                          "cudaIpcOpenMemHandle", senderPidUnknown, __LINE__, myError)) {
            return false;
        }
        newDevPtrs[slot].reset(rawDevPtr);

        cudaIpcEventHandle_t eventHandle;
        std::memcpy(&eventHandle, myShmView + layout.event_handle_offset(slot), sizeof(eventHandle));
        cudaEvent_t rawEvent = nullptr;
        if (!checkIpcOpen(cudaIpcOpenEventHandle(&rawEvent, eventHandle), "cudaIpcOpenEventHandle",
                          senderPidUnknown, __LINE__, myError)) {
            return false;
        }
        newEvents[slot].reset(rawEvent);
    }

    mySlotDevPtrs.clear();
    mySlotDevPtrs.reserve(newDevPtrs.size());
    for (auto& guard : newDevPtrs) {
        mySlotDevPtrs.push_back(guard.release());
    }
    mySlotEvents.clear();
    mySlotEvents.reserve(newEvents.size());
    for (auto& guard : newEvents) {
        mySlotEvents.push_back(guard.release());
    }
    return true;
}

void CudaLinkInTOP::tallyCadence(const Look& look) {
    using Kind = cudalink::common::CadenceCounters::Kind;
    if (!myDebugLog.enabled()) {
        return;
    }
    if (look.seen == SlotState::NewFrame) {
        if (look.rescued) {
            ++myTotalRescued;
        }
        myCadence.tally(look.rescued ? Kind::Rescued : Kind::NewFrame, myFrameCount, myDebugLog);
    } else if (look.seen == SlotState::VersionChanged) {
        ++myTotalVersionChanged;
        myCadence.tally(Kind::VersionChanged, myFrameCount, myDebugLog);
    } else if (look.state == Look::State::Nothing) {
        // The previous output persists -- exactly a repeat frame at the display. A rising
        // noframe_ratio in the cadence log is the signature of a producer running below
        // display rate (stutter hypothesis H3/H4), invisible to every timing channel because
        // this cook does no CUDA work at all.
        ++myTotalNoFrame;
        myCadence.tally(Kind::NoFrame, myFrameCount, myDebugLog);
    }
}

void CudaLinkInTOP::logInitNoteOnce() {
    if (myInitNoteLogged) {
        return;
    }
    myInitNoteLogged = true;
    if (!myInitNote.empty()) {
        debugLog("init: " + myInitNote);
    }
}

std::optional<Look> CudaLinkInTOP::nextFrame(const TD::OP_Inputs* inputs) {
    // Cached-diff parameter-change detection (no push notification exists).
    checkParameterChanges(inputs);

    // One-time emission of the ctor's device-session diagnostic (skipped/failed IPC
    // capability probe, WDDM/TCC support-envelope note, ...). myDebugLog isn't enabled
    // yet at construction time (the Debug toggle is only readable via OP_Inputs, which
    // the ctor doesn't have), so this is deferred to the first cook, right after
    // checkParameterChanges() has refreshed myDebugLog's enabled state above. myInitNote
    // itself is left intact (not cleared) so it stays reachable via the init_note Info
    // DAT row for the rest of this instance's lifetime.
    logInitNoteOnce();

    // Active gate + SHM open (retried every cook -- no backoff needed for a per-cook-polled
    // Custom TOP).
    if (!Parameters::evalActive(inputs)) {
        myStatus = "Idle";
        return std::nullopt;
    }
    if (!myConnection.attached() && !openSHM(myCachedIpcmemname.c_str())) {
        return std::nullopt;
    }

    myFrameWaitMs = Parameters::evalFramewaitms(inputs);
    const Look look = myConnection.look(myFrameWaitMs);
    if (look.wait_skipped) {
        ++myFrameWaitSkipCount;
    }
    tallyCadence(look);
    if (look.seen == SlotState::VersionChanged) {
        debugLog("VERSION_CHANGED: new_version=" + std::to_string(myConnection.version()));
        closeHandles();
    }
    switch (look.state) {
        case Look::State::Closed:
            teardown();
            myStatus = "Producer exited";
            return std::nullopt;
        case Look::State::Crashed:
            onProducerCrash();
            return std::nullopt;
        case Look::State::Refused:
            myError = look.error;
            return std::nullopt;
        case Look::State::Nothing:
        case Look::State::Frame:
            break;
    }
    if (look.open_handles) {
        if (!openSlotHandles()) {
            return std::nullopt; // myError already set
        }
        myConnection.handles_opened(look);
    }
    return look.state == Look::State::Frame ? std::optional<Look>(look) : std::nullopt;
}

// The output texture of one cook, from the frame on the wire and the Common page.
struct CudaLinkInTOP::OutputPlan {
    cudalink::core::Size2 wireSize;
    TD::OP_PixelFormat wireFormat = TD::OP_PixelFormat::Invalid;
    cudalink::core::Size2 outSize;
    cudalink::core::Aspect2 aspect;
    TD::OP_PixelFormat targetFormat = TD::OP_PixelFormat::Invalid;
    cudalink::out_top::WireFormat targetWire;
    bool convert = false; // the copy goes through the resize/convert kernel
    bool bilinear = false;
};

std::optional<CudaLinkInTOP::OutputPlan> CudaLinkInTOP::planOutput(TD::TOP_Output* output,
                                                                   const TD::OP_Inputs* inputs) {
    const Metadata& metadata = myConnection.metadata();
    const TD::OP_PixelFormat pixelFormat = cudalink::in_top::mapToPixelFormat(metadata);
    if (pixelFormat == TD::OP_PixelFormat::Invalid) {
        myWarning = "unsupported pixel format on wire (kind=" + std::to_string(metadata.format_kind) +
                    " bits=" + std::to_string(metadata.bits_per_comp) +
                    " flags=" + std::to_string(metadata.flags) + ")";
        return std::nullopt;
    }

    // The Common page. This TOP has no TOP input, so TD resolves "Use Input"
    // and the relative modes against a 127x127 placeholder (Phase 0 probe). Resolve
    // them against the wire frame here (core/common_page.h); take TD's suggested desc
    // only where it does not depend on an input: Custom / Parameter Panel sizes, a
    // custom aspect, an explicit Pixel Format.
    TD::OP_TextureDesc suggested;
    output->getSuggestedOutputDesc(&suggested, nullptr);
    const cudalink::core::Size2 wireSize{metadata.width, metadata.height};
    const cudalink::core::ResMode resMode =
        cudalink::core::parse_res_mode(inputs->getParString("outputresolution"));
    cudalink::core::Size2 box{};
    if (resMode == cudalink::core::ResMode::Fit || resMode == cudalink::core::ResMode::Limit) {
        // The Resolution tuplet: getParInt("resolutionw") does not exist for a plugin
        // (probe); the tuplet name with an index does.
        box.w = static_cast<uint32_t>(std::max(1, inputs->getParInt("resolution", 0)));
        box.h = static_cast<uint32_t>(std::max(1, inputs->getParInt("resolution", 1)));
    }
    const cudalink::core::Size2 outSize =
        cudalink::core::resolve_size(resMode, wireSize, box, {suggested.width, suggested.height});
    const cudalink::core::Aspect2 aspect = cudalink::core::resolve_aspect(
        cudalink::core::parse_aspect_mode(inputs->getParString("outputaspect")), outSize,
        {static_cast<float>(wireSize.w), static_cast<float>(wireSize.h)},
        {suggested.aspectX, suggested.aspectY});
    const char* formatName = inputs->getParString("format");
    // Use Input: the format of the source texture. The .tox Sender sends a 16-bit float TOP
    // as float32, and the kernel below makes it 16-bit again without a loss.
    const TD::OP_PixelFormat sourceFormat = cudalink::in_top::mapToSourceFormat(metadata);
    TD::OP_PixelFormat targetFormat = sourceFormat;
    if (formatName != nullptr && std::strcmp(formatName, "useinput") != 0 &&
        suggested.pixelFormat != TD::OP_PixelFormat::Invalid) {
        targetFormat = suggested.pixelFormat;
    }
    const cudalink::out_top::WireFormat targetWire = cudalink::out_top::mapFromPixelFormat(targetFormat);
    if (!targetWire.supported) {
        myError = std::string("Common page Pixel Format ") + cudalink::common::pixelFormatName(targetFormat) +
                  " is not supported by this TOP; pick another Pixel Format";
        return std::nullopt;
    }
    const bool convert = !(outSize == wireSize) || targetFormat != pixelFormat;
    myConverted = convert;
    // The Common Pixel Format defaults to rgba8fixed on a new node, so a float stream is
    // converted unless the user picks Use Input: say so (a BGRA <-> RGBA swap loses
    // nothing and gets no warning, and so does the choice of the frame data's own format).
    if (targetFormat != pixelFormat && std::strcmp(cudalink::common::pixelFormatName(targetFormat),
                                                   cudalink::common::pixelFormatName(sourceFormat)) != 0) {
        myWarning = cudalink::common::formatConvertWarning("stream", sourceFormat, targetFormat);
    }
    // Read before beginCUDAOperations(): OP_Inputs may not be used inside the bracket.
    // At equal sizes nearest gives each texel its own value; bilinear can mix in a neighbour,
    // because the sample position is rounded.
    const bool bilinear = !(outSize == wireSize) && cudalink::common::commonBilinear(inputs);
    return OutputPlan{wireSize, pixelFormat, outSize, aspect, targetFormat, targetWire, convert, bilinear};
}

bool CudaLinkInTOP::armGpuTimers() {
    if (!myDebugLog.enabled()) {
        return false;
    }
    if (!myWaitTimer.ensureCreated() || !myCopyTimer.ensureCreated()) {
        if (!myGpuTimingUnavailable) {
            myGpuTimingUnavailable = true;
            debugLog("gpu timing unavailable: cudaEventCreate failed");
        }
        return false;
    }
    float us = 0.0f;
    if (myWaitTimer.tryRead(myWaitTimer.peekReadIdx(), &us)) {
        myEventWaitUs = us;
    }
    if (myCopyTimer.tryRead(myCopyTimer.peekReadIdx(), &us)) {
        myGpuCopyUs = us;
    }
    return true;
}

// Common page path: the kernel reads the wire slot and writes the target frame to linear
// scratch, then the same array copy as the fast path puts it on the output. gpu_copy_us
// brackets both.
void CudaLinkInTOP::convertSlot(const OutputPlan& plan, size_t rowBytes, cudaArray* target) {
    const Metadata& metadata = myConnection.metadata();
    const cudalink::out_top::WireFormat& targetWire = plan.targetWire;
    const cudalink::core::Size2 outSize = plan.outSize;
    const size_t outRowBytes = static_cast<size_t>(outSize.w) * targetWire.num_comps *
                               (targetWire.bits_per_comp / cudalink::core::BITS_PER_BYTE);
    cudaError_t scratchStatus = cudaSuccess;
    void* scratch = myConvertScratch.ensure(outRowBytes * outSize.h, &scratchStatus);
    if (scratch == nullptr) {
        myError = std::string("Common page scratch allocation failed: ") + cudaGetErrorString(scratchStatus);
        return;
    }
    const cudalink::common::LinearImage src{
        mySlotDevPtrs[myReadSlot], rowBytes, metadata.width, metadata.height,
        cudalink::core::make_codec(metadata.format_kind, metadata.bits_per_comp, metadata.flags,
                                   metadata.num_comps)};
    cudalink::core::PixelCodec outCodec = cudalink::core::make_codec(
        targetWire.format_kind, targetWire.bits_per_comp, targetWire.flags, targetWire.num_comps);
    outCodec.alpha_only = cudalink::common::isAlphaOnly(plan.targetFormat);
    const cudalink::common::LinearImageMut dst{scratch, outRowBytes, outSize.w, outSize.h, outCodec};
    // launchResizeConvert() returns cudaGetLastError() after the launch, so an error an
    // earlier call left in the per-thread slot would be blamed on the kernel. Take it out
    // first and name it in the message instead.
    const cudaError_t priorStatus = cudaGetLastError();
    const cudaError_t convertStatus =
        cudalink::common::launchResizeConvert(src, dst, plan.bilinear, myStream);
    if (convertStatus != cudaSuccess) {
        myError = std::string("Common page convert failed: ") + cudaGetErrorString(convertStatus) +
                  " (wire " + std::to_string(plan.wireSize.w) + "x" + std::to_string(plan.wireSize.h) + " " +
                  cudalink::common::pixelFormatName(plan.wireFormat) + " codec " +
                  (src.codec.valid ? "ok" : "invalid") + ", out " + std::to_string(outSize.w) + "x" +
                  std::to_string(outSize.h) + " " + cudalink::common::pixelFormatName(plan.targetFormat) +
                  " codec " + (dst.codec.valid ? "ok" : "invalid") + ", src " +
                  (src.data == nullptr ? "null" : "set") + ")";
        if (priorStatus != cudaSuccess) {
            myError += std::string("; an earlier CUDA call left: ") + cudaGetErrorString(priorStatus);
        }
        if (cudalink::common::isStickyCudaError(convertStatus)) {
            myFatal = true;
        } else {
            cudaGetLastError();
        }
        return;
    }
    if (priorStatus != cudaSuccess) {
        cudalink::common::appendWarning(myWarning, std::string("an earlier CUDA call left: ") +
                                                       cudaGetErrorString(priorStatus));
    }
    CUDALINK_CUDA_CHECK_FATAL(cudaMemcpy2DToArrayAsync(target, 0, 0, scratch, outRowBytes, outRowBytes,
                                                       outSize.h, cudaMemcpyDeviceToDevice, myStream),
                              myError, myFatal);
}

void CudaLinkInTOP::copyFrame(const OutputPlan& plan, const TD::OP_CUDAArrayInfo& outputInfo) {
    const Metadata& metadata = myConnection.metadata();
    const cudalink::core::Size2 outSize = plan.outSize;
    // GPU-side wait + D2D copy, no CPU block -- confirmed by
    // CPlusPlus_Common.h's documented begin/end bracket purpose, not just inferred.
    // CudaOpScope ties endCUDAOperations() to the closing brace of this nested block --
    // scoped tightly to just the CUDA-ops region (matching where the original explicit
    // endCUDAOperations() call sat, right after the D2D copy and before the non-CUDA
    // copy_us bookkeeping) so a CUDALINK_CUDA_CHECK_FATAL early `return` -- or an
    // exception unwinding to the catch(...) of execute() -- can never leave the bracket
    // unbalanced, and the bracket isn't held open longer than TD's contract actually
    // requires.
    // myBeginUs/myCopyUs/myEndUs isolate begin-bracket, actual-CUDA-call, and
    // end-bracket cost (see CudaLinkOutTOP.cpp's Step 5 comment for the shared
    // rationale). 'workEnd' is captured just before the closing brace and read again
    // immediately after it; every early-return path below exits copyFrame() entirely
    // before the post-block myEndUs line, so it's never read unset.
    const auto beginStart = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point workEnd;
    {
        cudalink::common::CudaOpScope cudaOps(myContext);
        const auto beginEnd = std::chrono::steady_clock::now();
        myBeginUs = std::chrono::duration<float, std::micro>(beginEnd - beginStart).count();
        if (!cudaOps) {
            myError = "beginCUDAOperations failed";
            return;
        }

        // TD can give a texture smaller than the one asked for: TouchDesigner
        // Non-Commercial caps textures at 1280x1280 (2026-11-21: a 1920x1080 stream made
        // cudaMemcpy2DToArrayAsync fail with "invalid argument" every cook). cudaArray is
        // only valid inside the bracket, so the check is here and not after createCUDAArray.
        {
            cudaChannelFormatDesc arrayDesc{};
            cudaExtent arrayExtent{};
            unsigned int arrayFlags = 0;
            if (cudaArrayGetInfo(&arrayDesc, &arrayExtent, &arrayFlags, outputInfo.cudaArray) ==
                cudaSuccess) {
                if (arrayExtent.width < outSize.w || arrayExtent.height < outSize.h) {
                    myError = "TouchDesigner gave a " + std::to_string(arrayExtent.width) + "x" +
                              std::to_string(arrayExtent.height) + " texture for a " +
                              std::to_string(outSize.w) + "x" + std::to_string(outSize.h) +
                              " output (TouchDesigner Non-Commercial is limited to 1280x1280); set the "
                              "Common page Output Resolution to fit";
                    return;
                }
            } else {
                cudaGetLastError(); // diagnostic only: never leave the slot set for TD's own CUDA code
            }
        }

        const size_t itemsize = metadata.bits_per_comp / cudalink::core::BITS_PER_BYTE;
        const size_t rowBytes = static_cast<size_t>(metadata.width) * metadata.num_comps * itemsize;

        // Debug-gated GPU-side timing (see gpu_timer.h). Legacy path: a three-point
        // A->B->C bracket via two rings -- myWaitTimer spans A->B (how long the
        // cudaStreamWaitEvent below actually stalls this stream, i.e. how late the
        // producer's interprocess event fired: the receiver-visible stutter suspect),
        // myCopyTimer spans B->C (the real GPU cost of the D2D copy, which scales ~4x on
        // float32). Reads are of the pair
        // recorded kRingSize cooks ago -- never this cook's own, never a sync.
        uint32_t waitTimerIdx = 0;
        uint32_t copyTimerIdx = 0;
        const bool timersArmed = armGpuTimers();

        if (timersArmed) {
            waitTimerIdx = myWaitTimer.recordStart(myStream); // event A
        }

        CUDALINK_CUDA_CHECK_FATAL(cudaStreamWaitEvent(myStream, mySlotEvents[myReadSlot], 0), myError,
                                  myFatal);

        if (timersArmed) {
            myWaitTimer.recordStop(waitTimerIdx, myStream);   // event B
            copyTimerIdx = myCopyTimer.recordStart(myStream); // event B' (back-to-back with B)
        }

        if (!plan.convert) {
            CUDALINK_CUDA_CHECK_FATAL(
                cudaMemcpy2DToArrayAsync(outputInfo.cudaArray, 0, 0, mySlotDevPtrs[myReadSlot], rowBytes,
                                         rowBytes, metadata.height, cudaMemcpyDeviceToDevice, myStream),
                myError, myFatal);
        } else {
            convertSlot(plan, rowBytes, outputInfo.cudaArray);
            if (!myError.empty()) {
                return;
            }
        }

        if (timersArmed) {
            myCopyTimer.recordStop(copyTimerIdx, myStream); // event C
        }
        // myCopyUs below stays CPU-side enqueue cost only (the copy itself is async on
        // myStream); the true GPU-side numbers are the event_wait_us/gpu_copy_us pair
        // recorded just above.
        workEnd = std::chrono::steady_clock::now();
        myCopyUs = std::chrono::duration<float, std::micro>(workEnd - beginEnd).count();
    }
    myEndUs = std::chrono::duration<float, std::micro>(std::chrono::steady_clock::now() - workEnd).count();
}

void CudaLinkInTOP::reportLatchedError() {
    // Keep the error that latched (the constructor stores its own reason in myFatalError).
    // execute() calls this before myError.clear(): if TD did not call getErrorString() after
    // the failing cook, myError still holds the failing call's message. If it did,
    // getErrorString() moved that message to myLastError and cleared myError. Earlier, only
    // myLastError was read, so a cook without getErrorString() in between gave an empty or
    // stale cause, or the latch text twice.
    if (myFatalError.empty()) {
        if (!myError.empty()) {
            myFatalError = myError;
        } else if (!myLastError.empty()) {
            myFatalError = myLastError;
        } else {
            myFatalError = "unknown error";
        }
    }
    myError = "fatal CUDA error latched: " + myFatalError +
              " -- recreate this node or restart TouchDesigner to recover";
    myStatus = "Stopped: fatal CUDA error"; // not the status of the last good cook
}

// ---------------------------------------------------------------------------
// execute() -- per-cook: get the next frame (nextFrame), choose the output texture for it
// (planOutput), copy its slot (copyFrame), and record that it is shown.
// ---------------------------------------------------------------------------

void CudaLinkInTOP::execute(TD::TOP_Output* output, const TD::OP_Inputs* inputs, void*) {
    const auto cookStart = std::chrono::steady_clock::now();
    try {
        myWarning.clear();

        // Once a fatal CUDA error has latched (ctor's device/IPC checks, or a
        // CUDALINK_CUDA_CHECK_FATAL failure below), stop retrying CUDA calls every cook --
        // the stream/context may now be corrupted for the rest of the process. Recreating
        // this node (or restarting TD) is the only recovery; cudaDeviceReset() is not an
        // option (it would tear down TD's own CUDA state too).
        if (myFatal) {
            reportLatchedError();
            return;
        }
        myError.clear();

        const std::optional<Look> look = nextFrame(inputs);
        if (!look) {
            return; // the previous output persists; the status or the error says why
        }

        // Defensive bound check: look->slot is derived from wire-sourced write_idx and
        // num_slots (both untrusted); a malformed or malicious SHM segment could in
        // principle desync this from the actual size of mySlotDevPtrs/mySlotEvents.
        // Never index with an unchecked value.
        if (look->slot >= mySlotDevPtrs.size()) {
            myError = "acquire_slot returned out-of-range slot index";
            return;
        }
        myReadSlot = look->slot;

        const std::optional<OutputPlan> plan = planOutput(output, inputs);
        if (!plan) {
            return; // the warning or the error says why
        }
        TD::TOP_CUDAOutputInfo info;
        info.textureDesc.width = plan->outSize.w;
        info.textureDesc.height = plan->outSize.h;
        info.textureDesc.texDim = TD::OP_TexDim::e2D;
        info.textureDesc.pixelFormat = plan->targetFormat;
        info.textureDesc.aspectX = plan->aspect.x;
        info.textureDesc.aspectY = plan->aspect.y;
        info.stream = myStream;
        const TD::OP_CUDAArrayInfo* outputInfo = output->createCUDAArray(info, nullptr);
        if (!outputInfo) {
            myError = "createCUDAArray failed";
            return;
        }

        copyFrame(*plan, *outputInfo);
        if (!myError.empty()) {
            return; // the frame is not on the output
        }

        // Updated only after a successful copy, so the Info values never describe a frame that
        // is not shown.
        recordShownFrame(*look);
        ++myFrameCount;
        myStatus = std::to_string(plan->outSize.w) + "x" + std::to_string(plan->outSize.h) +
                   (plan->convert ? " (converted)" : "");
    } catch (...) {
        // No exception ever crosses the ABI.
        myError = "unexpected exception in execute()";
    }
    myCookUs = std::chrono::duration<float, std::micro>(std::chrono::steady_clock::now() - cookStart).count();

    // Periodic bench log (Debug-gated, every 97 frames -- mirrors CudaLinkOutTOP's
    // cadence): gives an offline avg cook_us/copy_us/begin_us/end_us number without
    // needing to wire and eyeball an Info CHOP live.
    if (myDebugLog.enabled()) {
        myBench.record(myCookUs, myCopyUs, myBeginUs, myEndUs, myEventWaitUs, "event_wait_us", myGpuCopyUs,
                       "gpu_copy_us", myFrameCount, myDebugLog);
    }
}

// ---------------------------------------------------------------------------
// Info CHOP / DAT / status
// ---------------------------------------------------------------------------

int32_t CudaLinkInTOP::getNumInfoCHOPChans(void*) {
    return kNumInfoCHOPChans;
}

void CudaLinkInTOP::getInfoCHOPChan(int32_t index, TD::OP_InfoCHOPChan* chan, void*) {
    // setString() may allocate; a std::bad_alloc must not cross the ABI.
    try {
        switch (index) {
            case 0:
                chan->name->setString("frames");
                chan->value = info_chop_counter(myFrameCount);
                break;
            case 1:
                chan->name->setString("cook_us");
                chan->value = myCookUs;
                break;
            case 2:
                chan->name->setString("copy_us");
                chan->value = myCopyUs;
                break;
            case 3:
                // beginCUDAOperations() cost (CudaOpScope construction).
                chan->name->setString("begin_us");
                chan->value = myBeginUs;
                break;
            case 4:
                // endCUDAOperations() cost (~CudaOpScope() destructor).
                chan->name->setString("end_us");
                chan->value = myEndUs;
                break;
            case 5:
                chan->name->setString("write_idx");
                chan->value = info_chop_counter(myConnection.write_idx());
                break;
            case 6:
                chan->name->setString("read_slot");
                chan->value = static_cast<float>(myReadSlot);
                break;
            case 7:
                // Read-only Numslots display, sourced from the wire header -- surfaced here
                // rather than as a parameter (see CudaLinkInTOP.h).
                chan->name->setString("num_slots");
                chan->value = static_cast<float>(myConnection.layout().num_slots());
                break;
            case 8:
                // GPU-side (cudaEventElapsedTime) stall of the cudaStreamWaitEvent on the
                // producer's ready-event, read one ring-lap late; 0.0 until Debug is on.
                chan->name->setString("event_wait_us");
                chan->value = myEventWaitUs;
                break;
            case 9:
                // GPU-side duration of the D2D copy into the output array; 0.0 until Debug
                // is on.
                chan->name->setString("gpu_copy_us");
                chan->value = myGpuCopyUs;
                break;
            case 10:
                // Session-lifetime count of NoFrame cooks (repeat frames at the display);
                // only advances while Debug is on.
                chan->name->setString("noframe_count");
                chan->value = static_cast<float>(myTotalNoFrame);
                break;
            case 11:
                // Session-lifetime count of VersionChanged cooks (also frameless); only
                // advances while Debug is on.
                chan->name->setString("version_changed_count");
                chan->value = static_cast<float>(myTotalVersionChanged);
                break;
            case 12:
                // Session-lifetime count of doorbell-rescued frames (NoFrame cooks the
                // Framewaitms wait converted into fresh frames -- see waitDoorbell());
                // only advances while Debug is on.
                chan->name->setString("rescued_count");
                chan->value = static_cast<float>(myTotalRescued);
                break;
            case 13:
                // Sender's TD absolute frame of the shown frame, mod 2^24 (exact in float32; see
                // kInfoChopFrameMod). Equal across streams = the frames come from one sender cook.
                chan->name->setString("producer_frame");
                chan->value = info_chop_counter(myProducerFrame);
                break;
            case 14:
                chan->name->setString("stream_id");
                chan->value = static_cast<float>(myStreamId);
                break;
            case 15:
                // Publish-to-copy time: now minus the slot meta host_timestamp (same clock on
                // both sides, see common/clock.h). 0 when the sender wrote no timestamp.
                chan->name->setString("latency_us");
                chan->value = myLatencyUs;
                break;
            case 16:
                // Session count of shown frames whose write_idx step was > 1: frames the ring
                // overwrote before this receiver read them.
                chan->name->setString("frame_gap_count");
                chan->value = static_cast<float>(myFrameGapCount);
                break;
            case 17:
                // Session count of shown frames with write_idx step 1 but producer_frame step > 1:
                // the sender skipped TD frames (dropped frames or a sender that does not publish
                // every cook). Not counted when the sender writes no producer_frame (0).
                chan->name->setString("producer_skip_count");
                chan->value = static_cast<float>(myProducerSkipCount);
                break;
            case 18:
                // Session count of no-frame cooks that skipped the Framewaitms wait: the next
                // publish was not expected within the budget, or the sender was paused.
                chan->name->setString("frame_wait_skipped");
                chan->value = static_cast<float>(myFrameWaitSkipCount);
                break;
            case 19:
                // 1 while the Common page resizes or converts the wire frame (off the
                // fast path); gpu_copy_us then includes the kernel.
                chan->name->setString("converted");
                chan->value = myConverted ? 1.0f : 0.0f;
                break;
            default:
                break;
        }
    } catch (...) { // NOLINT(bugprone-empty-catch) -- deliberate ABI fence, see comment above
    }
}

bool CudaLinkInTOP::getInfoDATSize(TD::OP_InfoDATSize* infoSize, void*) {
    infoSize->rows = kNumInfoDATRows; // see kNumInfoDATRows
    infoSize->cols = 2;
    infoSize->byColumn = false;
    return true;
}

void CudaLinkInTOP::getInfoDATEntries(int32_t index, int32_t, TD::OP_InfoDATEntries* entries, void*) {
    // std::to_string()/setString() may allocate; a std::bad_alloc must not cross the ABI.
    try {
        if (index == 0) {
            entries->values[0]->setString("ipc_version");
            entries->values[1]->setString(std::to_string(myConnection.version()).c_str());
        } else if (index == 1) {
            entries->values[0]->setString("status");
            entries->values[1]->setString(myStatus.c_str());
        } else if (index == 2) {
            // Sticky (never auto-cleared, only overwritten) -- see getErrorString(). Survives
            // across cooks, unlike the transient error badge (live-test finding: a real error
            // during the sender's VERSION_CHANGED window flashed and disappeared too fast to
            // read).
            entries->values[0]->setString("last_error");
            entries->values[1]->setString(myLastError.c_str());
        } else if (index == 3) {
            entries->values[0]->setString("last_error_frame");
            entries->values[1]->setString(std::to_string(myLastErrorFrame).c_str());
        } else if (index == 4) {
            // Ctor-time device-session diagnostic (see the emission comment in nextFrame()) --
            // surfaced here too so it's reachable without turning Debug on. Empty when the
            // IPC capability probe succeeded with nothing to report.
            entries->values[0]->setString("init_note");
            entries->values[1]->setString(myInitNote.c_str());
        } else if (index == 5) {
            // Full 64-bit value (the Info CHOP channel shows it mod 2^24).
            entries->values[0]->setString("producer_frame");
            entries->values[1]->setString(std::to_string(myProducerFrame).c_str());
        } else if (index == 6) {
            // Optional producer time in us, not interpreted by cuda-link (the C++ Out TOP writes 0).
            entries->values[0]->setString("source_timestamp_us");
            entries->values[1]->setString(std::to_string(mySourceTimestampUs).c_str());
        } else if (index >= kNumOwnInfoDATRows) {
            cudalink::common::fillBuildInfoDATRow(index - kNumOwnInfoDATRows, entries);
        }
    } catch (...) { // NOLINT(bugprone-empty-catch) -- deliberate ABI fence, see comment above
    }
}

void CudaLinkInTOP::getErrorString(TD::OP_String* error, void*) {
    // string copy/setString() may allocate; a std::bad_alloc must not cross the ABI.
    try {
        if (!myError.empty()) {
            myLastError = myError;
            myLastErrorFrame = myFrameCount;
            debugLog("ERROR: " + myError);
        }
        error->setString(myError.c_str());
        myError.clear();
    } catch (...) { // NOLINT(bugprone-empty-catch) -- deliberate ABI fence, see comment above
    }
}

void CudaLinkInTOP::getWarningString(TD::OP_String* warning, void*) {
    // string copy/setString() may allocate; a std::bad_alloc must not cross the ABI.
    try {
        if (!myWarning.empty()) {
            debugLog("WARNING: " + myWarning);
        }
        warning->setString(myWarning.c_str());
        myWarning.clear();
    } catch (...) { // NOLINT(bugprone-empty-catch) -- deliberate ABI fence, see comment above
    }
}

void CudaLinkInTOP::getInfoPopupString(TD::OP_String* info, void*) {
    // string copy/setString() may allocate; a std::bad_alloc must not cross the ABI.
    try {
        info->setString(myStatus.c_str());
    } catch (...) { // NOLINT(bugprone-empty-catch) -- deliberate ABI fence, see comment above
    }
}
