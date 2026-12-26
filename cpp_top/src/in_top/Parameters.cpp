#include "Parameters.h"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <string>

#include "CPlusPlus_Common.h"
#include "../common/param_util.h"

using cudalink::common::checkParamAppend;

const char* Parameters::evalIpcmemname(const TD::OP_Inputs* inputs) {
    return inputs->getParString(IpcmemnameName);
}

std::string Parameters::evalSender(const TD::OP_Inputs* inputs) {
    const char* value = inputs->getParString(SenderName);
    const std::string sender = value ? value : "";
    return sender == kNoSender ? std::string() : sender;
}

bool Parameters::evalActive(const TD::OP_Inputs* inputs) {
    return inputs->getParInt(ActiveName) != 0;
}

bool Parameters::evalDebug(const TD::OP_Inputs* inputs) {
    return inputs->getParInt(DebugName) != 0;
}

int Parameters::evalFramewaitms(const TD::OP_Inputs* inputs) {
    // Re-clamped here despite the UI-level clamp in setup(): getParInt() can return
    // out-of-range values via expressions/exports, and this value becomes a
    // WaitForSingleObject timeout on the cook thread.
    const int value = inputs->getParInt(FramewaitName);
    if (value < kFramewaitMin) return kFramewaitMin;
    if (value > kFramewaitMax) return kFramewaitMax;
    return value;
}

void Parameters::setup(TD::OP_ParameterManager* manager) {
    {
        TD::OP_StringParameter p;
        p.name = IpcmemnameName;
        p.label = IpcmemnameLabel;
        p.page = "Settings";
        // Same default as CudaLinkOutTOP, so a new Out/In pair connects with no typing. Not
        // the Python example's name: a new In TOP used to join the example Python sender's
        // stream (cudalink_ipc_Python>>TD) the moment it was created.
        p.defaultValue = "cudalink_ipc_CPP";

        TD::OP_ParAppendResult res = manager->appendString(p);
        checkParamAppend(res, IpcmemnameName, "CudaLinkInTOP");
    }

    {
        TD::OP_StringParameter p;
        p.name = SenderName;
        p.label = SenderLabel;
        p.page = "Settings";
        p.defaultValue = kNoSender; // a project of an older version keeps its IPC Mem Name

        TD::OP_ParAppendResult res = manager->appendDynamicStringMenu(p);
        checkParamAppend(res, SenderName, "CudaLinkInTOP");
    }

    {
        TD::OP_NumericParameter p;
        p.name = ActiveName;
        p.label = ActiveLabel;
        p.page = "Settings";
        // Off on a new node: it connects only after the user sets the IPC Mem Name and
        // turns it on (2026-11-21: a new node joined a live stream the moment it was created).
        p.defaultValues[0] = 0.0;

        TD::OP_ParAppendResult res = manager->appendToggle(p);
        checkParamAppend(res, ActiveName, "CudaLinkInTOP");
    }

    {
        TD::OP_NumericParameter p;
        p.name = DebugName;
        p.label = DebugLabel;
        p.page = "Settings";
        p.defaultValues[0] = 0.0;

        TD::OP_ParAppendResult res = manager->appendToggle(p);
        checkParamAppend(res, DebugName, "CudaLinkInTOP");
    }

    {
        // Doorbell wait (default 3 ms; 0 = off): on a cook where no new frame has been
        // published yet, block up to this many ms on the producer's publish doorbell
        // instead of instantly re-displaying the previous texture. Converts phase-aliasing
        // repeat frames (publish landing just after the read moment) into slightly-later
        // fresh frames. See CudaLinkInTOP::waitForFreshFrame() for the caveats.
        TD::OP_NumericParameter p;
        p.name = FramewaitName;
        p.label = FramewaitLabel;
        p.page = "Settings";
        p.defaultValues[0] = static_cast<double>(kFramewaitDefault);
        p.minValues[0] = static_cast<double>(kFramewaitMin);
        p.maxValues[0] = static_cast<double>(kFramewaitMax);
        p.clampMins[0] = true;
        p.clampMaxes[0] = true;
        p.minSliders[0] = static_cast<double>(kFramewaitMin);
        p.maxSliders[0] = static_cast<double>(kFramewaitMax);

        TD::OP_ParAppendResult res = manager->appendInt(p);
        checkParamAppend(res, FramewaitName, "CudaLinkInTOP");
    }
}
