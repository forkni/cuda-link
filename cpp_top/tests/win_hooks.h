// win_hooks.h -- lets in_top_tests act just before the In TOP opens the sender's process, and
// make the wait on the sender's event (cudaStreamWaitEvent) fail in a frame copy.
//
// CMake forces this header in front of each source of that test (/FI). The real headers come
// first, so the macros below rename the calls and not the declarations. in_top_tests.cpp undoes
// the macros. The DLL is built without this header.

#pragma once

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <cuda_runtime.h>

namespace win_hooks {

HANDLE open_process(DWORD access, BOOL inherit, DWORD pid);
cudaError_t stream_wait_event(cudaStream_t stream, cudaEvent_t event, unsigned int flags);

} // namespace win_hooks

#define OpenProcess win_hooks::open_process
#define cudaStreamWaitEvent win_hooks::stream_wait_event
