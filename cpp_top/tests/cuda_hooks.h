// cuda_hooks.h -- lets out_top_tests make single CUDA calls of the Out TOP fail, and see
// when the Out TOP frees its buffers and when it waits.
//
// CMake forces this header in front of each source of that test (/FI). The real headers come
// first, so the macros below rename the calls and not the declarations. out_top_tests.cpp
// undoes the macros. The DLL is built without this header.

#pragma once

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <cuda_runtime.h>

#include <cstddef>

namespace cuda_hooks {

cudaError_t malloc_device(void** ptr, size_t bytes);
cudaError_t free_device(void* ptr);
cudaError_t event_destroy(cudaEvent_t event);
cudaError_t event_record(cudaEvent_t event, cudaStream_t stream);
cudaError_t ipc_get_event_handle(cudaIpcEventHandle_t* handle, cudaEvent_t event);
void sleep_ms(DWORD ms);

} // namespace cuda_hooks

#define cudaMalloc cuda_hooks::malloc_device
#define cudaFree cuda_hooks::free_device
#define cudaEventDestroy cuda_hooks::event_destroy
#define cudaEventRecord cuda_hooks::event_record
#define cudaIpcGetEventHandle cuda_hooks::ipc_get_event_handle
#define Sleep cuda_hooks::sleep_ms
