// win_hooks.h -- lets in_top_tests act just before the In TOP opens the sender's process.
//
// CMake forces this header in front of each source of that test (/FI). windows.h comes first,
// so the macro below renames the call and not the declaration. in_top_tests.cpp undoes the
// macro. The DLL is built without this header.

#pragma once

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

namespace win_hooks {

HANDLE open_process(DWORD access, BOOL inherit, DWORD pid);

} // namespace win_hooks

#define OpenProcess win_hooks::open_process
