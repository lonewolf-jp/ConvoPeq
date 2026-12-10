#pragma once
// Test-only compatibility shim for the Linux TSan build of ISRSemanticValidationTests.
// Force-included before AudioEngine.h / ISRDSPHandle.h. Never used on Windows.
// C translation units do not need it; keep the header C-compatible.
#ifndef __cplusplus
/* C TU: no compatibility definitions required. */
#else
#include <cstdint>
#include <cstddef>
#include <thread>

using DWORD_PTR = std::uintptr_t;
using BYTE = unsigned char;
using DWORD = std::uint32_t;

#ifndef HIGH_PRIORITY_CLASS
#define HIGH_PRIORITY_CLASS 0x00000080u
#endif

inline DWORD GetCurrentProcessorNumber() { return 0u; }

namespace convo { namespace isr { class DSPHandleRuntime; } }

#define CONVOPEQ_TSAN_PORTABILITY 1
#endif
