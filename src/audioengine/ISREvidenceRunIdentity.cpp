#include "ISREvidenceRunIdentity.h"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <string>

#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

namespace convo::isr {
namespace {

std::atomic<std::uint64_t> gLastEvidenceTicket { 0 };
std::atomic<std::uint64_t> gEvidenceScope { 0 };

long currentProcessId() noexcept
{
#if defined(_WIN32)
    return static_cast<long>(_getpid());
#else
    return static_cast<long>(getpid());
#endif
}

}  // namespace

std::uint64_t acquireEvidenceTicket() noexcept
{
    return std::atomic_fetch_add_explicit(&gLastEvidenceTicket, std::uint64_t { 1 },
                                          std::memory_order_relaxed) + 1u;
}

std::uint64_t lastIssuedEvidenceTicket() noexcept
{
    return std::atomic_load_explicit(&gLastEvidenceTicket, std::memory_order_relaxed);
}

std::string runtimeEvidenceRunId()
{
    if (const char* envRunId = std::getenv ("CONVO_ISR_RUNTIME_RUN_ID");
        envRunId != nullptr && envRunId[0] != '\0')
    {
        return std::string (envRunId);
    }

    return "runtime-local";
}

std::string evidenceProcessToken()
{
    // 呼出しは flush / registerPath だけなので、関数ローカルの static で十分。
    static const std::string token = []
    {
        const auto startNs = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch())
                .count());

        std::string hex;
        for (int shift = 60; shift >= 0; shift -= 4)
        {
            const auto nibble = static_cast<unsigned>((startNs >> shift) & 0xFu);
            hex.push_back (static_cast<char> (nibble < 10u ? ('0' + nibble) : ('a' + (nibble - 10u))));
        }

        return std::to_string (currentProcessId()) + "-" + hex;
    }();

    return token;
}

std::uint64_t beginEvidenceScope() noexcept
{
    return std::atomic_fetch_add_explicit(&gEvidenceScope, std::uint64_t { 1 },
                                          std::memory_order_relaxed) + 1u;
}

std::uint64_t currentEvidenceScopeId() noexcept
{
    return std::atomic_load_explicit(&gEvidenceScope, std::memory_order_relaxed);
}

std::string evidenceRunTokenForScope (std::uint64_t scopeId)
{
    return evidenceProcessToken() + "#" + std::to_string (scopeId);
}

std::uint64_t evidenceNowNs() noexcept
{
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

// ★ Phase 3A (P1-A): 証跡の生成時刻は Unix epoch。duration は evidenceNowNs()（steady）のまま。
std::uint64_t evidenceWallClockNs() noexcept
{
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::system_clock::now().time_since_epoch())
            .count());
}

const char* evidenceClockDomainName() noexcept
{
    return "unix-epoch-ns";
}

}  // namespace convo::isr
