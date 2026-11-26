#include "WorldLifecycleAudit.h"
#include "AtomicAccess.h"  // ★ work37: fetchAddAtomic
#include <fstream>
#include <filesystem>

namespace convo::isr {

void WorldLifecycleAudit::emitSnapshot(const std::filesystem::path& root) const noexcept
{
    // ★ 段階2: root は呼出し側（Engine の evidenceRoot_）が渡す。固定の作業ディレクトリ基準は使わない。
    const auto outputPath = root / "world_lifecycle_audit.json";
    std::error_code ec;
    std::filesystem::create_directories(outputPath.parent_path(), ec);

    std::ofstream file(outputPath, std::ios::binary | std::ios::trunc);
    if (!file.is_open())
        return;

    const uint64_t active = convo::consumeAtomic(activeWorldCount_, std::memory_order_acquire);
    const uint64_t published = convo::consumeAtomic(publishedCount_, std::memory_order_acquire);
    const uint64_t retired = convo::consumeAtomic(retiredCount_, std::memory_order_acquire);
    const uint64_t lastRetiredId = convo::consumeAtomic(lastRetiredWorldId_, std::memory_order_acquire);
    const uint64_t lastRetireEp = convo::consumeAtomic(lastRetireEpoch_, std::memory_order_acquire);
    const uint64_t lastRetireTs = convo::consumeAtomic(lastRetireTimestampUs_, std::memory_order_acquire);

    // RingBuffer から最新のレコードを取得
    constexpr size_t kSnapshotCount = 64;
    WorldLifecycleRecord records[kSnapshotCount];
    const size_t count = ringBuffer_.readLatest(records, kSnapshotCount);

    file << "{\n";
    file << "  \"schema\": \"world_lifecycle_audit_v1\",\n";
    file << "  \"activeWorldCount\": " << active << ",\n";
    file << "  \"publishedCount\": " << published << ",\n";
    file << "  \"retiredCount\": " << retired << ",\n";
    file << "  \"doubleRetireCount\": "
         << convo::consumeAtomic(doubleRetireCount_, std::memory_order_acquire) << ",\n";
    file << "  \"ringBufferSize\": " << ringBuffer_.size() << ",\n";
    file << "  \"ringBufferCapacity\": " << ringBuffer_.capacity() << ",\n";
    file << "  \"lastRetiredWorldId\": " << lastRetiredId << ",\n";
    file << "  \"lastRetireEpoch\": " << lastRetireEp << ",\n";
    file << "  \"lastRetireTimestampUs\": " << lastRetireTs << ",\n";
    file << "  \"recentRecords\": [\n";

    for (size_t i = 0; i < count; ++i) {
        const auto& rec = records[i];
        file << "    {\n";
        file << "      \"worldId\": " << rec.worldId << ",\n";
        file << "      \"publishEpoch\": " << rec.publishEpoch << ",\n";
        file << "      \"retireEpoch\": " << rec.retireEpoch << ",\n";
        file << "      \"publishTimestampUs\": " << rec.publishTimestampUs << ",\n";
        file << "      \"retireTimestampUs\": " << rec.retireTimestampUs << ",\n";
        file << "      \"correlationIdShort\": " << rec.correlationId.shortValue() << "\n";
        file << "    }";
        if (i < count - 1)
            file << ",";
        file << "\n";
    }

    file << "  ]\n";
    file << "}\n";
}

void WorldLifecycleAudit::tryDumpPeriodic(const std::filesystem::path& root) noexcept
{
    const uint64_t nowUs = convo::getCurrentTimeUs();
    const uint64_t lastDump = convo::consumeAtomic(lastDumpTimeUs_, std::memory_order_acquire);
    if (nowUs - lastDump < kDumpIntervalUs)
        return;
    convo::publishAtomic(lastDumpTimeUs_, nowUs, std::memory_order_release);
    emitSnapshot(root);
}

// [work37 Phase 4.2] FallbackQueue overflow → HealthEvent 発火
void WorldLifecycleAudit::onFallbackOverflow() noexcept
{
    convo::fetchAddAtomic(fallbackOverflowCount_, 1u, std::memory_order_release);
    if (m_healthCallback_) {
        m_healthCallback_(7002, convo::consumeAtomic(fallbackOverflowCount_,
            std::memory_order_acquire));
    }
}

// [work37 Phase 4.2] World 整合性異常（retired>published）→ HealthEvent 発火
void WorldLifecycleAudit::onWorldLeakDetected(
    uint64_t retiredCount, uint64_t publishedCount) noexcept
{
    convo::fetchAddAtomic(worldLeakCount_, 1u, std::memory_order_release);
    if (m_healthCallback_) {
        m_healthCallback_(7003, retiredCount > publishedCount
            ? (retiredCount - publishedCount) : 0);
    }
}

} // namespace convo::isr
