#include "ISRDSPQuarantine.h"
#include "AtomicAccess.h"
#include "ISRDSPQuarantineTransaction.h"
#include <algorithm>
#include <chrono>

namespace convo::isr {

DSPQuarantineManager::DSPQuarantineManager(std::size_t maxSlots)
{
    // kMaxSlots 固定。引数 maxSlots は互換性のため維持
    for (auto& flag : quarantineActiveFlags_) {
        convo::publishAtomic(flag, false, std::memory_order_relaxed);
    }
    auditLog_.reserve(maxSlots * 2);
}

bool DSPQuarantineManager::quarantineHandle(uint32_t slot, uint64_t generation,
                                              QuarantineReason reason)
{
    // ★ Issue #321: slot 0 / 範囲外 / generation 0 は未割当として拒否。
    if (slot == 0 || slot >= kMaxSlots || generation == 0)
        return false;

    // 3 系統 transaction と auditLog_ の両方を保持し、flag と監査エントリの
    // 追加を他操作から見える中間状態なしに完了させる。
    std::lock_guard<std::recursive_mutex> transaction(
        convo::isr::dspQuarantineTransactionMutex());
    std::lock_guard<std::mutex> lock(auditMutex_);

    // ★ 二重加算防止: 既存エントリの有無を確認（既に隔離済みは冪等 no-op）。
    bool alreadyActive = convo::consumeAtomic(
        quarantineActiveFlags_[slot], std::memory_order_acquire);
    if (alreadyActive)
        return false;

    const auto now = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();

    // RT側: active フラグ設定 + 監査記録を同一臨界区間で確定。
    convo::publishAtomic(quarantineActiveFlags_[slot], true, std::memory_order_release);
    auditLog_.push_back(Entry{
        .timestampUs = static_cast<uint64_t>(now),
        .generation = generation,
        .reason = reason,
        .slot = slot,
        .resolved = false
    });
    return true;
}

bool DSPQuarantineManager::reclaimSlot(uint32_t slot, uint64_t generation) noexcept
{
    // ★ Issue #321: generation 0 は必ず拒否（無条件解除の廃止）。
    if (slot == 0 || slot >= kMaxSlots || generation == 0)
        return false;

    std::lock_guard<std::recursive_mutex> transaction(
        convo::isr::dspQuarantineTransactionMutex());
    std::lock_guard<std::mutex> lock(auditMutex_);

    bool found = false;
    for (auto& entry : auditLog_) {
        if (entry.slot == slot && !entry.resolved) {
            if (entry.generation != generation) {
                // generation が異なる → 新しい隔離情報を誤って消さない
                return false;
            }
            entry.resolved = true;
            found = true;
            break;
        }
    }
    if (!found)
        return false;

    // RT側: active フラグ解除（audit entry と同一臨界区間で更新）。
    convo::publishAtomic(quarantineActiveFlags_[slot], false, std::memory_order_release);
    compactAuditLogLocked();
    return true;
}

std::optional<QuarantineEntry> DSPQuarantineManager::getEntry(uint32_t slot) const
{
    // ★ BUG-061: 読み取りは書き込み（erase/compact）と同時実行され得るため mutex 保護
    std::lock_guard<std::mutex> lock(auditMutex_);
    // ★ 最新の未解決エントリを検索（追記専用 vector の末尾からスキャン）
    for (auto it = auditLog_.rbegin(); it != auditLog_.rend(); ++it) {
        if (it->slot == slot && !it->resolved) {
            return QuarantineEntry{
                .slot = slot,
                .generation = it->generation,
                .reason = it->reason,
                .quarantineEpoch = it->timestampUs,
                .quarantineTimestampUs = it->timestampUs,
                .detailCode = 0,
                .reclaimAllowed = false
            };
        }
    }
    return std::nullopt;
}

size_t DSPQuarantineManager::residentCount() const noexcept
{
    size_t count = 0;
    for (const auto& flag : quarantineActiveFlags_) {
        if (convo::consumeAtomic(flag, std::memory_order_acquire))
            ++count;
    }
    return count;
}

uint64_t DSPQuarantineManager::getMaxEntryAgeSec() const noexcept
{
    const auto now = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    uint64_t maxAge = 0;
    // ★ BUG-061: 読み取りも mutex 保護
    std::lock_guard<std::mutex> lock(auditMutex_);
    for (const auto& entry : auditLog_) {
        if (!entry.resolved && now > static_cast<int64_t>(entry.timestampUs)) {
            uint64_t ageSec = static_cast<uint64_t>(
                (now - static_cast<int64_t>(entry.timestampUs)) / 1'000'000);
            maxAge = std::max(maxAge, ageSec);
        }
    }
    return maxAge;
}

bool DSPQuarantineManager::destroyForShutdown(uint32_t slot, uint64_t generation) noexcept
{
    // ★ Issue #321: shutdown cleanup も generation を必須にし、
    //   runtime/free list を触る前に truth store だけ消える経路を防ぐ。
    return reclaimSlot(slot, generation);
}

// ★ BUG-061: ロック保持済み呼び出し用（public compactAuditLog との二重ロック防止）
void DSPQuarantineManager::compactAuditLogLocked() noexcept
{
    // ★ compaction: resolved エントリが一定数超えた場合のみ
    constexpr size_t kCompactThreshold = 1024;
    if (auditLog_.size() < kCompactThreshold)
        return;

    // 先頭から resolved エントリを削除
    auto it = auditLog_.begin();
    while (it != auditLog_.end() && it->resolved) {
        ++it;
    }
    if (it != auditLog_.begin())
        auditLog_.erase(auditLog_.begin(), it);
}

void DSPQuarantineManager::compactAuditLog() noexcept
{
    // ★ BUG-061: 外部（ReleaseResources shutdown 時など）から呼ばれる場合も mutex 保護
    std::lock_guard<std::mutex> lock(auditMutex_);
    compactAuditLogLocked();
}

// ★ PR1: quarantineActiveFlags_[] の確認（residentCount と同パターン）
bool DSPQuarantineManager::isActive(uint32_t slot) const noexcept
{
    if (slot >= kMaxSlots)
        return false;
    return convo::consumeAtomic(quarantineActiveFlags_[slot], std::memory_order_acquire);
}

} // namespace convo::isr
