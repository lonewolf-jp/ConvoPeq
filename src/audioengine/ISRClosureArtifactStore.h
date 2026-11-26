#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string>
#include <string_view>

namespace convo::isr {

// 段階2: closure_graph.json の単一所有者（書き込み・placeholder・鮮度判定）。
//
// 設計上の要点:
//   - slot は固定長。登録後に増えない（書き込み成功後の記録は atomic store だけ）。
//   - G1（巻き戻し防止）は slot の lastWritten、G2（最新登録 publish の証跡）は
//     latestIssued で判定する。ticket の順序は acquireEvidenceTicket() の発行順。
//   - tmp path は書き込み呼出しのローカル変数。Store のメンバに持たない。
//   - writeMeasured / inspectAndEnsurePlaceholder は noexcept（例外は内部で握る）。

inline constexpr std::uint32_t kNoClosureSlot = 0xFFFFFFFFu;
inline constexpr std::size_t kClosureSlotCapacity = 64;

enum class ClosureWriteOutcome : std::uint8_t
{
    Written,
    SkippedByNewerTicket,
    Failed
};

// 書き込む JSON が満たすべき期待値。書いた内容を読み戻して照合する。
struct ClosureArtifactExpectation
{
    std::string runId;
    std::string runToken;
    std::uint64_t generatedAtNs = 0;
    std::uint64_t publishTicket = 0;
    std::uint32_t closureId = 0;
    std::uint32_t nodeCount = 0;
    std::uint32_t edgeCount = 0;
    std::uint32_t externalMutableDependencies = 0;
    bool valid = false;
};

// exporter が manifest の closure 行を作るための評価結果。
struct ClosureArtifactSnapshot
{
    bool exists = false;
    bool measured = false;
    std::string provenance;
    std::string status;
    std::string runId;
    std::string reason;        // manifest に載る分類（既存 verifier と同一の語彙）
};

struct ClosureEvidenceCounters
{
    std::uint64_t writeSuccess = 0;
    std::uint64_t writeFailure = 0;
    std::uint64_t replaceFailure = 0;
    std::uint64_t parseFailure = 0;
    std::uint64_t expectationMismatch = 0;
    std::uint64_t skippedByNewerTicket = 0;
    std::uint64_t placeholderWritten = 0;
    std::uint64_t unregisteredSlotWrites = 0;
    std::uint64_t unregisteredSlotCount = 0;
    std::uint64_t storeException = 0;
    std::uint64_t lockFailure = 0;
    std::uint64_t pendingOverwrite = 0;
    std::uint64_t generatedAtMissing = 0;    // 内訳（manifest の reason は generated_at_missing に統一）
    std::uint64_t generatedAtInvalid = 0;    // 内訳（非整数・0・負・範囲外）
};

class ClosureArtifactStore
{
public:
    static ClosureArtifactStore& instance() noexcept;

    // Engine の構築時 / 出力先の設定時だけ呼ぶ（publish callback から呼ばない）。
    // 同じ正規化 path は既存 slot を返し、latestIssued / lastWritten / slotCount_ を変えない。
    [[nodiscard]] std::uint32_t registerPath (const std::filesystem::path& outputPath);

    // publish 成功時（publish callback から呼ぶ）。lock も確保もしない。
    void notePublishedTicket (std::uint32_t slot, std::uint64_t ticket) noexcept;

    [[nodiscard]] ClosureWriteOutcome writeMeasured (const std::string& json,
                                                     const ClosureArtifactExpectation& expected,
                                                     std::uint32_t slot,
                                                     const std::filesystem::path& outputPath) noexcept;

    [[nodiscard]] ClosureArtifactSnapshot
        inspectAndEnsurePlaceholder (const std::filesystem::path& outputPath,
                                     std::string_view placeholderJson) noexcept;

    void recordPendingOverwrite() noexcept;

    [[nodiscard]] ClosureEvidenceCounters counters() const noexcept;

#if defined(CONVOPEQ_CLOSURE_EVIDENCE_TEST_SEAMS)
    // テスト専用（T21i / T21k / T12a）。
    [[nodiscard]] std::uint32_t slotForPathForTest (const std::filesystem::path& outputPath) const;
    void failNextRegisterPathForTest() noexcept;
    [[nodiscard]] std::uint64_t latestIssuedForTest (std::uint32_t slot) const noexcept;
    [[nodiscard]] std::uint64_t lastWrittenForTest (std::uint32_t slot) const noexcept;
    [[nodiscard]] std::uint32_t slotCountForTest() const noexcept;
#endif

private:
    ClosureArtifactStore() = default;

    struct Slot
    {
        std::atomic<std::uint64_t> latestIssued { 0 };   // publish 時に CAS max
        std::atomic<std::uint64_t> lastWritten { 0 };    // 書き込み成功時
        std::string key;                                 // 正規化済み絶対パス
    };

    [[nodiscard]] ClosureWriteOutcome
        writeMeasuredLocked (const std::string& json,
                             const ClosureArtifactExpectation& expected,
                             std::uint32_t slot,
                             const std::filesystem::path& outputPath) noexcept;

    [[nodiscard]] ClosureArtifactSnapshot
        inspectAndEnsurePlaceholderLocked (const std::filesystem::path& outputPath,
                                           std::string_view placeholderJson) noexcept;

    [[nodiscard]] std::uint32_t findSlotByKeyLocked (const std::string& key) const noexcept;

    mutable std::mutex fileMutex_;
    std::array<Slot, kClosureSlotCapacity> slots_ {};
    std::atomic<std::uint32_t> slotCount_ { 0 };

    std::atomic<std::uint64_t> writeSuccess_ { 0 };
    std::atomic<std::uint64_t> writeFailure_ { 0 };
    std::atomic<std::uint64_t> replaceFailure_ { 0 };
    std::atomic<std::uint64_t> parseFailure_ { 0 };
    std::atomic<std::uint64_t> expectationMismatch_ { 0 };
    std::atomic<std::uint64_t> skippedByNewerTicket_ { 0 };
    std::atomic<std::uint64_t> placeholderWritten_ { 0 };
    std::atomic<std::uint64_t> unregisteredSlotWrites_ { 0 };
    std::atomic<std::uint64_t> unregisteredSlotCount_ { 0 };
    std::atomic<std::uint64_t> storeException_ { 0 };
    std::atomic<std::uint64_t> lockFailure_ { 0 };
    std::atomic<std::uint64_t> pendingOverwrite_ { 0 };
    std::atomic<std::uint64_t> generatedAtMissing_ { 0 };
    std::atomic<std::uint64_t> generatedAtInvalid_ { 0 };

    std::atomic<bool> slotExhaustedLogged_ { false };
    std::atomic<bool> unregisteredLogged_ { false };

#if defined(CONVOPEQ_CLOSURE_EVIDENCE_TEST_SEAMS)
    std::atomic<bool> failNextRegisterPath_ { false };
#endif
};

}  // namespace convo::isr
