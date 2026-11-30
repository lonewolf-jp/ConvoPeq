#pragma once

#include <cstdint>
#include <vector>
#include <functional>

namespace convo {
namespace isr {

/**
 * ISR 10層 Architecture Layer 3: Payload Closure Descriptor
 * JUCE callback での publication graph の integrity を検証する。
 */

/**
 * closure 内の依存ノード
 */
struct ClosureNodeRef
{
    uint32_t nodeId;
    uint32_t payloadTier;  // PayloadTier enum value
    uint32_t kind = 0;
    uint32_t ownership = 0;
    uint32_t mutability = 0;
    uint32_t lifetime = 0;
    uint32_t hbDomain = 0;
    uint32_t authority = 0;
    uint32_t allocator = 0;
};

/**
 * publication graph の整合性を記述する closure
 */
struct PayloadClosureDescriptor
{
    uint32_t closureId;
    std::vector<ClosureNodeRef> nodes;
    std::vector<uint32_t> edges;  // (from, to) pairs
    uint32_t externalMutableDependencies = 0;
};

/**
 * closure graph validator
 */
class ClosureValidator
{
public:
    // closure の integrity をチェック（cycle, dangling ref, etc.）
    bool validateClosureGraph(const PayloadClosureDescriptor& closure) const noexcept;

    // closure を登録
    void registerClosure(const PayloadClosureDescriptor& closure);

    // 全 closure を検証
    bool validateAllClosures() const noexcept;

private:
    std::vector<PayloadClosureDescriptor> registeredClosures_;
};


/**
 * 段階2: 確保なし・反復 DFS の closure validator が返す分類。
 *
 * TooManyNodes / TooManyEdges / TooLarge は「上限を超えたため構造を検査していない」
 * ことを表す。Valid / Invalid と混同しない（invalid と偽って書かないため）。
 */
enum class ClosureValidationStatus : std::uint8_t
{
    Valid = 0,
    Invalid,          // 構造的に不正（上限内、または edges が奇数）
    TooManyNodes,     // nodes のみ上限超過
    TooManyEdges,     // edge pair のみ上限超過
    TooLarge          // nodes と edge pair の両方が上限超過
};

struct ClosureValidationResult
{
    ClosureValidationStatus status = ClosureValidationStatus::Invalid;
    std::uint32_t nodeCount = 0;
    std::uint32_t edgeElementCount = 0;   // edges.size()（生の要素数）
    std::uint32_t edgePairCount = 0;      // edges.size() / 2
    const char* reason = "";
};

// 段階2 の閉包グラフ上限。builder の出力は最大 3 node / 2 pair。
inline constexpr std::size_t kClosureEvidenceMaxNodes = 8;
inline constexpr std::size_t kClosureEvidenceMaxEdgePairs = 16;

/**
 * 確保なし・再帰なしの閉包グラフ検証（段階2）。
 *
 * 判定順は固定である（上限より「edges が奇数」を先に評価する）。
 *   1. edges.size() % 2 != 0                  -> Invalid
 *   2. nodes > 8 かつ edgePair > 16            -> TooLarge
 *   3. nodes > 8                               -> TooManyNodes
 *   4. edgePair > 16                           -> TooManyEdges
 *   5. 構造検査（ClosureValidator と同じ順）    -> Valid / Invalid
 *
 * 呼出しは flush（MessageThread / shutdown）のみ。RT 経路と publish callback から
 * 呼ばない。例外を投げず、動的確保も行わない。
 */
[[nodiscard]] ClosureValidationResult
validateClosureGraphNoAlloc (const PayloadClosureDescriptor& closure) noexcept;

}  // namespace isr
}  // namespace convo
