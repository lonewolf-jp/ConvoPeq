#include "ISRClosure.h"
#include <functional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace convo {
namespace isr {

bool ClosureValidator::validateClosureGraph(const PayloadClosureDescriptor& closure) const noexcept
{
    if (closure.closureId == 0) {
        return false;
    }

    if (closure.nodes.empty()) {
        return false;
    }

    if ((closure.edges.size() % 2u) != 0u) {
        return false;
    }

    std::unordered_set<uint32_t> nodeIds;
    nodeIds.reserve(closure.nodes.size());

    for (const auto& node : closure.nodes) {
        if (node.nodeId == 0u) {
            return false;
        }

        if (node.kind == 0u
            || node.ownership == 0u
            || node.mutability == 0u
            || node.lifetime == 0u
            || node.hbDomain == 0u
            || node.authority == 0u
            || node.allocator == 0u) {
            return false;
        }

        if (!nodeIds.insert(node.nodeId).second) {
            return false;
        }
    }

    if (closure.externalMutableDependencies != 0u) {
        return false;
    }

    std::unordered_map<uint32_t, std::vector<uint32_t>> graph;
    graph.reserve(closure.nodes.size());

    for (std::size_t i = 0; i < closure.edges.size(); i += 2u) {
        const uint32_t from = closure.edges[i];
        const uint32_t to = closure.edges[i + 1u];

        if (nodeIds.find(from) == nodeIds.end() || nodeIds.find(to) == nodeIds.end()) {
            return false;
        }

        graph[from].push_back(to);
    }

    enum class Color : uint8_t { White = 0, Gray = 1, Black = 2 };
    std::unordered_map<uint32_t, Color> color;
    color.reserve(closure.nodes.size());
    for (const auto& id : nodeIds) {
        color.emplace(id, Color::White);
    }

    std::function<bool(uint32_t)> dfs = [&](uint32_t nodeId) -> bool {
        color[nodeId] = Color::Gray;
        const auto iter = graph.find(nodeId);
        if (iter != graph.end()) {
            for (const uint32_t next : iter->second) {
                const auto state = color[next];
                if (state == Color::Gray) {
                    return false;
                }
                if (state == Color::White && !dfs(next)) {
                    return false;
                }
            }
        }
        color[nodeId] = Color::Black;
        return true;
    };

    for (const auto& id : nodeIds) {
        if (color[id] == Color::White && !dfs(id)) {
            return false;
        }
    }

    return true;
}


namespace {

// 段階2: nodeId -> 添字の写像は線形探索（最大 8 要素）。確保しない。
std::uint32_t findNodeIndex (const std::uint32_t* ids, std::uint32_t count, std::uint32_t id) noexcept
{
    for (std::uint32_t i = 0; i < count; ++i)
    {
        if (ids[i] == id)
        {
            return i;
        }
    }

    return count;
}

}  // namespace

ClosureValidationResult validateClosureGraphNoAlloc (const PayloadClosureDescriptor& closure) noexcept
{
    ClosureValidationResult result;
    result.nodeCount = static_cast<std::uint32_t>(closure.nodes.size());
    result.edgeElementCount = static_cast<std::uint32_t>(closure.edges.size());
    result.edgePairCount = result.edgeElementCount / 2u;

    // 1) 奇数は構造不正。上限より先に評価する（pair 数 17 との矛盾を避ける）。
    if ((closure.edges.size() % 2u) != 0u)
    {
        result.status = ClosureValidationStatus::Invalid;
        result.reason = "edges_odd";
        return result;
    }

    const bool tooManyNodes = closure.nodes.size() > kClosureEvidenceMaxNodes;
    const bool tooManyEdges = result.edgePairCount > kClosureEvidenceMaxEdgePairs;

    if (tooManyNodes && tooManyEdges)
    {
        result.status = ClosureValidationStatus::TooLarge;
        result.reason = "too_large";
        return result;
    }

    if (tooManyNodes)
    {
        result.status = ClosureValidationStatus::TooManyNodes;
        result.reason = "too_many_nodes";
        return result;
    }

    if (tooManyEdges)
    {
        result.status = ClosureValidationStatus::TooManyEdges;
        result.reason = "too_many_edges";
        return result;
    }

    // 2) ここから構造検査（既存 ClosureValidator と同じ順序）。
    if (closure.closureId == 0u)
    {
        result.status = ClosureValidationStatus::Invalid;
        result.reason = "closure_id_zero";
        return result;
    }

    if (closure.nodes.empty())
    {
        result.status = ClosureValidationStatus::Invalid;
        result.reason = "empty_nodes";
        return result;
    }

    std::uint32_t ids[kClosureEvidenceMaxNodes] {};
    const auto n = static_cast<std::uint32_t>(closure.nodes.size());

    for (std::uint32_t i = 0; i < n; ++i)
    {
        const auto& node = closure.nodes[i];

        if (node.nodeId == 0u)
        {
            result.status = ClosureValidationStatus::Invalid;
            result.reason = "node_id_zero";
            return result;
        }

        if (node.kind == 0u
            || node.ownership == 0u
            || node.mutability == 0u
            || node.lifetime == 0u
            || node.hbDomain == 0u
            || node.authority == 0u
            || node.allocator == 0u)
        {
            result.status = ClosureValidationStatus::Invalid;
            result.reason = "node_attribute_zero";
            return result;
        }

        ids[i] = node.nodeId;
    }

    for (std::uint32_t i = 0; i < n; ++i)
    {
        for (std::uint32_t j = i + 1u; j < n; ++j)
        {
            if (ids[i] == ids[j])
            {
                result.status = ClosureValidationStatus::Invalid;
                result.reason = "node_id_duplicate";
                return result;
            }
        }
    }

    if (closure.externalMutableDependencies != 0u)
    {
        result.status = ClosureValidationStatus::Invalid;
        result.reason = "external_mutable_dependencies";
        return result;
    }

    std::uint32_t edgeFromIdx[kClosureEvidenceMaxEdgePairs] {};
    std::uint32_t edgeToIdx[kClosureEvidenceMaxEdgePairs] {};

    for (std::uint32_t pair = 0; pair < result.edgePairCount; ++pair)
    {
        const std::uint32_t from = closure.edges[static_cast<std::size_t>(pair) * 2u];
        const std::uint32_t to = closure.edges[static_cast<std::size_t>(pair) * 2u + 1u];
        const std::uint32_t fromIdx = findNodeIndex (ids, n, from);
        const std::uint32_t toIdx = findNodeIndex (ids, n, to);

        if (fromIdx >= n || toIdx >= n)
        {
            result.status = ClosureValidationStatus::Invalid;
            result.reason = "dangling_edge";
            return result;
        }

        edgeFromIdx[pair] = fromIdx;
        edgeToIdx[pair] = toIdx;
    }

    // 3) 反復 DFS（3 色・明示スタック）。再帰も std::function も使わない。
    struct Frame
    {
        std::uint32_t index;
        std::uint32_t nextEdge;
    };

    std::uint8_t color[kClosureEvidenceMaxNodes] {};
    Frame stack[kClosureEvidenceMaxNodes] {};

    for (std::uint32_t start = 0; start < n; ++start)
    {
        if (color[start] != 0u)
        {
            continue;
        }

        std::uint32_t sp = 0;
        stack[sp++] = Frame { start, 0 };
        color[start] = 1;

        while (sp > 0)
        {
            const std::uint32_t top = sp - 1;

            if (stack[top].nextEdge >= result.edgePairCount)
            {
                color[stack[top].index] = 2;
                --sp;
                continue;
            }

            const std::uint32_t pair = stack[top].nextEdge++;

            if (edgeFromIdx[pair] != stack[top].index)
            {
                continue;                                    // この node の out-edge ではない
            }

            const std::uint32_t to = edgeToIdx[pair];

            if (color[to] == 1u)
            {
                result.status = ClosureValidationStatus::Invalid;
                result.reason = "cycle";
                return result;
            }

            if (color[to] == 0u)
            {
                color[to] = 1;
                stack[sp++] = Frame { to, 0 };
            }
        }
    }

    result.status = ClosureValidationStatus::Valid;
    result.reason = "";
    return result;
}

void ClosureValidator::registerClosure(const PayloadClosureDescriptor& closure)
{
    if (validateClosureGraph(closure)) {
        registeredClosures_.push_back(closure);
    }
}

bool ClosureValidator::validateAllClosures() const noexcept
{
    for (const auto& closure : registeredClosures_) {
        if (!validateClosureGraph(closure)) {
            return false;
        }
    }
    return true;
}

}  // namespace isr
}  // namespace convo
