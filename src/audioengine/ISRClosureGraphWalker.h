#pragma once
#include <vector>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include "ISRClosure.h"

namespace convo::isr {

// 段階2: closure artifact の metadata。所有文字列で受け渡す（string_view は使わない）。
struct ClosureArtifactMetadata
{
    std::string runId;        // 所有
    std::string runToken;     // 所有
    std::uint64_t generatedAtNs = 0;
    std::uint64_t publishTicket = 0;
};

// 段階2: JSON の生成だけを行う（ファイルを触らない）。
//   書き込み・placeholder・鮮度判定は ClosureArtifactStore が単独で所有する。
class ClosureGraphWalker {
public:
    // 検証のみ。副作用を持たない（ファイルを書かない）。
    [[nodiscard]] bool validateGraph(const PayloadClosureDescriptor& closure,
                                     std::string_view validationError = {}) const;

    // JSON 文字列を組み立てる。例外は呼出し側（flush）が握る。
    [[nodiscard]] std::string renderClosureArtifact (const PayloadClosureDescriptor& closure,
                                                    bool valid,
                                                    std::string_view validationError,
                                                    const ClosureArtifactMetadata& metadata) const;
};

} // namespace convo::isr
