#include "ISRClosureGraphWalker.h"
#include <cstdio>
#include <sstream>
#include <string>

namespace convo::isr {

namespace {
const char* buildModeName() noexcept
{
#if defined(NDEBUG)
    return "Release";
#elif defined(JUCE_DEBUG)
    return "Debug";
#else
    return "CI";
#endif
}

// JSON 仕様 (RFC 8259) に基づき全制御文字をエスケープする。
void appendJsonEscaped (std::string& out, std::string_view text)
{
    for (char c : text) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[16];
                    std::snprintf(buf, sizeof(buf), "\\u%04x",
                        static_cast<unsigned int>(static_cast<unsigned char>(c)));
                    out += buf;
                } else {
                    out += c;
                }
                break;
        }
    }
}
} // namespace

bool ClosureGraphWalker::validateGraph(const PayloadClosureDescriptor& closure,
                                       std::string_view /*validationError*/) const {
    // 検証のみ。ファイルを書かない（段階2: publish 前に artifact を書く経路を持たない）。
    ClosureValidator validator;
    return validator.validateClosureGraph(closure);
}

std::string ClosureGraphWalker::renderClosureArtifact (const PayloadClosureDescriptor& closure,
                                                       bool valid,
                                                       std::string_view validationError,
                                                       const ClosureArtifactMetadata& metadata) const {
    bool descriptorCoverageComplete = true;
    for (const auto& node : closure.nodes) {
        const bool nodeCovered = node.kind != 0u
            && node.ownership != 0u
            && node.mutability != 0u
            && node.lifetime != 0u
            && node.hbDomain != 0u
            && node.authority != 0u
            && node.allocator != 0u;
        if (!nodeCovered) {
            descriptorCoverageComplete = false;
            break;
        }
    }

    std::ostringstream json;
    json << "{\n";
    json << "  \"schema\": \"closure_graph_v1\",\n";
    // ★ B-11 A-1: 生成主体（この walker）が実測由来を名乗る。エクスポータは付与しない。
    json << "  \"provenance\": \"runtime\",\n";
    json << "  \"buildMode\": \"" << buildModeName() << "\",\n";
    json << "  \"timestamp_ns\": " << metadata.generatedAtNs << ",\n";
    json << "  \"generatedAtNs\": " << metadata.generatedAtNs << ",\n";
    json << "  \"clockDomain\": \"unix-epoch-ns\",\n";   // ★ P1-A
    std::string runIdEscaped;
    appendJsonEscaped (runIdEscaped, metadata.runId);
    json << "  \"runId\": \"" << runIdEscaped << "\",\n";

    std::string runTokenEscaped;
    appendJsonEscaped (runTokenEscaped, metadata.runToken);
    json << "  \"runToken\": \"" << runTokenEscaped << "\",\n";
    json << "  \"publishTicket\": " << metadata.publishTicket << ",\n";
    json << "  \"status\": \"" << (valid ? "valid" : "invalid") << "\",\n";
    json << "  \"closureId\": " << closure.closureId << ",\n";
    json << "  \"nodeCount\": " << closure.nodes.size() << ",\n";
    json << "  \"edgeCount\": " << (closure.edges.size() / 2u) << ",\n";
    json << "  \"descriptorCoverageComplete\": " << (descriptorCoverageComplete ? "true" : "false") << ",\n";
    json << "  \"externalMutableDependencies\": " << closure.externalMutableDependencies << ",\n";
    json << "  \"validationErrors\": [";
    if (!valid) {
        std::string escaped;
        appendJsonEscaped (escaped, validationError);
        json << "\"" << escaped << "\"";
    }
    json << "]\n";
    json << "}\n";

    return json.str();
}

} // namespace convo::isr
