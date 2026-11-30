#include "ISRClosureArtifactStore.h"

#include "AtomicAccess.h"
#include "ISREvidenceExporter.h"        // convo::isr::artifactRoot()
#include "ISREvidenceRunIdentity.h"

#include <chrono>
#include <cctype>
#include <fstream>
#include <system_error>
#include <thread>

#include <juce_core/juce_core.h>

namespace convo::isr {
namespace {

constexpr std::uintmax_t kMaxArtifactBytes = 256u * 1024u;

void bumpCounter (std::atomic<std::uint64_t>& counter) noexcept
{
    convo::fetchAddAtomic (counter, std::uint64_t { 1 }, std::memory_order_relaxed);
}

std::string normalisePathKey (const std::filesystem::path& path)
{
    std::error_code ec;
    auto absolute = std::filesystem::absolute (path, ec);
    if (ec || absolute.empty())
        absolute = path;

    std::error_code canonicalEc;
    auto resolved = std::filesystem::weakly_canonical (absolute, canonicalEc);
    if (canonicalEc || resolved.empty())
        resolved = absolute.lexically_normal();

    std::string key = resolved.generic_string();

#if defined(_WIN32)
    for (auto& c : key)
        c = static_cast<char> (std::tolower (static_cast<unsigned char> (c)));
#endif

    return key;
}

std::filesystem::path resolveOutputPath (const std::filesystem::path& outputPath)
{
    if (! outputPath.empty())
        return outputPath;

    return convo::isr::artifactRoot() / "closure_graph.json";
}

bool fileExistsAndNonEmpty (const std::filesystem::path& path) noexcept
{
    std::error_code ec;
    if (! std::filesystem::exists (path, ec) || ec)
        return false;

    return std::filesystem::file_size (path, ec) > 0 && ! ec;
}

bool readBoundedFile (const std::filesystem::path& path, std::string& out)
{
    std::error_code ec;
    const auto size = std::filesystem::file_size (path, ec);
    if (ec || size == 0 || size > kMaxArtifactBytes)
        return false;

    std::ifstream file (path, std::ios::binary);
    if (! file.is_open())
        return false;

    out.assign (static_cast<std::size_t> (size), '\0');
    file.read (out.data(), static_cast<std::streamsize> (size));

    return file.gcount() == static_cast<std::streamsize> (size);
}

void removeTmpBestEffort (const std::filesystem::path& tmpPath) noexcept
{
    if (tmpPath.empty())
        return;

    std::error_code ec;
    std::filesystem::remove (tmpPath, ec);
}

bool writeTextToTmp (const std::filesystem::path& tmpPath, std::string_view text)
{
    std::ofstream file (tmpPath, std::ios::binary | std::ios::trunc);
    if (! file.is_open())
        return false;

    file.write (text.data(), static_cast<std::streamsize> (text.size()));
    file.flush();
    if (! file.good())
        return false;

    file.close();
    return ! file.fail();
}

bool replaceWithRetry (const std::filesystem::path& tmpPath,
                       const std::filesystem::path& path,
                       std::error_code& ec) noexcept
{
    std::filesystem::rename (tmpPath, path, ec);
    if (! ec)
        return true;

    std::this_thread::sleep_for (std::chrono::milliseconds (2));
    ec.clear();
    std::filesystem::rename (tmpPath, path, ec);
    return ! ec;
}

const juce::DynamicObject* asObject (const juce::var& value) noexcept
{
    return value.getDynamicObject();
}

bool readUnsigned (const juce::var& value, std::uint64_t& out) noexcept
{
    if (value.isInt() || value.isInt64())
    {
        const auto asInt = static_cast<juce::int64> (value);
        if (asInt < 0)
            return false;

        out = static_cast<std::uint64_t> (asInt);
        return true;
    }

    // 小数・指数表記・int64 超過（isDouble）と、文字列・真偽値・配列・オブジェクト・欠落は拒否する。
    return false;
}

bool hasProperty (const juce::DynamicObject& obj, const char* name)
{
    return obj.hasProperty (juce::Identifier (name));
}

bool readStringProperty (const juce::DynamicObject& obj, const char* name, std::string& out)
{
    if (! hasProperty (obj, name))
        return false;

    const auto value = obj.getProperty (name);
    if (! value.isString())
        return false;

    out = value.toString().toStdString();
    return true;
}

bool propEqualsString (const juce::DynamicObject& obj, const char* name, std::string_view expected)
{
    std::string value;
    return readStringProperty (obj, name, value) && value == std::string (expected);
}

bool propEqualsUInt (const juce::DynamicObject& obj, const char* name, std::uint64_t expected)
{
    std::uint64_t value = 0;
    return readUnsigned (obj.getProperty (name), value) && value == expected;
}

bool parseJsonObject (std::string_view text, juce::var& parsed)
{
    const auto result = juce::JSON::parse (juce::String::fromUTF8 (text.data(),
                                                                 static_cast<int> (text.size())),
                                           parsed);
    if (result.failed())
        return false;

    return asObject (parsed) != nullptr;
}

// 書き込む直前に、読み戻した JSON が期待値と一致するかを検査する（§9.3）。
bool parseAndValidate (std::string_view text,
                       const ClosureArtifactExpectation& expected,
                       std::string& reason)
{
    juce::var parsed;

    if (! parseJsonObject (text, parsed))
    {
        reason = "parse_failed";
        return false;
    }

    const auto& obj = *asObject (parsed);
    const auto mismatch = [&reason]
    {
        reason = "expectation_mismatch";
        return false;
    };

    if (! propEqualsString (obj, "schema", "closure_graph_v1"))
        return mismatch();

    if (! propEqualsString (obj, "status", expected.valid ? "valid" : "invalid"))
        return mismatch();

    if (! propEqualsUInt (obj, "closureId", expected.closureId))
        return mismatch();

    if (! propEqualsUInt (obj, "nodeCount", expected.nodeCount))
        return mismatch();

    if (! propEqualsUInt (obj, "edgeCount", expected.edgeCount))
        return mismatch();

    if (! propEqualsUInt (obj, "externalMutableDependencies", expected.externalMutableDependencies))
        return mismatch();

    if (! propEqualsString (obj, "runId", expected.runId))
        return mismatch();

    if (! propEqualsString (obj, "runToken", expected.runToken))
        return mismatch();

    std::uint64_t generatedAtNs = 0;
    if (! readUnsigned (obj.getProperty ("generatedAtNs"), generatedAtNs)
        || generatedAtNs == 0
        || generatedAtNs != expected.generatedAtNs)
    {
        return mismatch();
    }

    std::uint64_t publishTicket = 0;
    if (! readUnsigned (obj.getProperty ("publishTicket"), publishTicket)
        || publishTicket == 0
        || publishTicket != expected.publishTicket)
    {
        return mismatch();
    }

    if (! expected.valid && ! obj.getProperty ("validationErrors").isArray())
        return mismatch();

    reason.clear();
    return true;
}

}  // namespace

ClosureArtifactStore& ClosureArtifactStore::instance() noexcept
{
    static ClosureArtifactStore store;
    return store;
}

std::uint32_t ClosureArtifactStore::registerPath (const std::filesystem::path& outputPath)
{
    std::lock_guard<std::mutex> lock (fileMutex_);

#if defined(CONVOPEQ_CLOSURE_EVIDENCE_TEST_SEAMS)
    if (convo::exchangeAtomic (failNextRegisterPath_, false, std::memory_order_acq_rel))
        throw std::system_error (std::make_error_code (std::errc::io_error),
                                 "failNextRegisterPathForTest");
#endif

    const auto key = normalisePathKey (resolveOutputPath (outputPath));

    const auto count = convo::consumeAtomic (slotCount_, std::memory_order_acquire);
    for (std::uint32_t i = 0; i < count; ++i)
    {
        if (slots_[i].key == key)
            return i;                       // 既存 slot。カウンタも slotCount_ も触らない
    }

    if (count >= kClosureSlotCapacity)
    {
        if (! convo::exchangeAtomic (slotExhaustedLogged_, true, std::memory_order_acq_rel))
            bumpCounter (unregisteredSlotCount_);

        return kNoClosureSlot;
    }

    slots_[count].key = key;
    convo::publishAtomic (slotCount_, count + 1u, std::memory_order_release);
    return count;
}

void ClosureArtifactStore::notePublishedTicket (std::uint32_t slot, std::uint64_t ticket) noexcept
{
    if (slot >= kClosureSlotCapacity)
        return;

    auto& cell = slots_[slot].latestIssued;
    auto current = convo::consumeAtomic (cell, std::memory_order_relaxed);

    while (current < ticket
           && ! convo::compareExchangeAtomic (cell, current, ticket,
                                              std::memory_order_relaxed,
                                              std::memory_order_relaxed))
    {
    }
}

ClosureWriteOutcome ClosureArtifactStore::writeMeasured (const std::string& json,
                                                        const ClosureArtifactExpectation& expected,
                                                        std::uint32_t slot,
                                                        const std::filesystem::path& outputPath) noexcept
{
    try
    {
        std::lock_guard<std::mutex> lock (fileMutex_);
        return writeMeasuredLocked (json, expected, slot, outputPath);
    }
    catch (...)
    {
        // ここに来るのは lock の取得失敗だけ。tmp はまだ作っていない。
        bumpCounter (writeFailure_);
        bumpCounter (lockFailure_);
        return ClosureWriteOutcome::Failed;
    }
}

ClosureWriteOutcome ClosureArtifactStore::writeMeasuredLocked (const std::string& json,
                                                              const ClosureArtifactExpectation& expected,
                                                              std::uint32_t slot,
                                                              const std::filesystem::path& outputPath) noexcept
{
    std::filesystem::path tmpPath;

    try
    {
        const auto path = resolveOutputPath (outputPath);
        tmpPath = path;
        tmpPath += ".tmp";

        if (slot >= kClosureSlotCapacity)
        {
            bumpCounter (unregisteredSlotWrites_);
            if (! convo::exchangeAtomic (unregisteredLogged_, true, std::memory_order_acq_rel))
                bumpCounter (unregisteredSlotCount_);
        }
        else
        {
            const auto written = convo::consumeAtomic (slots_[slot].lastWritten,
                                                       std::memory_order_relaxed);
            if (expected.publishTicket <= written)
            {
                bumpCounter (skippedByNewerTicket_);
                return ClosureWriteOutcome::SkippedByNewerTicket;
            }
        }

        std::error_code ec;
        std::filesystem::create_directories (path.parent_path(), ec);
        if (ec)
        {
            bumpCounter (writeFailure_);
            return ClosureWriteOutcome::Failed;
        }

        std::filesystem::remove (tmpPath, ec);

        if (! writeTextToTmp (tmpPath, json))
        {
            removeTmpBestEffort (tmpPath);
            bumpCounter (writeFailure_);
            return ClosureWriteOutcome::Failed;
        }

        std::string text;
        std::string reason;
        if (! readBoundedFile (tmpPath, text))
        {
            removeTmpBestEffort (tmpPath);
            bumpCounter (writeFailure_);
            return ClosureWriteOutcome::Failed;
        }

        if (! parseAndValidate (text, expected, reason))
        {
            removeTmpBestEffort (tmpPath);
            bumpCounter (reason == "parse_failed" ? parseFailure_ : expectationMismatch_);
            bumpCounter (writeFailure_);
            return ClosureWriteOutcome::Failed;
        }

        if (! replaceWithRetry (tmpPath, path, ec))
        {
            removeTmpBestEffort (tmpPath);
            bumpCounter (replaceFailure_);
            return ClosureWriteOutcome::Failed;
        }

        if (slot < kClosureSlotCapacity)
            convo::publishAtomic (slots_[slot].lastWritten, expected.publishTicket,
                                  std::memory_order_relaxed);

        bumpCounter (writeSuccess_);
        return ClosureWriteOutcome::Written;
    }
    catch (...)
    {
        removeTmpBestEffort (tmpPath);
        bumpCounter (writeFailure_);
        bumpCounter (storeException_);
        return ClosureWriteOutcome::Failed;
    }
}

std::uint32_t ClosureArtifactStore::findSlotByKeyLocked (const std::string& key) const noexcept
{
    const auto count = convo::consumeAtomic (slotCount_, std::memory_order_acquire);
    for (std::uint32_t i = 0; i < count; ++i)
    {
        if (slots_[i].key == key)
            return i;
    }

    return kNoClosureSlot;
}

ClosureArtifactSnapshot ClosureArtifactStore::inspectAndEnsurePlaceholder (const std::filesystem::path& outputPath,
                                                                           std::string_view placeholderJson) noexcept
{
    ClosureArtifactSnapshot snapshot;

    try
    {
        std::lock_guard<std::mutex> lock (fileMutex_);
        return inspectAndEnsurePlaceholderLocked (outputPath, placeholderJson);
    }
    catch (...)
    {
        bumpCounter (storeException_);
        snapshot.reason = "store_exception";
        return snapshot;
    }
}

ClosureArtifactSnapshot ClosureArtifactStore::inspectAndEnsurePlaceholderLocked (const std::filesystem::path& outputPath,
                                                                                 std::string_view placeholderJson) noexcept
{
    ClosureArtifactSnapshot snapshot;

    try
    {
        const auto path = resolveOutputPath (outputPath);
        const auto key = normalisePathKey (path);
        const auto slot = findSlotByKeyLocked (key);

        snapshot.exists = fileExistsAndNonEmpty (path);

        if (! snapshot.exists && ! placeholderJson.empty())
        {
            std::filesystem::path tmpPath;
            std::error_code ec;
            std::filesystem::create_directories (path.parent_path(), ec);

            if (! ec)
            {
                tmpPath = path;
                tmpPath += ".tmp";
                std::filesystem::remove (tmpPath, ec);

                if (writeTextToTmp (tmpPath, placeholderJson)
                    && replaceWithRetry (tmpPath, path, ec))
                {
                    bumpCounter (placeholderWritten_);
                    snapshot.exists = true;
                    tmpPath.clear();
                }

                removeTmpBestEffort (tmpPath);
            }
        }

        std::string text;
        if (! readBoundedFile (path, text))
        {
            snapshot.reason = snapshot.exists ? "empty_file" : "not_written_in_this_run";
            return snapshot;
        }

        juce::var parsed;
        if (! parseJsonObject (text, parsed))
        {
            snapshot.reason = "malformed_json";
            return snapshot;
        }

        const auto& obj = *asObject (parsed);

        if (! readStringProperty (obj, "provenance", snapshot.provenance)
            || snapshot.provenance.empty())
        {
            snapshot.provenance = "missing";
            snapshot.reason = "provenance_missing";
            return snapshot;
        }

        if (snapshot.provenance != "runtime")
        {
            snapshot.reason = "provenance_" + snapshot.provenance;
            return snapshot;
        }

        const auto expectedRunId = runtimeEvidenceRunId();
        if (! readStringProperty (obj, "runId", snapshot.runId) || snapshot.runId.empty())
        {
            snapshot.reason = "run_id_missing";
            return snapshot;
        }

        if (snapshot.runId != expectedRunId)
        {
            snapshot.reason = "run_id_mismatch";
            return snapshot;
        }

        std::uint64_t generatedAtNs = 0;
        if (! hasProperty (obj, "generatedAtNs"))
        {
            bumpCounter (generatedAtMissing_);
            snapshot.reason = "generated_at_missing";
            return snapshot;
        }

        if (! readUnsigned (obj.getProperty ("generatedAtNs"), generatedAtNs)
            || generatedAtNs == 0)
        {
            bumpCounter (generatedAtInvalid_);
            snapshot.reason = "generated_at_missing";
            return snapshot;
        }

        if (! readStringProperty (obj, "status", snapshot.status))
            snapshot.status = "missing";

        if (snapshot.status == "not_measured")
        {
            snapshot.reason = "status_not_measured";
            return snapshot;
        }

        std::string runToken;
        const auto expectedToken = evidenceRunTokenForScope (currentEvidenceScopeId());
        if (! readStringProperty (obj, "runToken", runToken) || runToken != expectedToken)
        {
            snapshot.reason = "run_token_mismatch";
            return snapshot;
        }

        std::uint64_t publishTicket = 0;
        if (! hasProperty (obj, "publishTicket"))
        {
            snapshot.reason = "publish_ticket_missing";
            return snapshot;
        }

        if (! readUnsigned (obj.getProperty ("publishTicket"), publishTicket)
            || publishTicket == 0)
        {
            snapshot.reason = "publish_ticket_missing";
            return snapshot;
        }

        if (slot >= kClosureSlotCapacity)
        {
            snapshot.reason = "publish_ticket_unregistered";
            return snapshot;
        }

        const auto latestIssued = convo::consumeAtomic (slots_[slot].latestIssued,
                                                        std::memory_order_relaxed);
        if (publishTicket != latestIssued)
        {
            snapshot.reason = "publish_ticket_mismatch";
            return snapshot;
        }

        snapshot.measured = true;
        snapshot.reason.clear();
        return snapshot;
    }
    catch (...)
    {
        bumpCounter (storeException_);
        snapshot.measured = false;
        snapshot.reason = "store_exception";
        return snapshot;
    }
}

void ClosureArtifactStore::recordPendingOverwrite() noexcept
{
    bumpCounter (pendingOverwrite_);
}

ClosureEvidenceCounters ClosureArtifactStore::counters() const noexcept
{
    ClosureEvidenceCounters out;
    out.writeSuccess = convo::consumeAtomic (writeSuccess_, std::memory_order_relaxed);
    out.writeFailure = convo::consumeAtomic (writeFailure_, std::memory_order_relaxed);
    out.replaceFailure = convo::consumeAtomic (replaceFailure_, std::memory_order_relaxed);
    out.parseFailure = convo::consumeAtomic (parseFailure_, std::memory_order_relaxed);
    out.expectationMismatch = convo::consumeAtomic (expectationMismatch_, std::memory_order_relaxed);
    out.skippedByNewerTicket = convo::consumeAtomic (skippedByNewerTicket_, std::memory_order_relaxed);
    out.placeholderWritten = convo::consumeAtomic (placeholderWritten_, std::memory_order_relaxed);
    out.unregisteredSlotWrites = convo::consumeAtomic (unregisteredSlotWrites_, std::memory_order_relaxed);
    out.unregisteredSlotCount = convo::consumeAtomic (unregisteredSlotCount_, std::memory_order_relaxed);
    out.storeException = convo::consumeAtomic (storeException_, std::memory_order_relaxed);
    out.lockFailure = convo::consumeAtomic (lockFailure_, std::memory_order_relaxed);
    out.pendingOverwrite = convo::consumeAtomic (pendingOverwrite_, std::memory_order_relaxed);
    out.generatedAtMissing = convo::consumeAtomic (generatedAtMissing_, std::memory_order_relaxed);
    out.generatedAtInvalid = convo::consumeAtomic (generatedAtInvalid_, std::memory_order_relaxed);
    return out;
}

#if defined(CONVOPEQ_CLOSURE_EVIDENCE_TEST_SEAMS)
std::uint32_t ClosureArtifactStore::slotForPathForTest (const std::filesystem::path& outputPath) const
{
    std::lock_guard<std::mutex> lock (fileMutex_);
    return findSlotByKeyLocked (normalisePathKey (resolveOutputPath (outputPath)));
}

void ClosureArtifactStore::failNextRegisterPathForTest() noexcept
{
    convo::publishAtomic (failNextRegisterPath_, true, std::memory_order_release);
}

std::uint64_t ClosureArtifactStore::latestIssuedForTest (std::uint32_t slot) const noexcept
{
    if (slot >= kClosureSlotCapacity)
        return 0;

    return convo::consumeAtomic (slots_[slot].latestIssued, std::memory_order_relaxed);
}

std::uint64_t ClosureArtifactStore::lastWrittenForTest (std::uint32_t slot) const noexcept
{
    if (slot >= kClosureSlotCapacity)
        return 0;

    return convo::consumeAtomic (slots_[slot].lastWritten, std::memory_order_relaxed);
}

std::uint32_t ClosureArtifactStore::slotCountForTest() const noexcept
{
    return convo::consumeAtomic (slotCount_, std::memory_order_acquire);
}
#endif

}  // namespace convo::isr
