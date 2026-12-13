//==============================================================================
// SessionInitDiagnosticLog.h
//
// C09S-7 段階5（観測ログ）の整形と集計。純粋ヘッダ。
//
//   設計: doc/work113/20261206-0036_C09S7是正2点/stage5-log-design-r2.md
//   測定契約: measurement-plan-r4r3.md（R4 R3）
//
// このヘッダが持つもの:
//   - E0〜E9 の 1 行整形（1 イベント 1 行、共通前置 `[C09S7] `）
//   - retrySequenceId の系列管理（C09S7SequenceState）
//   - Unstable の Streak 集約（U_START / U_END / U_OPEN）
//   - `unavailable` 表記（kRateCaptureFailed を数値として出さない）
//
// このヘッダが持たないもの:
//   - ログの有効・無効の判定（呼び出し側が決める）
//   - 実際の出力（呼び出し側が juce::Logger::writeToLog へ渡す）
//
// 純粋ヘッダである理由: 学習ワーカーの実処理とテストが同じ関数を通るようにする。
// テストが製品コードを写す方式（段階0〜4 の回帰テスト）の限界を減らす。
//==============================================================================

#pragma once

#include "SessionInitRetryPolicy.h"
#include "AtomicAccess.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>

namespace convo
{

//------------------------------------------------------------------------------
// 値の表記
//------------------------------------------------------------------------------

// kRateCaptureFailed（INT_MIN）を実レートとして出さない。0 Hz も出さない。
// 取得できていない値はすべて `unavailable` にする（設計 R2 §4.6）。
inline constexpr std::string_view kC09S7Unavailable = "unavailable";

// レートの表記。有効な正の値だけを数値にする。
[[nodiscard]] inline std::string formatRetryRate(int rateHz)
{
    if (rateHz <= 0 || rateHz == kRateCaptureFailed)
        return std::string(kC09S7Unavailable);
    return std::to_string(rateHz);
}

// bitDepth の表記。0 以下は unavailable。
[[nodiscard]] inline std::string formatRetryDepth(int bitDepth)
{
    if (bitDepth <= 0)
        return std::string(kC09S7Unavailable);
    return std::to_string(bitDepth);
}

// bank の表記。負は unavailable（0 は有効な bank 番号）。
[[nodiscard]] inline std::string formatRetryBank(int bankIndex)
{
    if (bankIndex < 0 || bankIndex >= kRollbackCoeffBankCount)
        return std::string(kC09S7Unavailable);
    return std::to_string(bankIndex);
}

// sessionId の表記。0 は「DSP 未確定」なので unavailable。
[[nodiscard]] inline std::string formatRetrySessionId(std::uint64_t sessionId)
{
    if (sessionId == 0)
        return std::string(kC09S7Unavailable);
    return std::to_string(sessionId);
}

// 3 要素の表記（rate / depth / bank）。sessionId は含めない。
[[nodiscard]] inline std::string formatRetryCandidate(const RollbackSessionKey& key)
{
    return "rate=" + formatRetryRate(key.sampleRateHz)
         + " depth=" + formatRetryDepth(key.bitDepth)
         + " bank=" + formatRetryBank(key.adaptiveCoeffBankIndex);
}

// E5 の観測情報は 4 要素（rate / depth / bank / sid）。Owner 決定 §2.1。
// ただし changed 判定には sessionId を含めない。
[[nodiscard]] inline std::string formatRetryCandidateWithSession(const RollbackSessionKey& key)
{
    return formatRetryCandidate(key) + " sid=" + formatRetrySessionId(key.sessionId);
}

// 取得状態に応じた 4 要素の表記（Owner 決定 §4）。
//   Unstable の signature は SessionSignature{}（全 0）であり、銀行 0 や
//   レート 0 を実測値として出してはならない。4 要素すべてを unavailable にする。
//   Captured のときだけ個別フィールドの有効性判定を行う。
inline constexpr std::string_view kC09S7AllUnavailable =
    "rate=unavailable depth=unavailable bank=unavailable sid=unavailable";

[[nodiscard]] inline std::string formatCapturedCandidate(const RollbackSessionKey& key,
                                                         bool captured)
{
    if (! captured)
        return std::string(kC09S7AllUnavailable);
    return formatRetryCandidateWithSession(key);
}

[[nodiscard]] inline std::string_view failureReasonName(SessionInitFailureReason reason) noexcept
{
    switch (reason)
    {
        case SessionInitFailureReason::UnstableCapture:      return "unstable_capture";
        case SessionInitFailureReason::NoValidSampleRate:    return "no_valid_sample_rate";
        case SessionInitFailureReason::InconsistentSignature: return "inconsistent_signature";
        case SessionInitFailureReason::None:                 break;
    }
    return "none";
}

[[nodiscard]] inline std::string_view retryDecisionName(SessionInitRetryDecision decision) noexcept
{
    return decision == SessionInitRetryDecision::Attempt ? "Attempt" : "Wait";
}

[[nodiscard]] inline std::string_view retryConditionName(SessionInitRetryCondition condition) noexcept
{
    switch (condition)
    {
        case SessionInitRetryCondition::NotArmed:           return "not_armed";
        case SessionInitRetryCondition::UnstableRecovered:  return "unstable_recovered";
        case SessionInitRetryCondition::CandidateChanged:   return "candidate_changed";
        case SessionInitRetryCondition::EngineRateRecovered:return "engine_rate_recovered";
        case SessionInitRetryCondition::BackoffElapsed:     return "backoff_elapsed";
        case SessionInitRetryCondition::None:               break;
    }
    return "none";
}

// 条件 3 で「どの要素が変わったか」。3 要素だけを見る（sessionId は見ない）。
[[nodiscard]] inline std::string formatChangedElements(const RollbackSessionKey& before,
                                                       const RollbackSessionKey& after)
{
    std::string out;
    const auto add = [&out](std::string_view name)
    {
        if (! out.empty())
            out += ",";
        out += name;
    };

    if (before.sampleRateHz != after.sampleRateHz)
        add("rate");
    if (before.bitDepth != after.bitDepth)
        add("depth");
    if (before.adaptiveCoeffBankIndex != after.adaptiveCoeffBankIndex)
        add("bank");

    return out.empty() ? std::string("none") : out;
}

//------------------------------------------------------------------------------
// retrySequenceId の系列管理（設計 R2 §6）
//
//   - 系列は E1（初期化失敗）でのみ開始する（Owner 決定 §2.2）。
//   - `state.armed` とは独立に管理する。armed は成功で false に戻るだけであり、
//     3 要素の論理セッション変更を検出できない。
//   - counter は単調増加。系列を閉じても巻き戻さない。
//   - attemptIndex は系列内で実際に開始した初期化の通し番号（0 起点）。
//------------------------------------------------------------------------------
class C09S7SequenceState
{
public:
    // Worker 開始時に 1 回だけ呼ぶ。日付は現地日付、サフィックスは 32 桁 16 進。
    void beginRun(const char* localDateYYYYMMDD, const char* uuidHex32)
    {
        runId_.assign(localDateYYYYMMDD != nullptr ? localDateYYYYMMDD : "");
        runId_ += '-';
        runId_ += (uuidHex32 != nullptr ? uuidHex32 : "");
        counter_ = 0;
        close();
    }

    [[nodiscard]] const std::string& runId() const noexcept { return runId_; }
    [[nodiscard]] bool hasRunId() const noexcept { return ! runId_.empty(); }

    // E1（初期化失敗）。常に新しい系列を開く。
    //   3 要素の論理セッション変更で系列が閉じている場合も、ここで新規採番する。
    [[nodiscard]] std::string openOnFailure(const RollbackSessionKey& failedCandidate)
    {
        close();
        opened_ = true;
        // 束縛は「比較に使える候補」を得たときだけ行う。Unstable の候補は
        // SessionSignature{}（全 0）であり、束縛すると実在しないセッションと
        // 比較することになる。
        if (hasUsableRate(failedCandidate.sampleRateHz))
        {
            bound_ = true;
            boundKey_ = keyOf(failedCandidate);
        }
        ++counter_;
        attemptIndex_ = 0;
        currentId_ = runId_ + '-' + zeroPad6(counter_);
        return currentId_;
    }

    // E1 を出した後の attemptIndex（= 0）。
    [[nodiscard]] std::uint64_t attemptIndex() const noexcept { return attemptIndex_; }
    [[nodiscard]] bool opened() const noexcept { return opened_; }
    [[nodiscard]] const std::string& currentId() const noexcept { return currentId_; }
    [[nodiscard]] std::uint64_t counter() const noexcept { return counter_; }

    // E6 / E2 の判定で「系列の対象と違うセッションになったか」を見る。
    // 比較は 3 要素。sessionId は見ない（DSP 差し替えで 0 になり得る）。
    [[nodiscard]] bool isDifferentSession(const RollbackSessionKey& candidate) const noexcept
    {
        if (! bound_)
            return false;
        return ! sameSessionForCompare(boundKey_, keyOf(candidate));
    }

    // 系列の対象を 3 要素で更新する（Unstable で開始した系列が、後で
    // Captured の候補を得たときに束縛するため）。
    //   呼び出し側の条件に依存せず、関数内部で不変条件を守る（Owner 決定 §5）:
    //     - 全 0 の候補（Unstable）では束縛しない
    //     - 無効な sampleRate（0 以下 / kRateCaptureFailed）では束縛しない
    //     - 一度束縛したら別候補で上書きしない
    void bindIfUnbound(const RollbackSessionKey& candidate) noexcept
    {
        if (bound_)
            return;
        if (! hasUsableRate(candidate.sampleRateHz))
            return;
        bound_ = true;
        boundKey_ = keyOf(candidate);
    }

    // 実際の再試行開始（E7 の直前）。系列内なら +1、閉じていれば 0 から。
    // Owner 決定 §2.2: 閉じた系列の E7 は系列開始にしない。E1 が開始点である。
    //   ただし E1 を出せない経路（初回成功後の直接初期化）では、系列が無いまま
    //   E7 だけが出ないよう、呼び出し側が E7 を出さない。
    [[nodiscard]] std::uint64_t beginAttempt() noexcept
    {
        if (! opened_)
            return attemptIndex_;
        ++attemptIndex_;
        return attemptIndex_;
    }

    // E2 が持つ idx（これから行う試行の番号）。
    //   R4 R3: 初回初期化が 0、最初の再試行が 1。E1 が idx=0 を出した直後の
    //   E2 は「これから行う 1 回目の再試行」を指すので 1 になる。
    //   Wait の繰り返しでは attemptIndex_ が動かないため、この値も変わらない。
    [[nodiscard]] std::uint64_t pendingAttemptIndex() const noexcept
    {
        if (! opened_)
            return attemptIndex_;
        return attemptIndex_ + 1;
    }

    // 系列を閉じる（成功・3 要素変更・Worker 終了）。counter は戻さない。
    void close() noexcept
    {
        opened_ = false;
        bound_ = false;
        boundKey_ = {};
        attemptIndex_ = 0;
        currentId_.clear();
    }

    // 3 要素の論理セッション変更を検出したときに呼ぶ。
    //   系列を閉じるだけで、counter は据え置く（次の E1 が新規採番する）。
    void closeOnSessionChange() noexcept { close(); }

private:
    // 比較に使えるレートか。Unstable の 0 と kRateCaptureFailed（負）を弾く。
    [[nodiscard]] static constexpr bool hasUsableRate(int sampleRateHz) noexcept
    {
        return sampleRateHz > 0 && sampleRateHz != kRateCaptureFailed;
    }

    [[nodiscard]] static RollbackSessionKey keyOf(const RollbackSessionKey& candidate) noexcept
    {
        RollbackSessionKey key {};
        key.sampleRateHz = candidate.sampleRateHz;
        key.bitDepth = candidate.bitDepth;
        key.adaptiveCoeffBankIndex = candidate.adaptiveCoeffBankIndex;
        return key;   // sessionId は系列の同一性判定に使わない
    }

    [[nodiscard]] static std::string zeroPad6(std::uint64_t value)
    {
        char buffer[32] {};
        std::snprintf(buffer, sizeof(buffer), "%06llu",
                      static_cast<unsigned long long>(value));
        return std::string(buffer);
    }

    std::string runId_;
    std::string currentId_;
    RollbackSessionKey boundKey_ {};
    std::uint64_t counter_ = 0;
    std::uint64_t attemptIndex_ = 0;
    bool opened_ = false;
    bool bound_ = false;
};

//------------------------------------------------------------------------------
// Unstable の Streak 集約（設計 R2 §4）
//
//   3 つの値を区別する:
//     streakUnstableCount : その Streak 内の Unstable 発生回数
//     totalUnstableCount  : Worker 起動後の累積 Unstable 発生回数
//     ログ出力回数        : U_START / U_END / U_OPEN の行数
//
//   Unstable の各周では何も出力しない。開始・終了・未終了の 3 点だけである。
//------------------------------------------------------------------------------
class C09S7UnstableStreak
{
public:
    // Unstable を 1 回観測した。開始なら true（U_START を出す）。
    [[nodiscard]] bool observeUnstable() noexcept
    {
        ++totalUnstableCount_;
        if (open_)
        {
            ++streakUnstableCount_;
            return false;
        }

        open_ = true;
        ++streakNumber_;
        streakUnstableCount_ = 1;
        streakStartMs_ = 0;   // 呼び出し側が beginAt() で設定する
        return true;
    }

    // Unstable の後に Captured を観測した。開いていれば true（U_END を出す）。
    [[nodiscard]] bool observeCaptured() noexcept
    {
        if (! open_)
            return false;
        open_ = false;
        return true;
    }

    // Worker 終了時に Streak が継続していれば true（U_OPEN を出す）。
    [[nodiscard]] bool closeOnWorkerExit() noexcept
    {
        if (! open_)
            return false;
        open_ = false;
        return true;
    }

    void markStreakStartMs(std::uint64_t tMs) noexcept { streakStartMs_ = tMs; }

    [[nodiscard]] bool isOpen() const noexcept { return open_; }
    [[nodiscard]] std::uint64_t streakNumber() const noexcept { return streakNumber_; }
    [[nodiscard]] std::uint64_t streakUnstableCount() const noexcept { return streakUnstableCount_; }
    [[nodiscard]] std::uint64_t totalUnstableCount() const noexcept { return totalUnstableCount_; }
    [[nodiscard]] std::uint64_t streakStartMs() const noexcept { return streakStartMs_; }

private:
    std::uint64_t streakNumber_ = 0;
    std::uint64_t streakUnstableCount_ = 0;
    std::uint64_t totalUnstableCount_ = 0;
    std::uint64_t streakStartMs_ = 0;
    bool open_ = false;
};

//------------------------------------------------------------------------------
// 1 周分の出力可否（設計 R2 §3.6 / Owner 決定 §2.4）
//
//   E2 は armed == true かつ系列が開いているときだけ。未武装の初回評価
//   （条件 1）は再試行判定ではないので出さない。
//   E5 は条件 3、E6 は条件 2 / 4 のときだけ。
//   E7 は実際に再試行を開始するときだけ。
//
//   この判断をワーカーから切り出す理由: 「通常学習中に毎周ログが出ないこと」を
//   製品コードと同じ関数でテストできるようにするため。
//------------------------------------------------------------------------------
struct C09S7CycleEvents
{
    bool emitE2 = false;
    bool emitE5 = false;
    bool emitE6 = false;
    bool emitE7 = false;
};

[[nodiscard]] inline C09S7CycleEvents decideCycleEvents(bool gateArmed, bool sequenceOpened,
                                                        SessionInitRetryCondition condition,
                                                        bool willStartRetry) noexcept
{
    C09S7CycleEvents events;
    const bool inSequence = gateArmed && sequenceOpened;
    events.emitE2 = inSequence;
    events.emitE5 = inSequence && condition == SessionInitRetryCondition::CandidateChanged;
    events.emitE6 = inSequence
                    && (condition == SessionInitRetryCondition::UnstableRecovered
                        || condition == SessionInitRetryCondition::EngineRateRecovered);
    events.emitE7 = inSequence && willStartRetry;
    return events;
}

// Unstable の各周で出すイベントがあるか。常に false（毎周出力の禁止）。
[[nodiscard]] constexpr bool emitsEventOnEveryUnstableCycle() noexcept { return false; }

//------------------------------------------------------------------------------
// 1 周分の分岐（Owner 決定 §2 / §3）
//
//   Captured の周で「何をするか」を 1 つの値にまとめる。製品の Worker と
//   テストが同じ関数を通るため、テストが呼び出し順序を写す必要がない。
//
//   path:
//     SameAsActive  : 経路 A。学習を続ける。イベントなし。
//     Wait          : 経路 D の待機。イベントは E2 のみ（armed のとき）。
//     RetrySequence : 有効セッションが無い状態での再試行。E7 -> 初期化 -> E8。
//     SessionChange : 3 要素のセッション変更。新しい論理セッションの直接初期化。
//                     E7 / E8 を出さない。失敗したら E1 で新系列。
//
//   `sameAsActive == false` には 2 つの場合がある。
//     (a) 有効セッションがあり、候補が 3 要素で異なる  -> セッション変更
//     (b) 有効セッションが無い（初期化に失敗し続けている）-> 同一系列の再試行
//   Owner 決定 §2 が「直接初期化を E7 / E8 として記録しない」というのは (a) である。
//   (b) は系列内の再試行なので E7 / E8 を出す。
//------------------------------------------------------------------------------
enum class C09S7CyclePath : std::uint8_t
{
    SameAsActive = 0,
    Wait,
    RetrySequence,
    SessionChange
};

struct C09S7CyclePlan
{
    C09S7CyclePath path = C09S7CyclePath::SameAsActive;
    C09S7CycleEvents events {};
    // 直接初期化の前に旧系列を閉じるか（E2 / E5 / E6 を出した後）。
    bool closesOldSequence = false;
    // 直接初期化が失敗したときに E1 で新系列を開くか。
    bool opensNewSequenceOnFailure = false;
};

[[nodiscard]] inline C09S7CyclePlan planCycle(bool gateArmed, bool sequenceOpened,
                                              bool hasActiveSession, bool sameAsActive,
                                              SessionInitRetryCondition condition,
                                              bool gateAllowsAttempt) noexcept
{
    C09S7CyclePlan plan;

    // 優先順 1: 同一セッションなら学習継続。他のどの条件よりも先に判定する。
    if (sameAsActive)
    {
        // 経路 A: 学習継続。系列にも触らない。
        plan.path = C09S7CyclePath::SameAsActive;
        return plan;
    }

    // ここから先は経路 D（セッション変更、または有効セッション無し）。
    //   E7 は「系列内の再試行」だけ。直接初期化では出さない。
    //   ただし E2 / E5 / E6 の判定は従来の順序を維持する。
    plan.events = decideCycleEvents (gateArmed, sequenceOpened, condition, false);

    // 優先順 2: ゲートが Attempt を返さないなら待機。
    if (! gateAllowsAttempt)
    {
        plan.path = C09S7CyclePath::Wait;
        return plan;
    }

    // 優先順 3: 次のいずれかなら「新しい論理セッションの直接初期化」。
    //   - 有効セッションがある（セッション変更）
    //   - 条件 3（候補の変化）が成立した。hasActiveSession に関係なく、
    //     候補が変わったので旧系列は対象を失っている（Owner 決定 §3.2）
    //   - 系列が開いていない（初回の初期化失敗後の再試行で、
    //     だし E1 で開いているはずないが、安全側に直接初期化とする）
    const bool directInit = hasActiveSession
                            || condition == SessionInitRetryCondition::CandidateChanged
                            || ! sequenceOpened;

    if (directInit)
    {
        plan.path = C09S7CyclePath::SessionChange;
        plan.closesOldSequence = sequenceOpened;
        plan.opensNewSequenceOnFailure = true;
        return plan;
    }

    // 優先順 4: それ以外は同一系列の再試行。
    plan.path = C09S7CyclePath::RetrySequence;
    plan.events.emitE7 = true;
    return plan;
}

// 直接初期化（セッション変更）が失敗したときの系列処理（Owner 決定 §3）。
struct C09S7DirectInitFailure
{
    bool opensSequence = false;   // E1 で新系列を開くか
    bool reusesSequence = false;  // 既存系列を維持するか（E1 を出さない）
};

[[nodiscard]] constexpr C09S7DirectInitFailure planDirectInitFailure(
    bool sequenceOpened) noexcept
{
    C09S7DirectInitFailure plan;
    if (sequenceOpened)
        plan.reusesSequence = true;
    else
        plan.opensSequence = true;
    return plan;
}

//------------------------------------------------------------------------------
// E9（停止応答）の有効条件（Owner 決定 §6）
//
//   E9 は RB-35 測定時のみ出力する。汎用のロールバックテストマクロ
//   （CONVOPEQ_C09S7_ROLLBACK_TEST）は RB-35 専用ではないため、それだけを
//   出力条件にしてはならない。
//
//   ここでは「RB-35 測定中である」ことを明示的に表す状態を用意し、
//   測定の開始と終了で必ず切り替える。終了時に残留させない。
//
//   製品ビルドではこのクラス自体を使わない（呼び出し側が #if で囲む）。
//   setEnabled(true) を呼べるのは RB-35 の測定コードだけであり、
//   通常 CLI / GUI の停止経路からは決して true にならない。
//------------------------------------------------------------------------------
class C09S7Rb35Measurement
{
public:
    // RB-35 測定の開始時にだけ呼ぶ。戻り値は直前の状態。
    static bool begin() noexcept
    {
        return convo::exchangeAtomic (enabled_, true, std::memory_order_acq_rel);
    }

    // RB-35 測定の終了時に必ず呼ぶ（残留させない）。
    static void end() noexcept
    {
        convo::publishAtomic (enabled_, false, std::memory_order_release);
    }

    [[nodiscard]] static bool isActive() noexcept
    {
        return convo::consumeAtomic (enabled_, std::memory_order_acquire);
    }

private:
    // 測定制御側と Worker 側が並行に触るため atomic にする（Owner 決定 §3.4）。
    static inline std::atomic<bool> enabled_ { false };
};

// E9 を出してよいか。RB-35 測定中だけ true。
//   shouldEmitStopResponse() は logStopResponse() から呼ばれる。logStopResponse() は
//   学習ワーカーの非 RT 経路にしか存在しないため、ここで RT 制約は生じない。
[[nodiscard]] inline bool shouldEmitStopResponse() noexcept
{
    return C09S7Rb35Measurement::isActive();
}

//------------------------------------------------------------------------------
// 行の整形
//
//   共通部分を 1 か所にまとめ、フィールドの追加漏れを防ぐ。
//   1 イベント 1 行。末尾に改行を入れない（ロガーが付ける）。
//------------------------------------------------------------------------------
struct C09S7LineParts
{
    const char* ev = "";              // "E0" 〜 "E9" / "U_START" など
    std::uint64_t tMs = 0;
    const std::string* seq = nullptr; // nullptr なら none
    const std::uint64_t* idx = nullptr; // nullptr なら none
    std::string body;                 // イベント固有のフィールド
};

[[nodiscard]] inline std::string makeC09S7Line(const C09S7LineParts& parts)
{
    std::string line("[C09S7] ev=");
    line += parts.ev;
    line += " t_ms=";
    line += std::to_string(parts.tMs);
    line += " seq=";
    line += (parts.seq != nullptr && ! parts.seq->empty()) ? *parts.seq : std::string("none");
    line += " idx=";
    if (parts.idx != nullptr)
        line += std::to_string(*parts.idx);
    else
        line += "none";
    if (! parts.body.empty())
    {
        line += ' ';
        line += parts.body;
    }
    return line;
}

} // namespace convo
