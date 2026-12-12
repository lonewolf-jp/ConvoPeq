#pragma once

//==============================================================================
// RollbackSessionMatch.h
//
// C09S-7 (P0-C): rollback snapshot と現在セッションの照合を純粋関数として提供する。
//
//   設計: doc/work113/20261204-0008-P0_C-C世代競合是正/C09S7-rollback-generation.md
//         §4.2（sessionId == 0 は常に無効）/ §4.3（値域と内部整合性）/ §4.4（照合）
//
//   方針:
//     - AudioEngine.h を include しない（RT 経路の依存を持ち込まない）。
//       `<cstdint>` だけで完結する。
//     - AudioEngine.h の定数（kNumAdaptiveCoeffBanks 等）との一致は
//       NoiseShaperLearner.cpp の static_assert で固定する（設計 §6.9）。
//     - 判定ロジックを製品とテストで共有する。テスト側に写しを作らない。
//==============================================================================

#include <cstdint>

namespace convo
{

// AudioEngine.h の kNumAdaptiveCoeffBanks（180）と一致する。
inline constexpr int kRollbackCoeffBankCount = 180;
// AudioEngine.h の kAdaptiveNoiseShaperSampleRateBankCount（10）と一致する。
inline constexpr int kRollbackSampleRateBankCount = 10;
// AudioEngine.h の kAdaptiveBitDepthCount（3）と一致する。
inline constexpr int kRollbackBitDepthCount = 3;
// AudioEngine.h の kLearningModeCount（6）と一致する。
inline constexpr int kRollbackLearningModeCount = 6;

// 複合バンク番号の成分分解に使う 1 サンプルレートあたりの番号数（3 * 6 = 18）。
inline constexpr int kRollbackBanksPerSampleRate =
    kRollbackBitDepthCount * kRollbackLearningModeCount;

// 代表サンプルレート（昇順）。AudioEngine の
// kAdaptiveSupportedSampleRatesHz_helpers と同じ値・同じ順序である。
// 値の一致は NoiseShaperLearner.cpp の static_assert で固定する。
inline constexpr int kRollbackSampleRatesHz[kRollbackSampleRateBankCount] = {
    44100, 48000, 88200, 96000, 176400, 192000, 352800, 384000, 705600, 768000
};

// セッション同一性の 4 要素（設計 §4.1）。
//   sessionId              : dsp->currentCaptureSessionId（DSP 差し替えで変わる）
//   sampleRateHz           : 学習の前提
//   bitDepth               : 学習の前提
//   adaptiveCoeffBankIndex : 複合バンク番号（0..179）
struct RollbackSessionKey
{
    std::uint64_t sessionId = 0;
    int sampleRateHz = 0;
    int bitDepth = 0;
    int adaptiveCoeffBankIndex = 0;
};

enum class RollbackMatchResult : std::uint8_t
{
    Match = 0,
    InvalidSnapshotSession,   // snapshot 側が無効（sessionId == 0 / 値域 / 内部不整合）
    InvalidCurrentSession,    // 現在側が無効（sessionId == 0 / 値域 / 内部不整合）
    Mismatch                  // 両側とも有効だが 4 要素のいずれかが不一致
};

// 署名の sampleRateHz（整数）から最近傍のサンプルレート bank を求める。
// AudioEngine::resolveAdaptiveCoeffBankIndex() と同じ規則:
//   絶対距離が最小。同距離なら先に見つかった方（小さい bank）を残す。
// sampleRateHz は int 全域を取り得るため、距離は long long で計算する
// （int の減算は INT_MIN/INT_MAX 付近でオーバーフローする）。
[[nodiscard]] constexpr int nearestBankOf(int sampleRateHz) noexcept
{
    int bestIndex = 0;
    long long bestDistance = -1;

    for (int bankIndex = 0; bankIndex < kRollbackSampleRateBankCount; ++bankIndex)
    {
        const long long distance =
            static_cast<long long>(sampleRateHz)
            - static_cast<long long>(kRollbackSampleRatesHz[bankIndex]);
        const long long magnitude = distance < 0 ? -distance : distance;

        if (bestDistance < 0 || magnitude < bestDistance)
        {
            bestDistance = magnitude;
            bestIndex = bankIndex;
        }
    }

    return bestIndex;
}

// bitDepth から bit-depth 成分を取り出す。AudioEngine::getAdaptiveBitDepthIndex()
// と同じ規則（16 以下 -> 0 / 24 以下 -> 1 / それ以外 -> 2）。
[[nodiscard]] constexpr int rollbackBitDepthIndex(int bitDepth) noexcept
{
    return (bitDepth <= 16) ? 0 : (bitDepth <= 24 ? 1 : 2);
}

// 署名 1 つが「値域内かつ内部整合」かを判定する純粋関数（設計 §4.3）。
//   - sampleRateHz > 0
//   - bitDepth > 0
//   - adaptiveCoeffBankIndex が [0, kRollbackCoeffBankCount)
//   - bank の bdIdx と bitDepth の対応が一致する
//   - bank の srBank と sampleRateHz の最近傍 bank が一致する
// sessionId は見ない（0 の拒否は照合側の責務。設計 §4.3.1）。
[[nodiscard]] constexpr bool isConsistentSessionKey(const RollbackSessionKey& key) noexcept
{
    if (key.sampleRateHz <= 0)
        return false;
    if (key.bitDepth <= 0)
        return false;
    if (key.adaptiveCoeffBankIndex < 0
        || key.adaptiveCoeffBankIndex >= kRollbackCoeffBankCount)
        return false;

    // 範囲内のときだけ成分分解する（範囲外 bank を先に分解しない。設計 §4.3.2）。
    const int srBank = key.adaptiveCoeffBankIndex / kRollbackBanksPerSampleRate;
    const int bdIdx = (key.adaptiveCoeffBankIndex / kRollbackLearningModeCount)
                      % kRollbackBitDepthCount;
    // modeIdx = bank % kRollbackLearningModeCount は範囲内 bank では常に [0, 6) に
    // 収まるため、追加の範囲検査は行わない（設計 §4.3.5）。

    if (rollbackBitDepthIndex(key.bitDepth) != bdIdx)
        return false;
    if (nearestBankOf(key.sampleRateHz) != srBank)
        return false;

    return true;
}

// snapshot と現在側の照合（設計 §4.4 の判定順を固定する）。
//   1. snapshot の sessionId == 0        -> InvalidSnapshotSession
//   2. snapshot の値域・内部整合性       -> InvalidSnapshotSession
//   3. current の sessionId == 0         -> InvalidCurrentSession
//   4. current の値域・内部整合性        -> InvalidCurrentSession
//   5. 4 要素の一致                      -> Match / Mismatch
// 両側が同じ不整合署名でも Match にしない（RB-19）。
[[nodiscard]] constexpr RollbackMatchResult evaluateRollbackSessionMatch(
    const RollbackSessionKey& snapshot, const RollbackSessionKey& current) noexcept
{
    if (snapshot.sessionId == 0)
        return RollbackMatchResult::InvalidSnapshotSession;
    if (! isConsistentSessionKey(snapshot))
        return RollbackMatchResult::InvalidSnapshotSession;
    if (current.sessionId == 0)
        return RollbackMatchResult::InvalidCurrentSession;
    if (! isConsistentSessionKey(current))
        return RollbackMatchResult::InvalidCurrentSession;

    if (snapshot.sessionId == current.sessionId
        && snapshot.sampleRateHz == current.sampleRateHz
        && snapshot.bitDepth == current.bitDepth
        && snapshot.adaptiveCoeffBankIndex == current.adaptiveCoeffBankIndex)
        return RollbackMatchResult::Match;

    return RollbackMatchResult::Mismatch;
}

} // namespace convo
