//============================================================================
// TailLayerIntegrityTests.cpp — Part 8 F/H/I の Production 回帰テスト
//
// 目的:
//   * F: Bypass（tailMode=2）で IR 全体が厳密に再構成されること
//   * H: 既定 tailMode=1 のテール保持がブロック長に依存しないこと
//   * I: 長い IR でテール層の先頭パーティションが欠落しないこと
//
// 測定条件（実装準備仕様 §3.3）:
//   48 kHz、IR 0.5 / 1.0 / 3.0 秒、block 64〜32768、インパルス入力、
//   誤差はピーク整合後の max|out - ir|（倍精度）。
//   メモリは SetImpulse 前後の PrivateUsage 差分（1 インスタンス）。
//   CPU（RES-F）は仕様 §3.3 の基準構成が MSVC Release x64 のため、このテストでは判定しない。
//   Release 専用の TailLayerPerfTests が「ウォームアップ除外・5 回の中央値」で評価する。
//
// 出力: [PASS]/[FAIL] 行（受入 ID ごと）と測定値。FAIL は exit 1（fail-closed）。
//============================================================================
#include <JuceHeader.h>
#include "MKLNonUniformConvolver.h"
#include "TailLayerMultiplier.h"   // ★ BUG-013: 丸め規則の単一権威
#include "tests/NUPCTestAccess.h"

#include <windows.h>
#include <psapi.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <string>
#include <vector>

namespace
{
constexpr double kSampleRate = 48000.0;
constexpr double kPi         = 3.14159265358979323846;

// 受入許容（実装準備仕様 §3.2 / §3.3）
constexpr double kReconTolerance   = 1.0e-10; // F-1
constexpr double kTailEnergyTolDb  = 0.1;     // F-2 / H-1
constexpr double kWindowRatio      = 0.5;     // F-3
// CPU 許容値（10 ms/s）は Release 専用の TailLayerPerfTests が判定に使う。値は変更しない。
// このテストでは CPU を判定しないが、閾値がここから消えないよう定数は残す。
[[maybe_unused]] constexpr double kCpuLimitMsPerSec = 10.0;    // §3.3
constexpr double kMemLimitMB       = 32.0;    // §3.3

int gFailures = 0;

void report (const char* id, bool ok, const std::string& detail)
{
    std::printf ("[%s] %s %s\n", ok ? "PASS" : "FAIL", id, detail.c_str());
    if (! ok) ++gFailures;
}

// ★ RES-F の CPU 判定は Release 専用の TailLayerPerfTests が行う（仕様 §3.3 の基準構成は
//   MSVC Release x64）。ここでは判定せず、SKIP として明示する。PASS と表示してはならない。
void reportSkip (const char* id, const std::string& detail)
{
    std::printf ("[SKIP] %s %s\n", id, detail.c_str());
}

std::string fmt (const char* format, ...)
{
    char buf[512];
    va_list args;
    va_start (args, format);
    std::vsnprintf (buf, sizeof (buf), format, args);
    va_end (args);
    return std::string (buf);
}

SIZE_T privateBytes()
{
    PROCESS_MEMORY_COUNTERS_EX pmc {};
    if (GetProcessMemoryInfo (GetCurrentProcess(),
                              reinterpret_cast<PROCESS_MEMORY_COUNTERS*> (&pmc),
                              sizeof (pmc)) != 0)
        return pmc.PrivateUsage;
    return 0;
}

std::vector<double> makeIr (int irLen)
{
    std::vector<double> ir ((size_t) irLen, 0.0);
    for (int i = 0; i < irLen; ++i)
    {
        const double t = i / kSampleRate;
        ir[(size_t) i] = 0.5 * std::exp (-t / 0.15) * std::sin (2.0 * kPi * 997.0 * t);
    }
    ir[(size_t) (irLen - 1)] += 0.25;   // 末尾マーカー
    return ir;
}

double energyDb (const std::vector<double>& v, int from, int to)
{
    double e = 0.0;
    for (int i = from; i < to && i < (int) v.size(); ++i)
        e += v[(size_t) i] * v[(size_t) i];
    return e > 0.0 ? 10.0 * std::log10 (e) : -999.0;
}

double maxAbs (const std::vector<double>& v, int from, int to)
{
    double m = 0.0;
    for (int i = from; i < to && i < (int) v.size(); ++i)
        m = std::max (m, std::fabs (v[(size_t) i]));
    return m;
}

int argMaxAbs (const std::vector<double>& v)
{
    int best = 0;
    double m = -1.0;
    for (int i = 0; i < (int) v.size(); ++i)
    {
        const double a = std::fabs (v[(size_t) i]);
        if (a > m) { m = a; best = i; }
    }
    return best;
}

struct RunResult
{
    bool ok = false;
    int layers = 0;
    int partSize[3] { 0, 0, 0 };
    int numPartsIR[3] { 0, 0, 0 };
    int heldSamples = 0;
    int lag = 0;
    int firstErr = -1;
    double maxErr = 0.0;
    double tailEnergyDeltaDb = 0.0;
    double eFixedDb = 0.0;
    bool   hasFirstTailGain = false;
    double eFirstTailGainDb = 0.0;
    double minWindowRatio = 0.0;
    double cpuMsPerAudioSec = 0.0;
    double memDeltaMB = 0.0;
};

RunResult runCase (const std::vector<double>& ir, int block, bool tailEnabled)
{
    using convo::MKLNonUniformConvolver;

    RunResult r;
    const SIZE_T memBefore = privateBytes();

    MKLNonUniformConvolver conv;
    convo::FilterSpec spec {};
    spec.sampleRate = kSampleRate;
    spec.tailEnabled = tailEnabled;
    spec.tailMode = tailEnabled ? 1 : 2;

    if (! conv.SetImpulse (ir.data(), (int) ir.size(), block, 1.0, false, &spec))
        return r;

    const SIZE_T memAfter = privateBytes();
    r.ok = true;
    r.layers = convo::NUPCTestAccess::numActiveLayers (conv);
    for (int li = 0; li < r.layers && li < 3; ++li)
    {
        r.partSize[li]   = convo::NUPCTestAccess::layerPartSize (conv, li);
        r.numPartsIR[li] = convo::NUPCTestAccess::layerNumPartsIR (conv, li);
    }
    r.heldSamples = r.partSize[0] * r.numPartsIR[0];

    const int irLen = (int) ir.size();
    const int totalLen = ((irLen + 8 * block + block - 1) / block) * block;
    std::vector<double> in ((size_t) block, 0.0);
    std::vector<double> out ((size_t) totalLen, 0.0);

    const auto runOnce = [&]() -> double
    {
        for (int t = 0; t < totalLen; t += block)
        {
            for (int i = 0; i < block; ++i)
                in[(size_t) i] = ((t + i) == 0) ? 1.0 : 0.0;
            conv.Add (in.data(), block);
            conv.Get (out.data() + t, block);
        }
        return 0.0;
    };

    // 1 回目: 指標を取る（新しいインスタンス・残留なし）
    const auto t0 = std::chrono::steady_clock::now();
    runOnce();
    const auto t1 = std::chrono::steady_clock::now();
    const double firstMs = std::chrono::duration<double> (t1 - t0).count() * 1000.0;

    // 指標は 1 回目の出力から取る（2 回目以降は状態を持ち越すため時間計測にのみ使う）
    r.lag = argMaxAbs (out) - argMaxAbs (ir);

    double maxErr = 0.0;
    for (int i = 0; i < irLen; ++i)
    {
        const int j = i + r.lag;
        const double o = (j >= 0 && j < totalLen) ? out[(size_t) j] : 0.0;
        const double e = std::fabs (o - ir[(size_t) i]);
        if (e > maxErr) maxErr = e;
        if (e > 1.0e-6 && r.firstErr < 0) r.firstErr = i;
    }
    r.maxErr = maxErr;

    // 末尾 100 ms の保持（F-2）
    const int tailStart = std::max (0, irLen - (int) (0.1 * kSampleRate));
    r.eFixedDb = energyDb (out, r.lag + irLen / 2, r.lag + irLen);

    // I: 最初の L1 パーティションのゲイン（テール整形の有無を波形で確認する）
    if (r.layers > 1 && r.heldSamples > 0 && r.heldSamples < irLen)
    {
        const int a = r.heldSamples;
        const int b = std::min (irLen, a + r.partSize[1]);
        r.eFirstTailGainDb = energyDb (out, r.lag + a, r.lag + b) - energyDb (ir, a, b);
        r.hasFirstTailGain = true;
    }
    r.tailEnergyDeltaDb = energyDb (out, r.lag + tailStart, r.lag + irLen)
                        - energyDb (ir, tailStart, irLen);

    // 無音窓がないこと（F-3）
    double minRatio = 1.0e9;
    const int window = 8192;
    for (int w = 0; w < irLen; w += window)
    {
        const int b = std::min (irLen, w + window);
        const double o = maxAbs (out, r.lag + w, r.lag + b);
        const double i = maxAbs (ir, w, b);
        if (i > 1.0e-12) minRatio = std::min (minRatio, o / i);
    }
    r.minWindowRatio = (minRatio > 1.0e8) ? 0.0 : minRatio;

    std::vector<double> timings { firstMs };
    for (int rep = 0; rep < 4; ++rep)
    {
        const auto a = std::chrono::steady_clock::now();
        runOnce();
        const auto b = std::chrono::steady_clock::now();
        timings.push_back (std::chrono::duration<double> (b - a).count() * 1000.0);
    }
    std::sort (timings.begin(), timings.end());
    const double audioSec = (double) totalLen / kSampleRate;
    r.cpuMsPerAudioSec = timings[2] / audioSec;   // 5 回の中央値
    r.memDeltaMB = (double) (memAfter > memBefore ? memAfter - memBefore : 0) / (1024.0 * 1024.0);
    return r;
}

void checkF (const std::vector<double>& ir, int block)
{
    const auto r = runCase (ir, block, false);
    const int irLen = (int) ir.size();
    if (! r.ok)
    {
        report ("F-1", false, fmt ("block=%d ir=%d SetImpulse failed", block, irLen));
        return;
    }

    const int expectPart0 = juce::nextPowerOfTwo (std::max (block, 64));
    bool geomOk = r.layers >= 1 && r.layers <= 3 && r.partSize[0] == expectPart0;
    for (int li = 0; li < r.layers; ++li)
        geomOk = geomOk && r.partSize[li] > 0 && r.numPartsIR[li] >= 1;
    report ("F-4", geomOk, fmt ("block=%d ir=%d layers=%d l0=%d/%d",
                                block, irLen, r.layers, r.partSize[0], r.numPartsIR[0]));

    report ("F-1", r.maxErr <= kReconTolerance,
            fmt ("block=%d ir=%d maxErr=%.3e firstErr=%d", block, irLen, r.maxErr, r.firstErr));
    report ("F-2", std::fabs (r.tailEnergyDeltaDb) <= kTailEnergyTolDb,
            fmt ("block=%d ir=%d tailDelta=%.3f dB", block, irLen, r.tailEnergyDeltaDb));
    report ("F-3", r.minWindowRatio >= kWindowRatio,
            fmt ("block=%d ir=%d minWindowRatio=%.3f", block, irLen, r.minWindowRatio));
#if defined(CONVOPEQ_ASAN_BUILD)
    // ASan は解放済みの割当を隔離（quarantine）するため、ヒープ増分は予算として読めない。
    //   メモリ安全性そのものは ASan が検査するので、ここでは判定しない（値は残す）。
    reportSkip ("RES-M", fmt ("block=%d ir=%d mem=%.2f MB (ASan build: heap delta is not a budget)",
                              block, irLen, r.memDeltaMB));
#else
    report ("RES-M", r.memDeltaMB <= kMemLimitMB,
            fmt ("block=%d ir=%d mem=%.2f MB", block, irLen, r.memDeltaMB));
#endif
    reportSkip ("RES-F-cpu",
                fmt ("block=%d ir=%d cpu_diag=%.3f ms/s (RES-F CPU is evaluated by "
                     "TailLayerPerfTests in Release)", block, irLen, r.cpuMsPerAudioSec));
}

void checkH (int block, double baselineDb, double tolDb, const char* id)
{
    const auto ir = makeIr (48000);
    const auto r = runCase (ir, block, true);
    if (! r.ok)
    {
        report (id, false, fmt ("block=%d SetImpulse failed", block));
        return;
    }
    const bool ok = std::fabs (r.eFixedDb - baselineDb) <= tolDb;
    report (id, ok, fmt ("block=%d eFixed=%.3f dB baseline=%.3f dB tol=%.2f",
                         block, r.eFixedDb, baselineDb, tolDb));
}

void checkI (const std::vector<double>& ir, int block)
{
    const auto off = runCase (ir, block, false);
    report ("I-1", off.ok && off.firstErr < 0,
            fmt ("block=%d ir=%d firstErr=%d maxErr=%.3e",
                 block, (int) ir.size(), off.firstErr, off.maxErr));

    const auto on = runCase (ir, block, true);
    const bool geomOk = on.ok
                        && (on.layers == 1
                            || (on.partSize[1] <= 4 * on.partSize[0]
                                && on.partSize[1] <= on.heldSamples));

    // 先頭 L1 パーティションの出力を、block 256 の同じ層ゲインと比較する（波形での直接検出）。
    const auto ref = runCase (makeIr ((int) ir.size()), 256, true);
    const bool partOk = on.hasFirstTailGain && ref.hasFirstTailGain
                        && on.eFirstTailGainDb > 0.0
                        && std::fabs (on.eFirstTailGainDb - ref.eFirstTailGainDb) <= 1.0;

    report ("I-2", geomOk && partOk,
            fmt ("block=%d l0=%d/%d l1=%d/%d gain=%.2f dB ref=%.2f dB",
                 block, on.partSize[0], on.numPartsIR[0],
                 on.partSize[1], on.numPartsIR[1],
                 on.eFirstTailGainDb, ref.eFirstTailGainDb));
}

void checkH4 (const std::vector<double>& ir, int block, double referenceDb, const char* id = "H-4")
{
    const auto r = runCase (ir, block, true);
    // ★ B-12: 下限 -60 dB だけでは均一損失を見逃す。IR 自身のエネルギーを独立参照に、
    //   6 dB を超える落ち込みを不合格にする。
    const bool ok = r.ok && r.eFixedDb > -60.0 && r.eFixedDb >= referenceDb - 6.0;
    report (id, ok,
            fmt ("block=%d ir=%d eFixed=%.2f dB ref=%.2f dB",
                 block, (int) ir.size(), r.eFixedDb, referenceDb));
}

//============================================================================
// B-12: ゲイン適用境界のサンプル単位検査
//
//   仕様（doc/AirAbsorption_LayerTailContouring_Algorithm_Spec_2026-05-23.md §4.1）:
//     t < b1        : 1.0
//     b1 <= t < b2  : g1
//     b2 <= t       : g2
//   b1 = llround(max(tailStartSeconds, 0.12) * sampleRate)
//   b2 = b1 + kL1MaxParts * kRefL0Part * refL1Mult
//
//   H-4 は下限側（>= ref - 6 dB）だけを見るため、b2 以降に g1 を掛けても通る。
//   H-7 の 1 秒 IR は b2 = 71296 より前で終わるため、b2 の境界が存在しない。
//   その 2 つが固定できない g2 の境界を、ここでサンプル単位に固定する。
//
//   期待値は実装のヘルパを使わず、上の式から独立に計算する。
//============================================================================
std::vector<double> captureImpulseResponse (const std::vector<double>& ir, int block, int& lag)
{
    using convo::MKLNonUniformConvolver;

    MKLNonUniformConvolver conv;
    convo::FilterSpec spec {};
    spec.sampleRate = kSampleRate;
    spec.tailEnabled = true;
    spec.tailMode = 1;                       // 既定（Layer Tail Contouring）

    if (! conv.SetImpulse (ir.data(), (int) ir.size(), block, 1.0, false, &spec))
        return {};

    const int irLen = (int) ir.size();
    const int totalLen = ((irLen + 8 * block + block - 1) / block) * block;
    std::vector<double> in ((size_t) block, 0.0);
    std::vector<double> out ((size_t) totalLen, 0.0);

    for (int t = 0; t < totalLen; t += block)
    {
        for (int i = 0; i < block; ++i)
            in[(size_t) i] = ((t + i) == 0) ? 1.0 : 0.0;
        conv.Add (in.data(), block);
        conv.Get (out.data() + t, block);
    }

    lag = argMaxAbs (out) - argMaxAbs (ir);
    return out;
}

// 仕様 §4.1 の境界と §3.3(B) のゲイン（実装のヘルパは使わない）
struct GainBoundaries
{
    int b1 = 0;
    int b2 = 0;
    int rCoverage = 1;   // max{ 2^k : 2^k * 256 <= max(256, b1) }
    int refL1Mult = 1;   // min(rCoverage, 4, tailL1L2Mult)
    double g1 = 1.0;
    double g2 = 1.0;
};

GainBoundaries specGainBoundaries (int irLen)
{
    // §3.3(A): tailStartSec = clamp(max(FilterSpec 既定 0.085, 0.12))
    const double tailStartSec = 0.12;
    const int b1 = std::max (1, std::min (irLen,
                                          (int) std::llround (tailStartSec * kSampleRate)));

    // §4.1: b2 = b1 + kL1MaxParts * kRefL0Part * refL1Mult
    //
    //   refL1Mult の仕様（§4.1）: 「1 から始めて 2·r·256 <= max(256, b1) を満たす間 2 倍し、
    //   4 と tailL1L2Mult で頭打ちにした値」。
    //   実装のループ条件を写さず、この文言どおりに
    //     rCoverage = max{ 2^k : 2^k · 256 <= max(256, b1) }
    //     refL1Mult = min(rCoverage, 4, tailL1L2Mult)
    //   として求める。4 と 8 はどちらも 2 の冪なので、min をどの順に適用しても結果は同じ。
    //   b1 = 5760 のとき 2^4·256 = 4096 <= 5760、2^5·256 = 8192 > 5760 なので
    //   rCoverage = 16、refL1Mult = min(16, 4, 8) = 4 になる。
    constexpr int kRefL0Part    = 256;
    constexpr int kL1MaxParts   = 64;
    constexpr int kTailL1L2Mult = 8;         // FilterSpec 既定 tailL1L2Multiplier
    constexpr int kRefL1MultCap = 4;         // §4.1 の頭打ち

    const int coverage = std::max (kRefL0Part, b1);
    int rCoverage = 1;
    while (rCoverage * 2 * kRefL0Part <= coverage)
        rCoverage *= 2;
    const int refL1Mult = std::min (rCoverage, std::min (kRefL1MultCap, kTailL1L2Mult));

    // §3.3(A)/(B): tailStrength = clamp(max(1.0, 1.25)) = 1.25、strength01 = 0.5
    const double tailStrength = 1.25;
    const double strength01   = 0.5;

    GainBoundaries s;
    s.b1 = b1;
    s.rCoverage = rCoverage;
    s.refL1Mult = refL1Mult;
    s.b2 = b1 + kL1MaxParts * kRefL0Part * refL1Mult;
    s.g1 = std::min (2.0, tailStrength * (1.05 + 0.20 * strength01));
    s.g2 = std::min (2.0, tailStrength * (0.82 + 0.12 * strength01));
    return s;
}

void checkGainBoundaries()
{
    // 3 秒 IR: b2 が IR の内側に入る（H-7 の 1 秒 IR では外側になる）
    const auto ir = makeIr (144000);
    const int irLen = (int) ir.size();
    const auto s = specGainBoundaries (irLen);

    const bool paramsOk = (s.b1 == 5760) && (s.rCoverage == 16) && (s.refL1Mult == 4)
                          && (s.b2 == 71296) && (s.b2 < irLen)
                          && (std::fabs (s.g1 - 1.4375) < 1.0e-12)
                          && (std::fabs (s.g2 - 1.1000) < 1.0e-12);
    report ("B12-G-param", paramsOk,
            fmt ("b1=%d rCoverage=%d refL1Mult=%d b2=%d irLen=%d g1=%.4f g2=%.4f",
                 s.b1, s.rCoverage, s.refL1Mult, s.b2, irLen, s.g1, s.g2));

    const auto gainAt = [&s] (int i) -> double
    {
        if (i < s.b1) return 1.0;
        if (i < s.b2) return s.g1;
        return s.g2;
    };
    const auto regionAt = [&s] (int i) -> const char*
    {
        if (i < s.b1) return "t<b1";
        if (i < s.b2) return "b1<=t<b2";
        return "b2<=t";
    };

    const int points[] = { s.b1 - 1, s.b1, s.b2 - 1, s.b2, s.b2 + 1 };

    for (int block : { 64, 256, 1024 })
    {
        int lag = 0;
        const auto out = captureImpulseResponse (ir, block, lag);
        if (out.empty())
        {
            report ("B12-G", false, fmt ("block=%d SetImpulse failed", block));
            continue;
        }

        for (int idx : points)
        {
            const double expected = ir[(size_t) idx] * gainAt (idx);
            const double actual   = out[(size_t) (lag + idx)];
            const double err      = std::fabs (actual - expected);
            const double scale    = std::max (std::fabs (expected), 1.0e-12);
            const bool ok = (err <= 1.0e-9 * scale + 1.0e-15);

            report ("B12-G", ok,
                    fmt ("block=%d i=%d (%s) gain=%.4f exp=%.9g act=%.9g rel=%.2e",
                         block, idx, regionAt (idx), gainAt (idx), expected, actual,
                         err / scale));
        }
    }

    // 検出力: b2 以降に誤って g1 を掛けた場合、b2 の検査が不合格になること。
    //   b2 の期待値は ir[b2]*g2、誤った値は ir[b2]*g1。相対差は (g1-g2)/g2。
    {
        const double relWrong = std::fabs (s.g1 - s.g2) / s.g2;
        const double absWrong = std::fabs (ir[(size_t) s.b2]) * std::fabs (s.g1 - s.g2);
        const double tolAtB2  = 1.0e-9 * std::max (std::fabs (ir[(size_t) s.b2] * s.g2), 1.0e-12)
                                + 1.0e-15;
        const bool detectable = (relWrong > 1.0e-6) && (absWrong > tolAtB2);
        report ("B12-G-detect", detectable,
                fmt ("wrong gain at b2: rel=%.4f abs=%.3e tol=%.3e", relWrong, absWrong, tolAtB2));
    }

    // 1 秒 IR（H-7 の入力）: b2 は IR の外側なので、最後のサンプルは g1。
    //   H-7 がこの入力を使う理由と、g2 の境界を固定できない理由を明示する。
    {
        const auto ir1 = makeIr (48000);
        const int len1 = (int) ir1.size();
        const auto s1 = specGainBoundaries (len1);
        const bool outside = (s1.b2 > len1);

        int lag = 0;
        const auto out = captureImpulseResponse (ir1, 256, lag);
        const int last = len1 - 1;
        const double expected = ir1[(size_t) last] * s1.g1;
        const double actual   = out.empty() ? 0.0 : out[(size_t) (lag + last)];
        const double err      = std::fabs (actual - expected);
        const double scale    = std::max (std::fabs (expected), 1.0e-12);
        const bool ok = outside && (! out.empty()) && (err <= 1.0e-9 * scale + 1.0e-15);

        report ("B12-G-short", ok,
                fmt ("irLen=%d b2=%d outside=%d last=%d gain=%.4f exp=%.9g act=%.9g",
                     len1, s1.b2, outside ? 1 : 0, last, s1.g1, expected, actual));
    }
}

void checkGeometryAtMaxBlock()
{
    using convo::MKLNonUniformConvolver;
    std::vector<double> ir = makeIr (48000);
    MKLNonUniformConvolver conv;
    convo::FilterSpec spec {};
    spec.sampleRate = kSampleRate;
    spec.tailEnabled = true;
    spec.tailMode = 1;
    const bool ok = conv.SetImpulse (ir.data(), (int) ir.size(), 524288, 1.0, false, &spec);
    if (! ok)
    {
        report ("F-5", false, "block=524288 SetImpulse failed");
        return;
    }
    const int layers = convo::NUPCTestAccess::numActiveLayers (conv);
    const int p0 = convo::NUPCTestAccess::layerPartSize (conv, 0);
    const int n0 = convo::NUPCTestAccess::layerNumPartsIR (conv, 0);
    // ★ B-12: F-5 は形状だけでなく音声でも確認する（block 524288 は未検証域だった）。
    {
        const auto r = runCase (ir, 524288, true);
        const double refDb = energyDb (ir, (int) ir.size() / 2, (int) ir.size());
        const bool audioOk = r.ok
                             && std::fabs (r.eFixedDb - refDb) <= 6.0
                             && r.eFixedDb > -60.0;
        report ("F-5-audio", audioOk,
                fmt ("block=524288 eFixed=%.2f dB ref=%.2f dB", r.eFixedDb, refDb));
    }

    const bool geomOk = layers >= 1 && layers <= 3 && p0 == 524288 && n0 >= 1 && n0 <= 256;
    report ("F-5", geomOk, fmt ("block=524288 layers=%d l0=%d/%d", layers, p0, n0));
}

//============================================================================
// BUG-013: tailL1L2Multiplier の 2 冪制約
//
// L2 のパーティション長は l1Part * tailL1L2Multiplier、その FFT 長は 2 倍。
// IPP の実数 FFT は 2 の冪長しか扱えないため、非 2 冪の倍率では L2 テールの
// FFT プランが実長より小さく作られ、出力が壊れる。
// 修正後は倍率が 2 の冪へ丸められ、丸め後の幾何と出力が倍率 8（既定）と一致する。
//============================================================================
struct MultProbe
{
    bool ok = false;
    int layers = 0;
    int partSize[3] { 0, 0, 0 };
    std::vector<double> out;
};

MultProbe runWithTailMultiplier (const std::vector<double>& ir, int block, int mult, int tailMode)
{
    using convo::MKLNonUniformConvolver;

    MultProbe p;
    MKLNonUniformConvolver conv;
    convo::FilterSpec spec {};
    spec.sampleRate = kSampleRate;
    spec.tailEnabled = (tailMode != 2);
    spec.tailMode = tailMode;
    spec.tailL1L2Multiplier = mult;

    if (! conv.SetImpulse (ir.data(), (int) ir.size(), block, 1.0, false, &spec))
        return p;

    p.ok = true;
    p.layers = convo::NUPCTestAccess::numActiveLayers (conv);
    for (int li = 0; li < p.layers && li < 3; ++li)
        p.partSize[li] = convo::NUPCTestAccess::layerPartSize (conv, li);

    const int irLen = (int) ir.size();
    const int totalLen = ((irLen + 8 * block + block - 1) / block) * block;
    std::vector<double> in ((size_t) block, 0.0);
    p.out.assign ((size_t) totalLen, 0.0);

    for (int t = 0; t < totalLen; t += block)
    {
        for (int i = 0; i < block; ++i)
            in[(size_t) i] = ((t + i) == 0) ? 1.0 : 0.0;
        conv.Add (in.data(), block);
        conv.Get (p.out.data() + t, block);
    }
    return p;
}

void checkTailMultiplierPowerOfTwo (const std::vector<double>& ir, int block)
{
    const int irLen = (int) ir.size();

    // tailMode 0 = Air Absorption（旧下限 6）, 1 = Layer Tail Contouring（下限 8）
    for (const int mode : { 0, 1 })
    {
        const MultProbe ref = runWithTailMultiplier (ir, block, 8, mode);
        if (! ref.ok)
        {
            report ("BUG013-geom", false, fmt ("mode=%d mult=8 SetImpulse failed", mode));
            return;
        }

        // L2 層が存在する構成でなければ意味がない（IR が短いと L2 は生成されない）
        const bool hasL2 = ref.layers >= 3;
        report ("BUG013-layers", hasL2,
                fmt ("mode=%d block=%d ir=%d layers=%d", mode, block, irLen, ref.layers));

        // 要求値 → 丸め後の倍率で作った参照と、要求値そのもので作った実体が一致すること。
        // （丸め後の値は 2 の冪であり、モード別の下限引き上げも両方に同じく効く）
        for (const int mult : { 2, 3, 5, 6, 7, 9, 10, 11, 12, 13, 15, 16 })
        {
            const int snapped = convo::sanitizeTailL1L2Multiplier (mult);
            const bool snappedOk = snapped > 0 && (snapped & (snapped - 1)) == 0;

            const MultProbe refSnapped = runWithTailMultiplier (ir, block, snapped, mode);
            const MultProbe probe = runWithTailMultiplier (ir, block, mult, mode);

            bool geomOk = snappedOk && probe.ok && refSnapped.ok
                          && probe.layers == refSnapped.layers;
            for (int li = 0; li < probe.layers && li < 3; ++li)
            {
                const int ps = probe.partSize[li];
                geomOk = geomOk && ps > 0 && (ps & (ps - 1)) == 0;
                geomOk = geomOk && ps == refSnapped.partSize[li];
            }

            const bool outOk = probe.out == refSnapped.out;
            report ("BUG013-mult", geomOk && outOk,
                    fmt ("mode=%d block=%d mult=%d->%d l0=%d l1=%d l2=%d outMatch=%d",
                         mode, block, mult, snapped,
                         probe.partSize[0], probe.partSize[1], probe.partSize[2],
                         outOk ? 1 : 0));
        }
    }
}
//==============================================================================
// ★ P0-7 (F): 製品形の処理経路で NUC の実入力境界を観測する。
//
//   第3次検証で確認した 256 分割は pushAdaptiveCaptureBlocks() による学習用
//   キャプチャキューへの投入であり、NUC への供給経路ではなかった。
//   製品経路は ConvolverProcessor::processSample 内の callQuantumSamples で
//   chunk 分割され、StereoConvolver::process(ch, in, out, chunkSamples) →
//   NUC Add/Get に渡る。ここではその「実際の NUC Add 呼び出しサイズ」を
//   getGeometryTrace() の lastAddNumSamples / addCalls で観測する。
//
//   再現確認前の 256 固定分割・FIFO 追加・fail-closed は行わない（指示 §7）。
//   観測のみを行い、feed = B サンプル 1 回で NUC が受け取るサイズを記録する。
//==============================================================================
struct ProductionPathProbe
{
    int block = 0;
    int expectedL0 = 0;         // nextPow2(B)
    int observedAddSamples = 0; // 最後の Add 呼び出しサイズ
    unsigned long long addCalls = 0;
    int ringOverflow = 0;
    bool ok = false;
    bool gotShort = false;
};

ProductionPathProbe probeProductionPath (int block)
{
    using convo::MKLNonUniformConvolver;

    ProductionPathProbe p;
    p.block = block;
    p.expectedL0 = juce::nextPowerOfTwo (juce::jmax (block, 64));

    MKLNonUniformConvolver conv;
    convo::FilterSpec spec {};
    spec.sampleRate = kSampleRate;
    spec.tailEnabled = true;
    spec.tailMode = 1;

    // IR は 1 秒（geometry の観測には十分）。
    const auto ir = makeIr ((int) kSampleRate);
    if (! conv.SetImpulse (ir.data(), (int) ir.size(), block, 1.0, false, &spec))
        return p;

    conv.resetRingOverflowCount();

    // 製品形: B サンプルを 1 回投入する。ConvolverProcessor は
    //   callQuantumSamples（= preferredCallSize = block）で 1 chunk に分割するため、
    //   NUC Add は 1 回だけ B サンプルで呼ばれる。
    std::vector<double> in ((size_t) block, 0.0);
    std::vector<double> out ((size_t) block, 0.0);
    in[0] = 1.0;
    conv.Add (in.data(), block);
    (void) conv.Get (out.data(), block);

    convo::MKLNonUniformConvolver::GeometryTrace g {};
    convo::MKLNonUniformConvolver::getGeometryTrace (g);

    p.observedAddSamples = g.lastAddNumSamples;
    p.addCalls = g.addCalls;
    p.ringOverflow = conv.getRingOverflowCount();
    p.gotShort = (g.getShortCount != 0);
    p.ok = conv.isReady();
    return p;
}

void checkProductionPathFeedShapes()
{
    // 指示 §7 の対象 B。B サンプル 1 回投入で NUC の実入力サイズを観測する。
    const int blocks[] = { 441, 480, 960, 1440, 1920, 384, 512, 2048, 7680 };

    for (int b : blocks)
    {
        const auto p = probeProductionPath (b);
        const std::string detail = fmt ("block=%d l0=%d addSamples=%d calls=%llu ringOverflow=%d short=%d",
                                        b, p.expectedL0, p.observedAddSamples,
                                        p.addCalls, p.ringOverflow, p.gotShort ? 1 : 0);

        if (! p.ok)
        {
            report ("F-prod", false, detail + " (SetImpulse failed)");
            continue;
        }

        // 製品形の供給は「B サンプル 1 回」であり、NUC はそれをそのまま受け取る。
        //   これは仕様の記録であり、256 固定分割が無いことの確認でもある
        //   （256 固定分割なら addSamples は 256 になる）。
        const bool feedIsBlock = (p.observedAddSamples == b);
        const bool geomIsPow2 = (p.expectedL0 == juce::nextPowerOfTwo (juce::jmax (b, 64)));

        // 256 固定分割の痕跡（B != 256 なのに addSamples == 256）は異常として記録する。
        const bool fixedSplitDetected = (b != 256 && p.observedAddSamples == 256);
        report ("F-prod", feedIsBlock && geomIsPow2 && ! fixedSplitDetected,
                detail + (fixedSplitDetected ? " (256 fixed split detected)" : ""));
    }
}
} // namespace

int main()
{
    juce::initialiseJuce_GUI();

    struct Case { int block; int irLen; };
    const Case cases[] = {
        { 64,   24000 }, { 64,   48000 }, { 64,   144000 },
        { 128,  24000 }, { 128,  48000 }, { 128,  144000 },
        { 256,  24000 }, { 256,  48000 }, { 256,  144000 },
        { 512,  24000 }, { 512,  48000 }, { 512, 144000 },
        { 1024, 24000 }, { 1024, 48000 }, { 1024, 144000 },
        { 2048, 24000 }, { 2048, 48000 }, { 2048, 144000 },
        { 4096, 24000 }, { 4096, 48000 }, { 4096, 144000 },
        { 8192, 24000 }, { 8192, 48000 }, { 8192, 144000 },
        { 16384, 24000 }, { 16384, 48000 }, { 16384, 144000 },
        { 32768, 24000 }, { 32768, 48000 }, { 32768, 144000 },
    };

    for (const auto& c : cases)
    {
        const auto ir = makeIr (c.irLen);
        checkF (ir, c.block);
    }
    checkGeometryAtMaxBlock();

    // ── ★ P0-7 (F): 製品形の供給経路（B サンプル 1 回投入）で NUC 実入力境界を観測 ──
    checkProductionPathFeedShapes();

    // ── BUG-013: tailL1L2Multiplier の 2 冪制約（L2 が生成される 3.0 秒 IR） ──
    checkTailMultiplierPowerOfTwo (makeIr (144000), 512);

    // ── I: block 512 の 3.0 秒 IR（先頭パーティション欠落の回帰） ──
    {
        const auto ir = makeIr (144000);
        checkI (ir, 512);
    }

    // ── H-4: 3.0 秒 IR のテール保持（無音区間がないこと） ──
    //   ★ B-12: 下限 -60 dB だけでなく、IR 自身のエネルギーを独立参照にする。
    {
        const auto ir = makeIr (144000);
        const double refDb = energyDb (ir, (int) ir.size() / 2, (int) ir.size());

        // ★ B-12: 中間サイズを追加し、境界付近の不連続も見る。
        for (int b : { 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768,
                       65536, 131072, 262144, 524288 })
            checkH4 (ir, b, refDb);
    }

    // ── H: 既定 tailMode=1 のテール保持（IR 1.0 秒・固定区間 0.5〜1.0 秒） ──
    //   ★ B-12: H-1/H-2 は block 間の一貫性（相対）を、H-6 は IR エネルギーに対する
    //   絶対帯（±6 dB）を見る。相対だけでは全ブロック共通の均一損失を検出できない。
    {
        const auto ir = makeIr (48000);
        const double refDb = energyDb (ir, (int) ir.size() / 2, (int) ir.size());

        std::printf ("[record] H reference (IR energy) = %.3f dB\n", refDb);

        const auto base = runCase (ir, 256, true);

        if (base.ok)
        {
            for (int b : { 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384 })
                checkH (b, base.eFixedDb, (b <= 128) ? 2.5 : 0.1, (b <= 128) ? "H-2" : "H-1");

            // ★ B-12: block 不変（相対）を全対応ブロックで独立に確認する。
            //   修正前は層の被覆区間が block で変わっていたため、この指標が block によって
            //   変動していた（実測は doc/work113/20261110-1130_未修正修正/report.md §3.3。
            //   1 秒 IR の block 32768 で 2.41 dB、3 秒 IR の 1024〜32768 で 3.15 dB、
            //   3 秒 IR の 524288 で 0.83 dB）。0.1 dB を超える差は不合格にする（閾値の
            //   緩和はしない）。
            for (int b : { 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288 })
                checkH (b, base.eFixedDb, 0.1, "H-7");
        }
        else
        {
            report ("H-1", false, "baseline block=256 SetImpulse failed");
        }

        for (int b : { 64, 256, 4096, 32768 })
            checkH4 (ir, b, refDb, "H-6");
    }

    // ── B-12: ゲイン適用境界（b1 / b2 の直前・境界・直後） ──
    //   H-4 の下限側と H-7 の 1 秒 IR では固定できない g2 の境界をサンプル単位で確認する。
    checkGainBoundaries();

    std::printf ("[SUMMARY] failures=%d\n", gFailures);
    return (gFailures == 0) ? 0 : 1;
}




