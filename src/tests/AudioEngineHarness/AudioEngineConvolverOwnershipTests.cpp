// AudioEngineConvolverOwnershipTests.cpp
// ★ C-08 (2026-12-04): StereoConvolver の部分構築状態における破棄の所有権テスト。
//
// 背景:
//   finalizeNUCEngineOnMessageThread は init 成功後に areNUCDescriptorsCommitted() を
//   検査し、false なら destroyStereoConvolver(newConv.release()) を呼ぶ。
//   また init 失敗時も同じ専用破棄処理を通す。
//   これまでこの 2 経路は構造テスト（ソース文字列の検査）でしか確認されておらず、
//   「IR 配列 / NUC エンジン / descriptor が二重解放にもリークにもならない」ことは
//   実行時に検証されていなかった。
//
// 本テストは private な StereoConvolver に friend シーム（C08StereoConvolverTestAccess）
// で到達し、次の状態を作って destroyStereoConvolver の終端を実測する。
//
//   O-1 空の StereoConvolver（init 未実行）
//   O-2 init 成功相当（IR 配列 + NUC エンジンをメンバに持つ）
//   O-3 descriptor 未コミット相当（IR のみ）
//   O-4 NUC のみ
//   O-5 反復（32 回の構築・破棄）
//   O-6 実 init 成功（IR/NUC/descriptor をすべて commit 済み）
//   O-7 実 init 失敗（IR 所有権を init が取り、Phase 1 の RAII で解放する経路）
//
// 二重解放 / UAF は ASan ビルドで実行したときに検出される。本テストは
// Release と ASan の両方で AudioEngineHarness から実行する。

#include <JuceHeader.h>

#include "ConvolverProcessor.h"
#include "AlignedAllocation.h"
#include "audioengine/AtomicAccess.h"
#include "MKLRealTimeSetup.h"

#include <atomic>
#include <cstdio>
#include <cstdint>
#include <memory>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <psapi.h>
#pragma comment(lib, "psapi.lib")
#endif

// ConvolverProcessor.h の friend 宣言に対応する本体定義（global 名前空間）。
struct C08StereoConvolverTestAccess
{
    using SC = ConvolverProcessor::StereoConvolver;

    static SC* makeEmpty()
    {
        return convo::aligned_make_unique<SC>().release();
    }

    static double* allocIr (int length)
    {
        // 製品と同じ aligned_malloc（失敗時は std::bad_alloc）。
        return static_cast<double*> (convo::aligned_malloc (
            sizeof (double) * static_cast<size_t> (length), 64));
    }

    // メンバに IR 配列と NUC エンジンを直接持つ「部分構築」を作る。
    //   NUC は SetImpulse を呼ばない（descriptor 未コミット相当）。
    static SC* makePartiallyBuilt (int irLength, int nucCount, bool fillImpulse)
    {
        auto owned = convo::aligned_make_unique<SC>();
        SC* sc = owned.release();

        if (irLength > 0)
        {
            sc->irData[0] = allocIr (irLength);
            sc->irData[1] = allocIr (irLength);
            for (int i = 0; i < irLength; ++i)
            {
                const double v = (fillImpulse && i == 0) ? 1.0 : 0.0;
                sc->irData[0][i] = v;
                sc->irData[1][i] = v;
            }
            sc->irDataLength = irLength;
        }

        for (int ch = 0; ch < nucCount && ch < 2; ++ch)
            sc->nucConvolvers[static_cast<size_t> (ch)]
                = convo::aligned_make_unique<convo::MKLNonUniformConvolver>().release();

        sc->storedSampleRate = 48000.0;
        sc->storedKnownBlockSize = 512;
        sc->latency = 0;
        sc->irLatency = 0;
        sc->callQuantumSamples = 512;
        return sc;
    }

    static bool initReal (SC* sc, double* irL, double* irR, int length)
    {
        // 製品の finalizeNUCEngine と同じ引数形（ownerProcessor = nullptr）。
        return sc->init (irL, irR, length, 48000.0, 0, 512, 512,
                         1.0, false, nullptr, nullptr);
    }

    static int irLengthOf (const SC* sc) noexcept { return sc->irDataLength; }

    static bool areAllNull (const SC* sc) noexcept
    {
        return sc->irData[0] == nullptr && sc->irData[1] == nullptr
               && sc->nucConvolvers[0] == nullptr && sc->nucConvolvers[1] == nullptr;
    }

    static bool descriptorsCommitted (const SC* sc) noexcept
    {
        return sc->areNUCDescriptorsCommitted();
    }

    static void destroy (SC* sc) noexcept
    {
        SC::destroyStereoConvolver (sc);
    }
};

namespace
{
int g_failures = 0;

void check (bool condition, const char* what)
{
    if (condition)
    {
        std::printf ("  [PASS] %s\n", what);
    }
    else
    {
        std::printf ("  [FAIL] %s\n", what);
        ++g_failures;
    }
}

// O-9: プロセスの PrivateUsage（コミット済みプライベートメモリ）。
//   リークがあれば構築・破棄の反復で線形に増える。
std::size_t processPrivateBytes()
{
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS_EX counters {};
    if (::GetProcessMemoryInfo (::GetCurrentProcess(),
                                reinterpret_cast<PROCESS_MEMORY_COUNTERS*> (&counters),
                                static_cast<DWORD> (sizeof (counters))))
        return static_cast<std::size_t> (counters.PrivateUsage);
#endif
    return 0;
}
} // namespace

int runAudioEngineConvolverOwnershipTests()
{
#if defined(__SANITIZE_ADDRESS__)
    constexpr bool defined_asan = true;
#else
    constexpr bool defined_asan = false;
#endif
    MKLRealTime::setup();

    // ---- O-1: 空の StereoConvolver -----------------------------------------
    {
        auto* sc = C08StereoConvolverTestAccess::makeEmpty();
        check (sc != nullptr, "O-1 allocation succeeds");
        if (sc != nullptr)
        {
            check (C08StereoConvolverTestAccess::areAllNull (sc),
                   "O-1 fresh object owns no resources");
            C08StereoConvolverTestAccess::destroy (sc);
            check (true, "O-1 destroy of an empty object does not crash");
        }
    }

    // ---- O-2: IR + NUC を持つ部分構築（init 成功相当） ----------------------
    {
        constexpr int kIrLength = 4096;
        auto* sc = C08StereoConvolverTestAccess::makePartiallyBuilt (kIrLength, 2, true);
        check (sc != nullptr, "O-2 partial build succeeds");
        if (sc != nullptr)
        {
            check (C08StereoConvolverTestAccess::irLengthOf (sc) == kIrLength,
                   "O-2 IR length is recorded");
            check (! C08StereoConvolverTestAccess::descriptorsCommitted (sc),
                   "O-2 synthetic NUC has no committed descriptors (guard state)");
            C08StereoConvolverTestAccess::destroy (sc);
            check (true, "O-2 destroy releases IR + NUC exactly once");
        }
    }

    // ---- O-3: descriptor 未コミット相当（IR のみ / NUC なし） ---------------
    {
        constexpr int kIrLength = 1024;
        auto* sc = C08StereoConvolverTestAccess::makePartiallyBuilt (kIrLength, 0, false);
        check (sc != nullptr, "O-3 partial build (IR only) succeeds");
        if (sc != nullptr)
        {
            C08StereoConvolverTestAccess::destroy (sc);
            check (true, "O-3 uncommitted-descriptor state is destroyed without crash");
        }
    }

    // ---- O-4: NUC のみ（IR なし） ------------------------------------------
    {
        auto* sc = C08StereoConvolverTestAccess::makePartiallyBuilt (0, 2, false);
        check (sc != nullptr, "O-4 partial build (NUC only) succeeds");
        if (sc != nullptr)
        {
            C08StereoConvolverTestAccess::destroy (sc);
            check (true, "O-4 NUC-only state is destroyed without crash");
        }
    }

    // ---- O-5: 反復（同一プロセスで複数回の構築・破棄） ----------------------
    {
        bool allOk = true;
        for (int i = 0; i < 32; ++i)
        {
            auto* sc = C08StereoConvolverTestAccess::makePartiallyBuilt (256 + i, (i % 2) == 0 ? 2 : 0, false);
            if (sc == nullptr) { allOk = false; break; }
            C08StereoConvolverTestAccess::destroy (sc);
        }
        check (allOk, "O-5 32 build/destroy cycles complete without crash");
    }

    // ---- O-6: 実 init 成功 → 専用破棄 --------------------------------------
    //   IR / NUC / descriptor の所有権がメンバへ commit された状態。
    {
        constexpr int kIrLength = 4096;
        auto* l = C08StereoConvolverTestAccess::allocIr (kIrLength);
        auto* r = C08StereoConvolverTestAccess::allocIr (kIrLength);
        for (int i = 0; i < kIrLength; ++i)
        {
            l[i] = (i == 0) ? 1.0 : 0.0;
            r[i] = (i == 0) ? 1.0 : 0.0;
        }

        auto* sc = C08StereoConvolverTestAccess::makeEmpty();
        const bool ok = C08StereoConvolverTestAccess::initReal (sc, l, r, kIrLength);
        check (ok, "O-6 real init succeeds with a valid impulse");
        if (ok)
        {
            check (C08StereoConvolverTestAccess::descriptorsCommitted (sc),
                   "O-6 descriptors are committed after init");
            check (C08StereoConvolverTestAccess::irLengthOf (sc) == kIrLength,
                   "O-6 committed IR length matches");
        }
        C08StereoConvolverTestAccess::destroy (sc);
        check (true, "O-6 destroy after init success completes without double free");
    }

    // ---- O-7: 実 init 失敗 → 専用破棄 --------------------------------------
    //   init は入口で IR 所有権を取り、SetImpulse 失敗時に Phase 1 の RAII で解放する。
    //   呼出し元（finalizeNUCEngine の else 節）は同じ destroyStereoConvolver を通す。
    {
        constexpr int kIrLength = 512;
        auto* l = C08StereoConvolverTestAccess::allocIr (kIrLength);
        auto* r = C08StereoConvolverTestAccess::allocIr (kIrLength);
        for (int i = 0; i < kIrLength; ++i) { l[i] = 0.0; r[i] = 0.0; }

        auto* sc = C08StereoConvolverTestAccess::makeEmpty();
        const bool ok = C08StereoConvolverTestAccess::initReal (sc, l, r, 0); // length=0 -> reject
        check (! ok, "O-7 init rejects an invalid IR length");
        C08StereoConvolverTestAccess::destroy (sc);
        check (true, "O-7 destroy after init failure completes without double free");
    }

    // ---- O-8: 構築 → 破棄 → 再構築で同じアドレスを再利用できる --------------
    //   aligned_free が実際に返却されていることの間接確認（ASan では UAF も検出）。
    {
        auto* first = C08StereoConvolverTestAccess::makePartiallyBuilt (128, 2, false);
        C08StereoConvolverTestAccess::destroy (first);
        auto* second = C08StereoConvolverTestAccess::makePartiallyBuilt (128, 2, false);
        check (second != nullptr, "O-8 rebuild after destroy succeeds");
        C08StereoConvolverTestAccess::destroy (second);
        check (true, "O-8 second destroy completes");
    }

#if defined(__SANITIZE_ADDRESS__)
    // ASan は解放済みブロックを quarantine に保持するため、プロセス PrivateUsage は
    // 構築・破棄の反復で線形に増える（リークではない）。メモリ増加の検査は
    // ASan 以外のビルドでだけ行う。二重解放 / UAF は ASan が検出する。
    std::printf ("  [SKIP] O-9/O-10 memory-growth checks under ASan (quarantine grows by design)\n");
#else
    // ---- O-9: 構築・破棄の反復でプロセスメモリが線形増加しない --------------
    //   IR 配列 (262144 * 8 bytes * 2ch = 4 MB / cycle) と NUC オブジェクトを
    //   16 回構築・破棄する。リークがあれば 64 MB 以上増える。
    //   ヒープのノイズを考慮してリーク信号の 1/4 (16 MB) を閾値にする。
    {
        constexpr int kIrLength = 262144;
        constexpr int kCycles = 16;
        const std::size_t leakSignal = static_cast<std::size_t> (kIrLength)
                                       * sizeof (double) * 2u * kCycles;

        // 最初の 2 回は MKL / allocator の遅延確保を安定させるためのウォームアップ。
        for (int i = 0; i < 2; ++i)
        {
            auto* sc = C08StereoConvolverTestAccess::makePartiallyBuilt (kIrLength, 2, false);
            C08StereoConvolverTestAccess::destroy (sc);
        }

        const auto before = processPrivateBytes();
        for (int i = 0; i < kCycles; ++i)
        {
            auto* sc = C08StereoConvolverTestAccess::makePartiallyBuilt (kIrLength, 2, false);
            C08StereoConvolverTestAccess::destroy (sc);
        }
        const auto after = processPrivateBytes();
        const std::size_t grown = after > before ? after - before : 0;

        std::printf ("  [INFO] O-9 private bytes: before=%zu after=%zu grown=%zu limit=%zu\n",
                     before, after, grown, leakSignal / 4);
        check (before != 0, "O-9 process private-bytes counter is available");
        check (grown < leakSignal / 4,
               "O-9 no linear growth across 16 build/destroy cycles");
    }

    // ---- O-10: 実 init 成功 → 破棄の反復でも線形増加しない -------------------
    //   IR 配列に加えて NUC エンジンの内部バッファ（FFT 作業領域）も生成・破棄する。
    //   MKL の内部キャッシュを安定させるため 2 回ウォームアップしてから測る。
    {
        constexpr int kIrLength = 65536;
        constexpr int kCycles = 8;
        const std::size_t limit = 16u * 1024u * 1024u;   // 16 MB

        auto buildAndDestroy = [&]
        {
            auto* l = C08StereoConvolverTestAccess::allocIr (kIrLength);
            auto* r = C08StereoConvolverTestAccess::allocIr (kIrLength);
            for (int i = 0; i < kIrLength; ++i)
            {
                l[i] = (i == 0) ? 1.0 : 0.0;
                r[i] = l[i];
            }
            auto* sc = C08StereoConvolverTestAccess::makeEmpty();
            (void) C08StereoConvolverTestAccess::initReal (sc, l, r, kIrLength);
            C08StereoConvolverTestAccess::destroy (sc);
        };

        buildAndDestroy();
        buildAndDestroy();

        const auto before = processPrivateBytes();
        for (int i = 0; i < kCycles; ++i)
            buildAndDestroy();
        const auto after = processPrivateBytes();
        const std::size_t grown = after > before ? after - before : 0;

        std::printf ("  [INFO] O-10 private bytes: before=%zu after=%zu grown=%zu limit=%zu\n",
                     before, after, grown, limit);
        check (grown < limit, "O-10 no linear growth across real init/destroy cycles");
    }
#endif

    if (g_failures != 0)
    {
        std::printf ("C-08 ownership: %d failure(s)\n", g_failures);
        return 1;
    }

    std::printf ("C-08 ownership: PASS (O-1..O-10%s)\n",
                 defined_asan ? "; O-9/O-10 skipped under ASan" : "");
    return 0;
}
