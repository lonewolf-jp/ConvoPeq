// Phase 3A (P0-A): CoordinatorRetireAdvanceGate の契約テスト（JUCE 非依存）。
//
// 目的:
//   CoordinatorLoop が 1 ms 周期で publishEpoch() を呼び続けないためのゲートが、
//   同一 head には 1 回だけ前進を許し、head が変われば再び許し、前進失敗時には
//   記録しない（＝次 tick で再試行できる）ことを固定する。
#include "audioengine/CoordinatorRetireAdvanceGate.h"

#include <cstdio>
#include <cstdint>

namespace {

using convo::isr::CoordinatorRetireAdvanceGate;
using convo::isr::RetireHeadIdentity;

int g_failures = 0;

void check (bool condition, const char* what)
{
    if (! condition)
    {
        std::fprintf (stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

RetireHeadIdentity head (std::uint32_t slot, std::uint32_t sequence, std::uint64_t epoch,
                         bool valid = true)
{
    return RetireHeadIdentity{ valid, slot, sequence, epoch };
}

// 1) キュー空（invalid）では前進しない。
void testInvalidHead()
{
    CoordinatorRetireAdvanceGate gate;
    check (! gate.shouldAdvance (head (0, 0, 0, false)), "1: invalid head must not advance");
    check (! gate.hasRecord(), "1: invalid head must not be recorded");
}

// 2) 最初の head は前進でき、記録後は同一 tuple で前進しない。
void testSameHeadOnlyOnce()
{
    CoordinatorRetireAdvanceGate gate;
    const auto h = head (3, 11, 42);
    check (gate.shouldAdvance (h), "2: first head must advance");
    gate.record (h);
    check (! gate.shouldAdvance (h), "2: same head must not advance again");
    check (! gate.shouldAdvance (head (3, 11, 42)), "2: same tuple value must not advance again");
}

// 3) slot / sequence / epoch のいずれかが変われば前進できる。
void testTupleChangeAllowsAdvance()
{
    CoordinatorRetireAdvanceGate gate;
    gate.record (head (1, 2, 3));
    check (gate.shouldAdvance (head (2, 2, 3)), "3: slot change must advance");
    check (gate.shouldAdvance (head (1, 3, 3)), "3: sequence change must advance");
    check (gate.shouldAdvance (head (1, 2, 4)), "3: epoch change must advance");
}

// 4) epoch 前進が失敗した場合（record しない）は、同じ head で再試行できる。
void testFailureKeepsProgress()
{
    CoordinatorRetireAdvanceGate gate;
    const auto h = head (5, 7, 10);
    check (gate.shouldAdvance (h), "4: first attempt must advance");
    // publishEpoch が失敗した想定: record しない。
    check (gate.shouldAdvance (h), "4: failed advance must remain retryable");
    gate.record (h);
    check (! gate.shouldAdvance (h), "4: recorded head must not advance again");
}

// 5) head が 100 種類なら前進は 100 回まで。リング容量（128）を超えない。
void testBoundedAdvances()
{
    CoordinatorRetireAdvanceGate gate;
    int advances = 0;
    RetireHeadIdentity last {};
    for (std::uint32_t i = 0; i < 100; ++i)
    {
        const auto h = head (i % 8u, i, 1000u + i);
        if (gate.shouldAdvance (h))
        {
            ++advances;
            gate.record (h);
            last = h;
        }
    }
    check (advances == 100, "5: one advance per distinct head");
    check (advances <= 128, "5: advances must stay within the publishes ring capacity");

    // 直前に記録した head を 10,000 回観測しても追加の前進は起きない。
    int extra = 0;
    for (int i = 0; i < 10000; ++i)
        if (gate.shouldAdvance (last))
            ++extra;
    check (extra == 0, "5: repeated observation must not advance");
}

// 6) sequence の wraparound（0xFFFFFFFF -> 0）を別 head として扱う。
void testSequenceWraparound()
{
    CoordinatorRetireAdvanceGate gate;
    gate.record (head (0, 0xFFFFFFFFu, 7));
    check (gate.shouldAdvance (head (0, 0, 7)), "6: wraparound must be a new head");
}

// 7) slot 再利用（同じ slot で sequence が進む）を別 head として扱う。
void testSlotReuse()
{
    CoordinatorRetireAdvanceGate gate;
    gate.record (head (4, 10, 20));
    check (gate.shouldAdvance (head (4, 11, 21)), "7: reused slot with new sequence must advance");
}

// 8) reset で記録が消え、同じ head でも再び前進できる。
void testReset()
{
    CoordinatorRetireAdvanceGate gate;
    const auto h = head (6, 6, 6);
    gate.record (h);
    check (! gate.shouldAdvance (h), "8: recorded head must not advance");
    gate.reset();
    check (gate.shouldAdvance (h), "8: reset must allow the same head again");
}

// 9) invalid を record しても記録されない（空キューの誤記録を防ぐ）。
void testRecordOnlyValid()
{
    CoordinatorRetireAdvanceGate gate;
    gate.record (head (0, 0, 0, false));
    check (! gate.hasRecord(), "9: invalid head must not be recorded");
    check (gate.shouldAdvance (head (1, 1, 1)), "9: valid head must still advance");
}

} // namespace

int main()
{
    std::setvbuf (stdout, nullptr, _IONBF, 0);
    std::setvbuf (stderr, nullptr, _IONBF, 0);

    testInvalidHead();
    testSameHeadOnlyOnce();
    testTupleChangeAllowsAdvance();
    testFailureKeepsProgress();
    testBoundedAdvances();
    testSequenceWraparound();
    testSlotReuse();
    testReset();
    testRecordOnlyValid();

    if (g_failures != 0)
    {
        std::fprintf (stderr, "CoordinatorRetireAdvanceGateTests: FAIL (%d)\n", g_failures);
        return 1;
    }

    std::printf ("CoordinatorRetireAdvanceGateTests: PASS (9 groups)\n");
    return 0;
}
