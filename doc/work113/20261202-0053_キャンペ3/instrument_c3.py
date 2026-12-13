"""Insert the issue-#236 measurement marks into a *copy* of the current tree.

Campaign 3 cannot reuse `exe_post.exe` (it is gone) and the current product code
carries no S2 marks, so Phase B needs an instrumented build. This script is the
campaign-1 `instrument.py` ported to the current sources. It never touches the
repository: `--tree` must point at a scratch copy, and `--apply` refuses to run
when the target is the repository itself.

The anchors come from `instrument.py`. One drifted and is overridden here:

    file/parse   The settings are now read through `convo::safeinput::parseXmlFile`
                 instead of `juce::XmlDocument::parse`, so the campaign-1 anchor no
                 longer matches. The replacement keeps the safe-input call.

`instrument.py` also inserted a `CONVOPEQ_M236_PREWARM` block. Campaign 1 and 2
never set that variable and campaign 3 does not either, so it is dropped: with the
variable unset the block was dead code, and leaving it out keeps the instrumented
program identical in behaviour to the shipping one.

Two further changes, both because of design decision D-02:

  * `m236::mark()` calls `GetThreadTimes`, and `instrument.py` also placed marks
    in `AudioEngineProcessor::processBlock`, which is the RT callback. D-02
    rejects in-callback CPU APIs (`doc/residual-20261101/
    D02-MEASUREMENT-DESIGN-20261101.md` measured GetThreadTimes at 300 ns p50
    and concluded it is not proven RT-safe). The processBlock marks are
    therefore not inserted. Every remaining mark is on a Non-RT path.
  * `threadCpu100ns()` used to return 0 when `GetThreadTimes` failed, which is
    indistinguishable from a real 0. It now returns -1, and the reader treats a
    negative endpoint as a measurement failure.
  * The marks are Non-RT but not all on one thread: `AudioEngine::prepareToPlay`
    has a Non-MT branch (`PrepareToPlayNonMt`), and `ASSERT_NON_RT_THREAD()` does
    not promise the message thread. The generated header therefore reserves and
    publishes each slot separately, which is safe for concurrent writers without
    a lock (see HEADER).

Usage:
    python instrument_c3.py --tree <scratch copy> --dry-run
    python instrument_c3.py --tree <scratch copy> --apply
"""

import argparse
import ast
import importlib.util
import io
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ORIGINAL = os.path.join(os.path.dirname(HERE), "20261122-1652_236原因分析", "instrument.py")
REPO = r"C:\VSC_Project\integ\ConvoPeq"

# variable name in instrument.py -> path relative to the tree root
FILES = {
    "ds": r"src\DeviceSettings.cpp",
    "mw": r"src\MainWindow.cpp",
    "ma": r"src\MainApplication.cpp",
    "ap": r"src\audioengine\AudioEngineProcessor.cpp",
    "pp": r"src\audioengine\AudioEngine.Processing.PrepareToPlay.cpp",
}
HEADER_PATH = r"src\M236Trace.h"

# The one anchor that drifted since campaign 1.
OVERRIDES = {
    "file/parse": (
        '''    auto file = getSettingsFile();

    if (file.existsAsFile())
    {
        if (auto xml = convo::safeinput::parseXmlFile (file))
        {
''',
        '''    m236::mark("file_begin");
    auto file = getSettingsFile();
    const bool settingsFileExists = file.existsAsFile();
    m236::mark("file_end");

    if (settingsFileExists)
    {
        m236::mark("parse_begin");
        auto xml = convo::safeinput::parseXmlFile (file);
        m236::mark("parse_end");
        if (xml != nullptr)
        {
'''),
    # instrument.py guarded this block with CONVOPEQ_M236_REINIT, which no
    # campaign sets: it was dead code that still changed the instrumented tree.
    # The marks it inserted (reinit_begin/reinit_end) are not read by campaign 3,
    # so the block is dropped instead of being carried along.
    "file branch end": (
        '''
            return;
        }
    }
''',
        '''            m236::mark("convolver_end");
            m236::mark("restore_end");
            return;
        }
    }
'''),
}


# Replacement for instrument.py's HEADER. Same marks, but a failed
# GetThreadTimes is reported as -1 instead of 0, so "could not read" and "the
# thread used no CPU" stay distinguishable. mark() itself must not be called
# from an RT thread; every call site this script inserts is Non-RT (see the
# module docstring).
HEADER = r'''// Measurement-only QPC marks for issue #236. Not committed.
//
// CPU time comes from GetThreadTimes. Design decision D-02 forbids calling that
// from an RT callback, so mark() must only be used on Non-RT paths. It returns
// -1 in the cpu column when the value cannot be read, which the campaign reader
// treats as a measurement failure rather than as zero.
//
// Threading contract (re-checked against the real call paths, see
// instrument_c3.py anchors):
//
//   * mark() is Non-RT only: D-02 forbids GetThreadTimes in the RT callback and
//     no processBlock anchor exists. It is NOT message-thread-only, however.
//     AudioEngine::prepareToPlay() branches to PrepareToPlayNonMt, and
//     ASSERT_NON_RT_THREAD() does not promise the message thread. The 43 anchors
//     can therefore run on more than one Non-RT thread, so mark() is written for
//     concurrent writers rather than assuming a single one.
//   * A writer reserves a slot with compare_exchange (0 -> 1), fills it, then
//     stores 2 with release. Two writers can never hold the same slot, and a
//     slot is read only after its own completion flag is set.
//   * dump() runs from one static AutoDump destructor at process exit, after
//     juce::JUCEApplicationBase has stopped the loops. It prints a slot only
//     when that slot is ready (acquire), so a writer that overlapped dump would
//     leave an incomplete slot unprinted, never printed half-filled. Completion
//     order may differ from reservation order; each slot is decided on its own.
//   * No lock, allocation or wait is used on any mark() path.
//   * 256 slots exist. A mark that finds every slot reserved is dropped; the
//     required tags are then missing from the trace and the measurement fails,
//     so the limit is never reported as success.
#pragma once
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <windows.h>

namespace m236
{
    struct Mark
    {
        const char* tag;
        long long qpc;
        long long cpu;
    };

    inline long long threadCpu100ns() noexcept
    {
        FILETIME creation, exit, kernel, user;
        if (GetThreadTimes (GetCurrentThread(), &creation, &exit, &kernel, &user) == 0)
            return -1;
        const long long k = (static_cast<long long> (kernel.dwHighDateTime) << 32) | kernel.dwLowDateTime;
        const long long u = (static_cast<long long> (user.dwHighDateTime) << 32) | user.dwLowDateTime;
        return k + u;
    }

    inline Mark* buffer() noexcept
    {
        // Static storage is zero-initialised before any mark() runs.
        static Mark marks[256] = {};
        return marks;
    }

    // Slot lifecycle: 0 = free, 1 = reserved and being written, 2 = ready.
    inline std::atomic<int>* states() noexcept
    {
        static std::atomic<int> state[256] = {};
        return state;
    }

    // mark() may run on more than one Non-RT thread (see the contract above).
    // Reservation and publication are separate: compare_exchange gives this
    // writer sole ownership of one slot, and only that writer sets it ready.
    //
    // Cost, stated so it is not mistaken for free: one successful
    // compare_exchange is a locked instruction (LOCK CMPXCHG). The loop makes
    // at most 256 attempts in total (one per slot) and never retries the same
    // slot, so a mark cannot spin. A thread-local hint starts the scan at the
    // slot after that thread's previous mark, which makes the usual case one
    // attempt; the hint is plain thread-local storage (no allocation, no lock,
    // no system call). 256 is the hard ceiling: once every slot is taken, the
    // mark is dropped rather than overwriting a slot, and the missing tag fails
    // the run in campaign3.parse_trace().
    inline void mark (const char* tag) noexcept
    {
        LARGE_INTEGER c;
        QueryPerformanceCounter (&c);

        thread_local int hint = 0;
        std::atomic<int>* const state = states();
        int index = -1;
        int tried = 0;
        int i = hint;
        while (tried < 256)
        {
            int expected = 0;
            if (state[i].compare_exchange_strong (expected, 1,
                                                  std::memory_order_acq_rel,
                                                  std::memory_order_relaxed))
            {
                index = i;
                break;
            }
            ++tried;
            if (++i == 256)
                i = 0;
        }
        if (index < 0)
            return;   // full: dropped, and the missing tag fails the run
        hint = (index + 1) % 256;

        Mark& slot = buffer()[index];
        slot.tag = tag;
        slot.qpc = c.QuadPart;
        slot.cpu = threadCpu100ns();

        // Release: all three fields are visible to a reader that sees "ready".
        state[index].store (2, std::memory_order_release);
    }

    inline void dump() noexcept
    {
        // The trace path comes from the campaign, whose directories can contain
        // non-ASCII names. The narrow getenv/fopen pair would go through the
        // ANSI code page and fail there, so the wide API is used throughout.
        wchar_t path[32768];
        const DWORD capacity = (DWORD)(sizeof path / sizeof path[0]);
        const DWORD length = GetEnvironmentVariableW (L"CONVOPEQ_M236_TRACE",
                                                      path, capacity);
        if (length == 0 || length >= capacity)
            return;

        FILE* f = nullptr;
        if (_wfopen_s (&f, path, L"w") != 0 || f == nullptr)
            return;

        std::atomic<int>* const state = states();
        for (int i = 0; i < 256; ++i)
        {
            // Acquire: print only a slot whose writer has finished. A slot still
            // being written (or one that completed out of order) is decided on
            // its own flag, never on a shared counter.
            if (state[i].load (std::memory_order_acquire) != 2)
                continue;
            std::fprintf (f, "%s %lld %lld\n", buffer()[i].tag, buffer()[i].qpc, buffer()[i].cpu);
        }

        std::fclose (f);
    }

    struct AutoDump
    {
        ~AutoDump() { dump(); }
    };
}
'''


def load_original():
    spec = importlib.util.spec_from_file_location("instrument236", ORIGINAL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def anchors(original):
    """The (target file, label, old, new) edits, in the order apply() made them.

    Some edits sit inside `if "M236Trace.h" not in ap:` guards, so the walk has to
    descend into statements while keeping source order. The variable being edited
    changes with the preceding `ap = read(AP)`, so it is tracked as we go.
    """
    tree = ast.parse(io.open(ORIGINAL, encoding="utf-8").read())
    apply_fn = [n for n in ast.walk(tree)
                if isinstance(n, ast.FunctionDef) and n.name == "apply"][0]

    out = []

    def walk(statements, current):
        for node in statements:
            if isinstance(node, ast.Assign):
                name = getattr(node.targets[0], "id", None)
                current = name or current
                call = node.value
                if isinstance(call, ast.Call) and getattr(call.func, "id", None) == "sub1":
                    if len(call.args) != 4:
                        continue
                    try:
                        old = ast.literal_eval(call.args[1])
                        new = ast.literal_eval(call.args[2])
                        label = ast.literal_eval(call.args[3])
                    except ValueError:
                        # the include edit concatenates DS_INCLUDE; re-create it
                        if current == "ds":
                            old = '#include "DeviceSettings.h"'
                            new = old + '\n#include "M236Trace.h"\n'
                            label = "ds include"
                        else:
                            raise
                    if label in OVERRIDES:
                        old, new = OVERRIDES[label]
                    out.append((current, label, old, new))
            elif isinstance(node, ast.If):
                current = walk(node.body, current)
                current = walk(node.orelse, current)
        return current

    walk(apply_fn.body, None)
    # D-02: no CPU API in the RT callback. The processBlock marks exist only to
    # count the first five callbacks; campaign 3 does not read them, and keeping
    # them would call GetThreadTimes inside the audio callback.
    without_rt = [edit for edit in out if edit[1] != "cb first"]
    dropped = len(out) - len(without_rt)
    if dropped != 1:
        raise SystemExit("expected exactly one RT-callback edit to drop, found %d"
                         % dropped)
    return without_rt


def sub1(text, old, new, label):
    count = text.count(old)
    if count != 1:
        raise SystemExit("anchor %s matched %d times (expected 1)" % (label, count))
    return text.replace(old, new, 1)


def _is_within(child, parent):
    """True when child is parent or lies under it, after resolving links."""
    child = os.path.normcase(os.path.realpath(child))
    parent = os.path.normcase(os.path.realpath(parent))
    try:
        return os.path.commonpath([child, parent]) == parent
    except ValueError:
        # different drives
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True, help="scratch copy of the repository")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    tree = os.path.abspath(args.tree)
    # The repository must not be instrumented, and neither may a directory that
    # contains it. realpath resolves junctions and symlinked parents, so a
    # subdirectory of the repository or a junction to it is refused too.
    if _is_within(tree, REPO) or _is_within(REPO, tree):
        raise SystemExit(
            "STOP: --tree must be a scratch copy outside the repository; %s "
            "and %s overlap" % (tree, REPO))

    original = load_original()
    edits = anchors(original)

    texts = {}
    applied = {}
    failures = 0
    for var, label, old, new in edits:
        rel = FILES[var]
        if rel not in texts:
            p = os.path.join(tree, rel)
            if not os.path.isfile(p):
                raise SystemExit("STOP: source file not found: %s" % p)
            texts[rel] = io.open(p, encoding="utf-8").read()
        try:
            texts[rel] = sub1(texts[rel], old, new, label)
        except SystemExit as exc:
            print("FAIL  %-24s %s" % (label, exc))
            failures += 1
        else:
            applied.setdefault(rel, []).append(label)

    header = os.path.join(tree, HEADER_PATH)

    print("=" * 78)
    for rel, labels in sorted(applied.items()):
        print("%-58s %2d edit(s)" % (rel, len(labels)))
    print("=" * 78)
    print("anchors applied: %d / %d, failures: %d" % (len(edits) - failures, len(edits), failures))
    print("header  : %s" % (header if args.apply else "%s (not written in a dry run)" % header))

    if failures:
        print("\nThe instrumented build is NOT usable. No source or header was "
              "written.", file=sys.stderr)
        return 1

    if args.apply:
        # The header is written only after every anchor succeeded, so a failed
        # run leaves the tree exactly as it was.
        io.open(header, "w", encoding="utf-8", newline="\n").write(HEADER)
        for rel, text in texts.items():
            p = os.path.join(tree, rel)
            io.open(p, "w", encoding="utf-8", newline="\n").write(text)
            print("wrote", p)
        print("\ninstrumented tree ready: %s" % tree)
    else:
        print("\nDry run OK. Every anchor matches exactly once; nothing was written.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
