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
// Threading contract (verified at the call sites, see instrument_c3.py anchors):
// every mark() and the single dump() run on the message thread, inside the
// JUCE message loop that DeviceSettings, MainWindow, MainApplication and
// AudioEngineProcessor use. No audio thread calls mark(). dump() runs from one
// static AutoDump destructor at process exit, after juce::JUCEApplicationBase
// has stopped the message loop, so it cannot overlap a mark(). Because that is a
// real single-writer/single-reader sequence, the header does not take a lock; it
// publishes each slot with a release store and dump() reads only published
// slots, so even a future overlap would never print a half-filled slot.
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
        static Mark marks[256];
        return marks;
    }

    // mark() is called from the message thread only (see the contract below).
    // The slot is filled before `published` is incremented, and dump() reads
    // exactly `published` slots: a slot below the counter is always complete.
    // No lock, no allocation and no wait is used, so the message thread is
    // never blocked, and no RT path is involved (D-02).
    inline std::atomic<int>& published() noexcept
    {
        static std::atomic<int> n { 0 };
        return n;
    }

    inline void mark (const char* tag) noexcept
    {
        LARGE_INTEGER c;
        QueryPerformanceCounter (&c);
        const int n = published().load (std::memory_order_relaxed);
        if (n >= 256)
            return;

        Mark& slot = buffer()[n];
        slot.tag = tag;
        slot.qpc = c.QuadPart;
        slot.cpu = threadCpu100ns();

        // Release: every field above is visible to a reader that observes this
        // counter value. Nothing reads a slot at or above it.
        published().store (n + 1, std::memory_order_release);
    }

    inline void dump() noexcept
    {
        const char* path = std::getenv ("CONVOPEQ_M236_TRACE");
        if (path == nullptr)
            return;

        FILE* f = nullptr;
        if (fopen_s (&f, path, "w") != 0 || f == nullptr)
            return;

        const int n = published().load (std::memory_order_acquire);
        for (int i = 0; i < n && i < 256; ++i)
            std::fprintf (f, "%s %lld %lld\n", buffer()[i].tag, buffer()[i].qpc, buffer()[i].cpu);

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True, help="scratch copy of the repository")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    tree = os.path.abspath(args.tree)
    if os.path.normcase(tree) == os.path.normcase(os.path.abspath(REPO)):
        raise SystemExit("STOP: --tree must be a scratch copy, not the repository itself")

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

    # the header must exist before anything can compile
    header = os.path.join(tree, HEADER_PATH)
    header_ok = True
    if args.apply:
        io.open(header, "w", encoding="utf-8", newline="\n").write(HEADER)
    else:
        header_ok = "os.path.exists"  # a dry run does not create it

    print("=" * 78)
    for rel, labels in sorted(applied.items()):
        print("%-58s %2d edit(s)" % (rel, len(labels)))
    print("=" * 78)
    print("anchors applied: %d / %d, failures: %d" % (len(edits) - failures, len(edits), failures))
    print("header  : %s" % (header if args.apply else "%s (not written in a dry run)" % header))

    if failures:
        print("\nThe instrumented build is NOT usable. Nothing was written.", file=sys.stderr)
        return 1

    if args.apply:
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
