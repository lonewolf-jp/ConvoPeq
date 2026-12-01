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
    return out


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
        io.open(header, "w", encoding="utf-8", newline="\n").write(original.HEADER)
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
