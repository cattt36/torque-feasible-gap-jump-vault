"""Rename TiaoKengFanQiang -> GapJumpVault-Large and TiaoKengFanQiang-xiao -> GapJumpVault-Small
(user decision ) below a root directory: directory names, file names, and the trial ids
inside small text files (json / csv tables).  Raw mocap exports (bvh, joint csv, zip) keep their content.

  python rename_gapjumpvault.py <root> [--apply] [--log rename_log.csv]

Not touched: the two old "TiaoKengFanQiang-Xiao_007/010_A" recordings of 05-21 (different takes).
"""
import argparse
import csv
import os
import re

SMALL = re.compile(r"Ti?aoKengFanQiang[-_]xiao")          # lower-case x only: "-Xiao_" are the old 05-21 takes
LARGE = re.compile(r"Ti?aoKengFanQiang(?![-_][xX]iao)")
KEEP = re.compile(r"Ti?aoKengFanQiang-Xiao_")
TEXT_DIRS = ("LLM_annotation", "LLM_annotation_L4", "Supplement")
TEXT_EXT = (".json", ".csv")


def new_name(s):
    if KEEP.search(s):
        return s
    return LARGE.sub("GapJumpVault-Large", SMALL.sub("GapJumpVault-Small", s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--log", default=None)
    ap.add_argument("--text-all", action="store_true", help="rewrite ids inside every small text file, not only in TEXT_DIRS")
    ap.add_argument("--skip", default="pipeline_v2", help="comma separated top-level directories to skip")
    args = ap.parse_args()
    skip = set(args.skip.split(","))
    ops, texts = [], []
    for d, dirs, files in os.walk(args.root, topdown=False):
        rel = os.path.relpath(d, args.root)
        top = rel.split(os.sep)[0]
        if top in skip:
            continue
        for f in files:
            if not re.search(r"aoKengFanQiang", f) and not re.search(r"aoKengFanQiang", rel):
                continue
            p = os.path.join(d, f)
            if (args.text_all or top in TEXT_DIRS) and f.lower().endswith(TEXT_EXT) and os.path.getsize(p) < 5e6:
                texts.append(p)
            n = new_name(f)
            if n != f:
                ops.append((p, os.path.join(d, n)))
        for x in dirs:
            n = new_name(x)
            if n != x:
                ops.append((os.path.join(d, x), os.path.join(d, n)))
    n_text = 0
    for p in texts:
        b = open(p, "rb").read()
        s = b.decode("latin-1")
        s2 = "".join(new_name(part) for part in re.split(r"(?<=\n)", s))
        if s2 != s:
            n_text += 1
            if args.apply:
                open(p, "wb").write(s2.encode("latin-1"))
    clash = [b for a, b in ops if os.path.exists(b)]
    print("renames:", len(ops), "text files rewritten:", n_text, "clashes:", len(clash))
    for c in clash[:10]:
        print("  CLASH", c)
    if args.apply and not clash:
        for a, b in ops:   # files first, then directories (walk is bottom-up)
            os.rename(a, b)
    if args.log:
        with open(args.log, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["old", "new"])
            w.writerows([[os.path.relpath(a, args.root), os.path.relpath(b, args.root)] for a, b in ops])
    for a, b in ops[:6] + ops[-6:]:
        print("  ", os.path.relpath(a, args.root), "->", os.path.basename(b))


if __name__ == "__main__":
    main()
