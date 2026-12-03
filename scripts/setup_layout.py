"""setup_layout.py <dir> [--prefix-copy <code copy>]: recreates the directory layout of the training server inside <dir>
after scripts/download_assets.sh <dir>.

The unpacked release is linked (relative symlinks, nothing is copied) to the run paths that the scripts expect:
  models/teachers/<run>              -> runs/logs/rsl_rl/hnu_track_GapJumpVault_scene/<run>
  models/students/<student>          -> runs/students_gv/<student>
  models/skill_encoders/latent_<x>   -> runs/latent_<x>
  results/sim2sim_gv                 -> runs/sim2sim_gv
  results/logs/<file>                -> runs/logs/<file>
data/tkfq is already in place.

With --prefix-copy <code copy>, the code/ folder of this repository is also copied to <code copy> with the absolute
path of the training server (/root/gpufree-data/hnu_v2) replaced by <dir>.  The Python interpreter path
(/root/gpufree-data/venvs/mjlab/bin/python) is left as is.

  python scripts/setup_layout.py /data/gjv --prefix-copy /data/gjv/code
"""
import argparse
import os
import shutil

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SERVER = "/root/gpufree-data/hnu_v2"
MAP = [("models/teachers", "runs/logs/rsl_rl/hnu_track_GapJumpVault_scene"),
       ("models/students", "runs/students_gv"),
       ("models/skill_encoders", "runs"),
       ("results", "runs")]


def link(src, dst):
    if os.path.lexists(dst):
        return 0
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    os.symlink(os.path.relpath(src, os.path.dirname(dst)), dst)
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--prefix-copy", default=None)
    a = ap.parse_args()
    root = os.path.abspath(a.dir)
    made = 0
    for src_rel, dst_rel in MAP:
        src_dir = os.path.join(root, src_rel)
        if not os.path.isdir(src_dir):
            print("missing (run download_assets.sh first):", src_rel)
            continue
        for name in sorted(os.listdir(src_dir)):
            if src_rel == "results" and name == "logs":
                for f in sorted(os.listdir(os.path.join(src_dir, name))):
                    made += link(os.path.join(src_dir, name, f), os.path.join(root, "runs/logs", f))
                continue
            made += link(os.path.join(src_dir, name), os.path.join(root, dst_rel, name))
    print(f"{made} links created")
    if a.prefix_copy:
        out = os.path.abspath(a.prefix_copy)
        shutil.copytree(os.path.join(REPO, "code"), out, symlinks=True, dirs_exist_ok=True)
        n = 0
        for d, _, fs in os.walk(out):
            for f in fs:
                p = os.path.join(d, f)
                try:
                    s = open(p, encoding="utf-8").read()
                except (UnicodeDecodeError, OSError):
                    continue
                if SERVER in s:
                    open(p, "w", encoding="utf-8").write(s.replace(SERVER, root))
                    n += 1
        print(f"code copied to {out}, prefix replaced in {n} files")


if __name__ == "__main__":
    main()
