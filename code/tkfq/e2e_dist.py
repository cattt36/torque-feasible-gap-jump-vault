"""Success of an E2E run against the distance mismatch between the real course and the stored course of the selected
trial:  python e2e_dist.py <eval dir> <e2e scene dir>
d_pit = real pit centre - stored pit centre (from the start), d_obs = real obstacle - stored obstacle,
d_gap = d_obs - d_pit (pit -> obstacle stretch).  Positive = further away / longer than stored."""
import glob, json, os, sys
import numpy as np


def main():
    ev, scene = sys.argv[1:3]
    s = json.load(open(sorted(glob.glob(os.path.join(ev, "eval_GapJumpVault*.json")))[0]))
    idx = {r["clip"]: r for r in json.load(open(os.path.join(scene, "e2e_index.json"))) if r["clip"]}
    R = []
    for c in s["clips"]:
        r = idx.get(c["clip"])
        if r is None:
            continue
        co, st = r["course"], r["selected"]["stored"]
        dp = co["near"] + co["pit"] / 2 - (st[0] + st[1]) / 2
        do = co["obs"] - st[2]
        R.append((dp, do, do - dp, c["success_rate"], r["selected"]["size"] == "L"))
    R = np.array(R)
    print(f"{os.path.basename(ev)}: overall {s['success_rate'] * 100:.1f}%, {len(R)} courses")
    edges = [-9, -0.5, -0.35, -0.2, -0.1, 0.1, 0.2, 0.35, 0.5, 9]
    for name, col in (("d_pit (run-up longer +)", 0), ("d_gap (pit->obstacle longer +)", 2), ("d_obs", 1)):
        for lab, m in (("all", np.ones(len(R), bool)), ("jump", R[:, 4] == 0), ("vault", R[:, 4] == 1)):
            row = f"  {name:32s} {lab:5s}"
            for a, b in zip(edges[:-1], edges[1:]):
                k = m & (R[:, col] >= a) & (R[:, col] < b)
                row += f" | {R[k, 3].mean() * 100:5.1f} ({k.sum():3d})" if k.sum() >= 5 else " |     - (  0)"
            print(row)
    print("  bins [m]: " + "  ".join(f"{a:+.2f}..{b:+.2f}" for a, b in zip(edges[:-1], edges[1:])))
    # both small
    for lim in (0.1, 0.2, 0.3, 0.4, 0.5):
        k = (np.abs(R[:, 0]) <= lim) & (np.abs(R[:, 2]) <= lim)
        print(f"  |d_pit| and |d_gap| <= {lim:.1f} m: {R[k, 3].mean() * 100:5.1f} % ({k.sum()} courses)")


if __name__ == "__main__":
    main()
