"""Held-frame statistics of retargeted trajectories (root xy unchanged between consecutive frames)."""
import glob, os, sys, zipfile, io
import numpy as np
def stats(Q):
    xy = Q[:, :2]
    same = np.abs(np.diff(xy, axis=0)).max(1) < 1e-9
    v = np.linalg.norm(np.diff(xy, axis=0), axis=1) * 120
    # active part: between first and last frame with smoothed speed > 0.5 m/s
    from numpy.lib.stride_tricks import sliding_window_view
    vs = np.convolve(v, np.ones(24) / 24, mode="same")
    act = np.where(vs > 0.5)[0]
    if len(act) < 10: return None
    a, b = act[0], act[-1]
    s = same[a:b]
    runs, n = [], 0
    for x in s:
        if x: n += 1
        else:
            if n: runs.append(n + 1)
            n = 0
    if n: runs.append(n + 1)
    return dict(active=b - a, held_pct=100 * s.mean(), max_hold=max(runs) if runs else 1, n_holds=len(runs))
for label, pat in [(a.split("=")[0], a.split("=")[1]) for a in sys.argv[1:]]:
    out = []
    for f in sorted(glob.glob(pat)):
        if f.endswith(".zip"):
            z = zipfile.ZipFile(f); n = [x for x in z.namelist() if x.endswith(".npz")][0]
            Q = np.load(io.BytesIO(z.read(n)))["data"]
        else:
            Q = np.load(f, allow_pickle=True)["qpos"]
        s = stats(Q)
        if s: out.append(s)
    hp = np.array([o["held_pct"] for o in out]); mh = np.array([o["max_hold"] for o in out])
    print(f"{label:22s} n={len(out):3d} held frames in active part: median {np.median(hp):5.1f}% (min {hp.min():.1f}, max {hp.max():.1f}); longest hold: median {np.median(mh):.0f}, max {mh.max()} frames")
