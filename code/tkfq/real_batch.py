"""All stations of a real perception recording of the GapJumpVault course (see real_scan.py for one station).

  python real_batch.py <root with one folder per station, each holding one recording dir> [--out fig.png]

Per station, LiDAR (Mid360, all frames pooled) and depth camera (D435i, temporal median):
  floor plane -> floor frame (origin under the sensor, z up); the course axis from the front face of the box
  (densest cluster of points 0.15-0.5 m high ahead of the robot; PCA of its footprint), corridor +-0.4 m around
  the box centre line;
  LiDAR:  mat near / far edge and height (longest run of 5 cm cells 3-12 cm high), box front face, box top height;
  depth:  runway range seen, height read on the mat (where the LiDAR sees it) against the floor noise, box front face
          and top height if in view, temporal noise.
The depth camera's yaw to the course is taken from its own view of the box face when it sees it, otherwise from the
LiDAR yaw plus the median camera-LiDAR yaw offset of the stations where both see the box.
"""
import argparse
import glob
import json
import os

import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import real_scan as rs  # noqa: E402

CELL = 0.05


def rot(q, yaw_deg):
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    return np.stack([c * q[:, 0] + s * q[:, 1], -s * q[:, 0] + c * q[:, 1], q[:, 2]], 1)


def find_box(q, bearing=18.0, rmin=0.3):
    """front face of the box in a floor frame: (yaw of the course axis [deg], face x, centre y, points) or None"""
    r = np.hypot(q[:, 0], q[:, 1])
    m = (q[:, 2] > 0.15) & (q[:, 2] < 0.5) & (q[:, 0] > 0.25) & (r > rmin) & (r < 10.5) & \
        (np.abs(np.degrees(np.arctan2(q[:, 1], q[:, 0]))) < bearing)
    f = q[m]
    if len(f) < 60:
        return None
    h, xe, ye = np.histogram2d(f[:, 0], f[:, 1], bins=[np.arange(0, 10.6, 0.1), np.arange(-4, 4.01, 0.1)])
    i, j = np.unravel_index(np.argmax(h), h.shape)
    c = np.array([xe[i] + 0.05, ye[j] + 0.05])
    for _ in range(4):
        k = np.hypot(f[:, 0] - c[0], f[:, 1] - c[1]) < 0.65
        if k.sum() < 40:
            return None
        c = f[k, :2].mean(0)
    g = f[k, :2]
    ax = np.linalg.svd(g - g.mean(0), full_matrices=False)[2][0]       # along the face
    nrm = np.array([-ax[1], ax[0]])
    nrm = nrm if nrm[0] > 0 else -nrm
    yaw = float(np.degrees(np.arctan2(nrm[1], nrm[0])))
    if abs(yaw) > 30:                                                  # a blob, not a face
        yaw = float(np.degrees(np.arctan2(c[1], c[0])))
    a = rot(np.c_[g, np.zeros(len(g))], yaw)
    return dict(yaw=yaw, x=float(np.percentile(a[:, 0], 10)), y=float(np.median(a[:, 1])),
                w=float(np.percentile(a[:, 1], 98) - np.percentile(a[:, 1], 2)), n=int(k.sum()))


def profile(q, yc, x0=-7.0, x1=10.5, half=0.4):
    m = np.abs(q[:, 1] - yc) < half
    xs = np.arange(x0, x1, CELL)
    ix = np.floor((q[m, 0] - x0) / CELL).astype(int)
    z = np.full(len(xs), np.nan)
    sd, cnt = z.copy(), np.zeros(len(xs), int)
    ok = (ix >= 0) & (ix < len(xs))
    order = np.argsort(ix[ok], kind="stable")
    ii, zz = ix[ok][order], q[m, 2][ok][order]
    u, st, c = np.unique(ii, return_index=True, return_counts=True)
    for k, s0, c0 in zip(u, st, c):
        if c0 >= 5:
            z[k], sd[k] = np.median(zz[s0:s0 + c0]), np.std(zz[s0:s0 + c0])
        cnt[k] = c0
    return xs, z, sd, cnt


def mat_run(xs, z, lo=0.03, hi=0.12, self_r=0.9, gap=2):
    ok = (z > lo) & (z < hi) & (np.abs(xs + CELL / 2) > self_r)
    best, i = None, 0
    while i < len(xs):
        if ok[i]:
            j, last = i, i
            while j < len(xs) and (ok[j] or j - last <= gap):
                if ok[j]:
                    last = j
                j += 1
            if best is None or last - i > best[1] - best[0]:
                best = (i, last)
            i = last + 1
        else:
            i += 1
    if best is None or (best[1] - best[0] + 1) * CELL < 0.5:
        return None
    a, b = best
    return dict(near=float(xs[a]), far=float(xs[b] + CELL), h=float(np.nanmedian(z[a + 1:b])))


def box_top(q, face, yc):
    m = (q[:, 0] > face - 0.05) & (q[:, 0] < face + 0.85) & (np.abs(q[:, 1] - yc) < 0.3) & (q[:, 2] > 0.3) & (q[:, 2] < 1.1)
    return (float(np.percentile(q[m, 2], 95)), int(m.sum())) if m.sum() >= 20 else (None, int(m.sum()))


def lidar_station(rec):
    bag = sorted(glob.glob(os.path.join(rec, "lidar", "*.db3")))
    frames, _ = rs.read_bag(bag[0])
    p = np.concatenate(frames)
    r = np.linalg.norm(p, axis=1)
    p = p[(r > 0.4) & (r < 15.0) & np.isfinite(r)]
    n, d, _ = rs.ransac_floor(p)
    q0 = rs.floor_frame(p, n, d, np.array([1.0, 0.0, 0.0]), 0.0)
    out = dict(height=d, frames=len(frames))
    b = find_box(q0, rmin=1.0)
    yaw, yc = (b["yaw"], b["y"]) if b else (0.0, 0.0)
    q = rot(q0, yaw)
    xs, z, sd, cnt = profile(q, yc)
    out.update(yaw=yaw, yc=yc, box=b, mat=mat_run(xs, z), q=q, prof=(xs, z, sd, cnt))
    if b:
        out["top"], out["top_n"] = box_top(q, b["x"], yc)
        out["face_n"] = b["n"]
    seen = xs[(cnt >= 5) & (xs > 0.9) & (z < 0.03)]
    out["floor_to"] = float(seen.max()) if len(seen) else None
    return out


def depth_station(rec):
    from PIL import Image
    info = json.load(open(os.path.join(rec, "depth", "camera_info.json")))
    k = info["intrinsics"]
    files = sorted(glob.glob(os.path.join(rec, "depth", "depth_*.png")))
    st = np.stack([np.asarray(Image.open(f)).astype(np.float32) for f in files[::3]])
    st[st == 0] = np.nan
    with np.errstate(all="ignore"):
        valid = np.isfinite(st).mean(0)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            z = np.nanmedian(st, 0) * info["meters_per_depth_unit"]
            sd = np.nanstd(st, 0) * info["meters_per_depth_unit"]
    v, u = np.mgrid[0:z.shape[0], 0:z.shape[1]]
    m = np.isfinite(z) & (valid > 0.5) & (z > 0.2) & (z < 12.0)
    p = np.stack([(u[m] - k["cx"]) / k["fx"] * z[m], (v[m] - k["cy"]) / k["fy"] * z[m], z[m]], 1).astype(np.float64)
    n, d, share = rs.ransac_floor(p, thr=0.015)
    rest = p[np.abs(p @ n + d) > 0.025]                                # a parallel plane a few cm lower = the real floor
    if len(rest) > 0.12 * len(p):
        try:
            n2, d2, _ = rs.ransac_floor(rest, thr=0.015, dist=(d + 0.03, d + 0.12))
            if n2 @ n > np.cos(np.radians(4.0)) and (np.abs(rest @ n2 + d2) < 0.015).sum() > 0.10 * len(p):
                n, d = n2, d2
        except TypeError:
            pass
    q0 = rs.floor_frame(p, n, d, np.array([0.0, 0.0, 1.0]), 0.0)
    noise = {}
    for lo, hi in ((0.5, 1.5), (1.5, 2.5), (2.5, 3.5), (3.5, 6.0)):
        mm = m & (z >= lo) & (z < hi)
        if mm.sum() > 200:
            noise[f"{lo}-{hi}"] = float(np.nanmedian(sd[mm]))
    return dict(height=d, pitch=float(np.degrees(np.arcsin(np.clip(-n[2], -1, 1)))),
                roll=float(np.degrees(np.arctan2(n[0], -n[1]))), valid=float(m.mean()), q0=q0, box=find_box(q0), noise=noise,
                zrange=(float(np.nanpercentile(z[m], 1)), float(np.nanpercentile(z[m], 99))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    res = {}
    for st in sorted(os.listdir(a.root)):
        recs = [r for r in glob.glob(os.path.join(a.root, st, "*")) if os.path.isdir(os.path.join(r, "lidar"))]
        if not recs:
            continue
        res[st] = dict(lidar=lidar_station(recs[0]), depth=depth_station(recs[0]))
        print(f"read {st}", flush=True)
    off = [r["depth"]["box"]["yaw"] - r["lidar"]["yaw"] for r in res.values() if r["depth"]["box"] and r["lidar"]["box"]]
    off = float(np.median(off)) if off else 0.0
    print(f"camera - LiDAR yaw offset {off:+.1f} deg (median of {sum(1 for r in res.values() if r['depth']['box'])} stations)")

    print("\nLiDAR (distances from the sensor along the course axis [m])")
    print("station  height  yaw    floor seen to  mat near  mat far  mat len  mat h[cm]  box face  box y   box top  (face pts)")
    for st, r in res.items():
        L = r["lidar"]
        mt, b = L["mat"], L["box"]
        f = lambda v, w=7, p=2: f"{v:{w}.{p}f}" if v is not None else " " * (w - 1) + "-"  # noqa: E731
        print(f"{st:7s} {L['height']:6.3f} {L['yaw']:+5.1f}   {f(L['floor_to'])}       "
              f"{f(mt['near'] if mt else None)}  {f(mt['far'] if mt else None)}  {f(mt['far'] - mt['near'] if mt else None)}  "
              f"{f(mt['h'] * 100 if mt else None, 7, 1)}   {f(b['x'] if b else None)}  {f(L['yc'], 6)}  {f(L.get('top'))}  "
              f"({L.get('face_n', 0)})")

    print("\ndepth camera")
    print("station  height  pitch  roll   yaw(src)     runway seen   mat: height read [cm] (std) | floor (std)     box face  box top   noise [cm] by range")
    for st, r in res.items():
        Dp, L = r["depth"], r["lidar"]
        yaw, src = (Dp["box"]["yaw"], "box") if Dp["box"] else (L["yaw"] + off, "lidar")
        q = rot(Dp["q0"], yaw)
        b = find_box(Dp["q0"])
        yc = b["y"] if b else 0.0
        xs, z, sd, cnt = profile(q, yc if b else 0.0, x0=0.0, x1=6.0)
        seen = xs[cnt >= 5]
        txt_mat = "            -              "
        mt = L["mat"]
        if mt and len(seen):
            inm = (xs > mt["near"] + 0.1) & (xs < mt["far"] - 0.15) & np.isfinite(z)
            outm = ((xs < mt["near"] - 0.1) | (xs > mt["far"] + 0.25)) & np.isfinite(z) & (z < 0.2)
            if inm.sum() >= 3 and outm.sum() >= 3:
                txt_mat = (f"{np.median(z[inm]) * 100:5.1f} ({np.std(z[inm]) * 100:3.1f}, {inm.sum() * CELL:.2f} m) | "
                           f"{np.median(z[outm]) * 100:5.1f} ({np.std(z[outm]) * 100:3.1f})")
        face = top = None
        if b:
            face = b["x"]
            top, _ = box_top(q, b["x"], b["y"])
        f = lambda v, w=7, p=2: f"{v:{w}.{p}f}" if v is not None else " " * (w - 1) + "-"  # noqa: E731
        rng = f"{seen.min():.2f}-{seen.max() + CELL:.2f}" if len(seen) else "-"
        print(f"{st:7s} {Dp['height']:6.3f} {Dp['pitch']:5.1f} {Dp['roll']:+5.1f}  {yaw:+5.1f}({src:5s})  {rng:11s}   {txt_mat:44s}  "
              f"{f(face)}  {f(top)}   " + ", ".join(f"{k}: {v * 100:.1f}" for k, v in Dp["noise"].items()))
        r["depth"].update(q=q, prof=(xs, z, sd, cnt), yaw=yaw)

    if a.out:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        n = len(res)
        fig, ax = plt.subplots(n, 3, figsize=(21, 3.4 * n), squeeze=False, gridspec_kw=dict(width_ratios=[1.6, 1.0, 1.0]))
        for i, (st, r) in enumerate(res.items()):
            L, Dp = r["lidar"], r["depth"]
            hm, cnt = rs.hmap(L["q"], (-6.0, 10.0), (-2.5, 2.5))
            hm[cnt < 2] = np.nan
            ax[i, 0].imshow(hm.T, origin="lower", extent=(-6, 10, -2.5, 2.5), vmin=-0.03, vmax=0.12, cmap="viridis", aspect="equal")
            ax[i, 0].plot(0, 0, "r+", ms=12)
            ax[i, 0].set(title=f"{st}: LiDAR height map, course axis = x (colour -3..12 cm)", ylabel="y [m]")
            hm, cnt = rs.hmap(Dp["q"], (-0.5, 4.5), (-2.0, 2.0))
            hm[cnt < 2] = np.nan
            ax[i, 1].imshow(hm.T, origin="lower", extent=(-0.5, 4.5, -2, 2), vmin=-0.03, vmax=0.12, cmap="viridis", aspect="equal")
            ax[i, 1].plot(0, 0, "r+", ms=12)
            ax[i, 1].set(title=f"{st}: depth height map")
            xs, z, _, _ = L["prof"]
            ax[i, 2].plot(xs, z * 100, ".-", ms=3, lw=0.8, label="LiDAR")
            xs, z, _, _ = Dp["prof"]
            ax[i, 2].plot(xs, z * 100, ".-", ms=3, lw=0.8, label="depth")
            ax[i, 2].set(title=f"{st}: height along the course [cm]", ylim=(-8, 95), xlim=(-6, 10))
            ax[i, 2].grid(alpha=0.3)
            ax[i, 2].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(a.out, dpi=90)
        print("->", a.out)


if __name__ == "__main__":
    main()
