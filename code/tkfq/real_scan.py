"""First look at a real perception recording of the GapJumpVault course (G1 head D435i depth + Livox Mid360 bag).

  python real_scan.py <recording dir> [--yaw-lidar deg] [--yaw-depth deg] [--out fig.png]

Recording dir: capture_manifest.json, depth/camera_info.json + depth_XXXX.png (Z16), lidar/*.db3 (ROS 2 sqlite3 bag
with sensor_msgs/PointCloud2; read with sqlite3 + a small CDR reader, no ROS needed).

Per sensor: all frames of the standing robot pooled, floor plane by RANSAC, points expressed in a floor frame (origin
under the sensor, z up, x = the sensor's forward axis projected on the floor, rotated by --yaw-*), 5 cm height map,
height profile along the runway (|y| < 0.4 m) and simple edge estimates (mat = first / last cell above 2.5 cm
before 5 m; obstacle = cells above 0.3 m).
"""
import argparse
import glob
import json
import os
import sqlite3
import struct

import numpy as np

DT = {1: "i1", 2: "u1", 3: "<i2", 4: "<u2", 5: "<i4", 6: "<u4", 7: "<f4", 8: "<f8"}


class Cdr:
    def __init__(self, b):
        self.b, self.o = b, 4

    def align(self, n):
        self.o += (-(self.o - 4)) % n

    def u32(self):
        self.align(4)
        v = struct.unpack_from("<I", self.b, self.o)[0]
        self.o += 4
        return v

    def u8(self):
        v = self.b[self.o]
        self.o += 1
        return v

    def string(self):
        n = self.u32()
        v = bytes(self.b[self.o:self.o + n - 1]).decode()
        self.o += n
        return v


def cloud(msg):
    r = Cdr(msg)
    r.u32(), r.u32()
    frame = r.string()
    h, w = r.u32(), r.u32()
    fields = []
    for _ in range(r.u32()):
        name = r.string()
        off = r.u32()
        dt = r.u8()
        cnt = r.u32()
        fields.append((name, off, dt, cnt))
    r.u8()
    step, _row = r.u32(), r.u32()
    n = r.u32()
    data = np.frombuffer(msg, dtype=np.uint8, count=n, offset=r.o)
    dtype = np.dtype(dict(names=[f[0] for f in fields], formats=[DT[f[2]] for f in fields],
                          offsets=[f[1] for f in fields], itemsize=step))
    return frame, fields, data.view(dtype)[: h * w]


def read_bag(path):
    con = sqlite3.connect(path)
    topics = {i: (n, t) for i, n, t in con.execute("select id, name, type from topics")}
    out, info = [], None
    for tid, ts, data in con.execute("select topic_id, timestamp, data from messages order by timestamp"):
        if topics[tid][1].endswith("PointCloud2"):
            frame, fields, p = cloud(data)
            info = (frame, [f[0] for f in fields])
            out.append(np.stack([p["x"], p["y"], p["z"]], 1).astype(np.float64))
    return out, info


def ransac_floor(p, dist=(0.7, 1.7), thr=0.02, iters=600, seed=0, rmax=None):
    rng = np.random.default_rng(seed)
    if rmax:                                             # fit on the near floor only
        p = p[np.linalg.norm(p, axis=1) < rmax]
    s = p[rng.choice(len(p), min(len(p), 150000), replace=False)]
    best = (0, None)
    for _ in range(iters):
        a, b, c = s[rng.choice(len(s), 3, replace=False)]
        n = np.cross(b - a, c - a)
        ln = np.linalg.norm(n)
        if ln < 1e-6:
            continue
        n /= ln
        d = -n @ a
        if not dist[0] < abs(d) < dist[1]:
            continue
        k = int((np.abs(s @ n + d) < thr).sum())
        if k > best[0]:
            best = (k, (n, d))
    n, d = best[1]
    for _ in range(3):                                   # least-squares refinement on the inliers
        m = np.abs(p @ n + d) < thr
        c = p[m].mean(0)
        n2 = np.linalg.svd(p[m] - c, full_matrices=False)[2][-1]
        n = n2 if n2 @ n > 0 else -n2
        d = -n @ c
    if d < 0:                                            # sensor (origin) above the plane
        n, d = -n, -d
    return n, d, float(m.mean())


def floor_frame(p, n, d, fwd, yaw_deg):
    x = fwd - (fwd @ n) * n
    x /= np.linalg.norm(x)
    y = np.cross(n, x)
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    x, y = c * x + s * y, -s * x + c * y
    return np.stack([p @ x, p @ y, p @ n + d], 1)


def hmap(q, xr, yr, cell=0.05):
    nx, ny = int(round((xr[1] - xr[0]) / cell)), int(round((yr[1] - yr[0]) / cell))
    ix, iy = ((q[:, 0] - xr[0]) / cell).astype(int), ((q[:, 1] - yr[0]) / cell).astype(int)
    m = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    flat = ix[m] * ny + iy[m]
    order = np.argsort(flat, kind="stable")
    flat, z = flat[order], q[m, 2][order]
    out, cnt = np.full(nx * ny, np.nan), np.zeros(nx * ny, int)
    u, st, c = np.unique(flat, return_index=True, return_counts=True)
    for k, s0, c0 in zip(u, st, c):
        out[k] = np.percentile(z[s0:s0 + c0], 90)      # upper surface
        cnt[k] = c0
    return out.reshape(nx, ny), cnt.reshape(nx, ny)


def profile(q, name, half=0.4, xmax=11.0, cell=0.05):
    m = np.abs(q[:, 1]) < half
    xs = np.arange(0.0, xmax, cell)
    z, c, sd = [], [], []
    for x in xs:
        v = q[m & (q[:, 0] >= x) & (q[:, 0] < x + cell), 2]
        z.append(np.median(v) if len(v) >= 5 else np.nan)
        sd.append(np.std(v) if len(v) >= 5 else np.nan)
        c.append(len(v))
    z, c, sd = np.array(z), np.array(c), np.array(sd)
    print(f"[{name}] height profile along the runway (|y| < {half} m): x [m]: median height [cm] (std [cm], points)")
    for i in range(0, len(xs), 2):
        if c[i] + c[i + 1 if i + 1 < len(xs) else i] == 0:
            continue
        print("   " + "   ".join(f"{xs[j]:5.2f}: {z[j] * 100:6.1f} ({sd[j] * 100:4.1f}, {c[j]:6d})" for j in (i, i + 1) if j < len(xs)))
    seen = xs[c >= 5]
    if len(seen):
        print(f"[{name}] runway seen from x = {seen.min():.2f} to {seen.max() + cell:.2f} m")
    mat = np.where((z > 0.025) & (z < 0.15) & (xs < 5.5))[0]
    if len(mat):
        print(f"[{name}] mat (2.5-15 cm high, x < 5.5 m): near edge {xs[mat[0]]:.2f} m, far edge {xs[mat[-1]] + cell:.2f} m, "
              f"length {xs[mat[-1]] + cell - xs[mat[0]]:.2f} m, height {np.nanmedian(z[mat]) * 100:.1f} cm")
    ob = np.where(z > 0.3)[0]
    if len(ob):
        print(f"[{name}] obstacle (> 0.3 m): front face {xs[ob[0]]:.2f} m, last cell {xs[ob[-1]] + cell:.2f} m, "
              f"top {np.nanpercentile(z[ob], 90) * 100:.1f} cm")
    return xs, z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("--yaw-lidar", type=float, default=0.0)
    ap.add_argument("--yaw-depth", type=float, default=0.0)
    ap.add_argument("--lidar-fwd", default="1,0,0")
    ap.add_argument("--out", default="")
    ap.add_argument("--floor-rmax", type=float, default=0.0, help="depth: fit the floor on points closer than this [m]")
    ap.add_argument("--vmax", type=float, default=0.7)
    a = ap.parse_args()
    res = {}

    # ---------------- LiDAR ----------------
    bag = sorted(glob.glob(os.path.join(a.rec, "lidar", "*.db3")))
    if bag:
        frames, info = read_bag(bag[0])
        p = np.concatenate(frames)
        r = np.linalg.norm(p, axis=1)
        p = p[(r > 0.4) & (r < 15.0) & np.isfinite(r)]
        n, d, share = ransac_floor(p)
        fwd = np.array([float(v) for v in a.lidar_fwd.split(",")])
        q = floor_frame(p, n, d, fwd, a.yaw_lidar)
        print(f"[lidar] {len(frames)} frames, frame '{info[0]}', fields {info[1]}, {len(p)} points; floor normal in the sensor "
              f"frame {np.round(n, 3)}, sensor {d:.3f} m above the floor, {share * 100:.0f}% of the points on the floor; "
              f"sensor x axis {np.degrees(np.arcsin(np.clip(fwd @ n / np.linalg.norm(fwd), -1, 1))):+.1f} deg above horizontal")
        res["lidar"] = (q, profile(q, "lidar"))

    # ---------------- depth ----------------
    ci = os.path.join(a.rec, "depth", "camera_info.json")
    if os.path.exists(ci):
        from PIL import Image
        info = json.load(open(ci))
        k = info["intrinsics"]
        files = sorted(glob.glob(os.path.join(a.rec, "depth", "depth_*.png")))
        st = np.stack([np.asarray(Image.open(f)).astype(np.float32) for f in files[::3]])
        st[st == 0] = np.nan
        valid = np.isfinite(st).mean(0)
        z = np.nanmedian(st, 0) * info["meters_per_depth_unit"]
        sd = np.nanstd(st, 0) * info["meters_per_depth_unit"]
        v, u = np.mgrid[0:z.shape[0], 0:z.shape[1]]
        m = np.isfinite(z) & (valid > 0.5) & (z > 0.2) & (z < 12.0)
        p = np.stack([(u[m] - k["cx"]) / k["fx"] * z[m], (v[m] - k["cy"]) / k["fy"] * z[m], z[m]], 1).astype(np.float64)
        n, d, share = ransac_floor(p, rmax=a.floor_rmax or None, thr=0.015)
        q = floor_frame(p, n, d, np.array([0.0, 0.0, 1.0]), a.yaw_depth)
        print(f"[depth] floor normal in the camera frame (x right, y down, z forward) {np.round(n, 3)}: roll about the optical axis "
              f"{np.degrees(np.arctan2(n[0], -n[1])):+.1f} deg")
        pitch = np.degrees(np.arcsin(np.clip(-n[2], -1, 1)))
        print(f"[depth] {len(files)} frames ({z.shape[1]}x{z.shape[0]}), valid pixels {m.mean() * 100:.0f}%, depth range "
              f"{np.nanpercentile(z[m], 1):.2f}-{np.nanpercentile(z[m], 99):.2f} m; camera {d:.3f} m above the floor, optical axis "
              f"{pitch:.1f} deg below horizontal, {share * 100:.0f}% of the points on the floor")
        for lo, hi in ((0.5, 1.5), (1.5, 2.5), (2.5, 3.5), (3.5, 5.0), (5.0, 8.0), (8.0, 12.0)):
            mm = m & (z >= lo) & (z < hi)
            if mm.sum() > 50:
                print(f"   depth {lo:.1f}-{hi:.1f} m: {mm.sum():6d} px, temporal std median {np.nanmedian(sd[mm]) * 100:.1f} cm")
        res["depth"] = (q, profile(q, "depth"))

    if a.out and res:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(len(res), 2, figsize=(18, 5.5 * len(res)), squeeze=False, gridspec_kw=dict(width_ratios=[1.5, 1]))
        for i, (name, (q, (xs, z))) in enumerate(res.items()):
            hm, cnt = hmap(q, (-2.0, 12.0), (-4.0, 4.0))
            hm[cnt < 2] = np.nan
            im = ax[i, 0].imshow(hm.T, origin="lower", extent=(-2, 12, -4, 4), vmin=-0.05, vmax=a.vmax, cmap="viridis", aspect="equal")
            plt.colorbar(im, ax=ax[i, 0], label="height [m]", shrink=0.8)
            ax[i, 0].set(title=f"{name}: height map (floor frame, sensor at 0,0)", xlabel="x forward [m]", ylabel="y left [m]")
            ax[i, 0].plot(0, 0, "r+", ms=14)
            ax[i, 1].plot(xs, z * 100, ".-")
            ax[i, 1].set(title=f"{name}: height along the runway (|y| < 0.4 m)", xlabel="x [m]", ylabel="height [cm]", ylim=(-10, 75))
            ax[i, 1].grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(a.out, dpi=110)
        print("->", a.out)


if __name__ == "__main__":
    main()
