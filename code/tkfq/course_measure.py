"""Course measurement from the head LiDAR of the standing robot (Livox Mid360): where the pit (mat) and the obstacle are.

  python course_measure.py <root with one folder per station> [--win 10] [--truth-mat 1.15] [--truth-gap 5.05]

`measure(points)` is the function for the robot: points of about 1 s (10 frames) in the sensor frame ->
  floor plane, course axis (normal of the obstacle's front face, or of the mat's near edge without obstacle),
  mat near / far edge, width, height; obstacle front face, top height, width, depth seen -- all in the course frame
  (origin on the floor under the sensor, x along the course, z up).
The main program runs it on recorded stations (see real_batch.py for the folder layout): all frames pooled and every
1 s window, to get bias against the tape measure and repeatability.

Edges come from the points themselves (percentiles per lateral strip, median over strips), not from grid cells, so
they are not quantised to the cell size.
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import real_scan as rs  # noqa: E402

CELL = 0.05
PCT = 3.0            # edge percentile of the mat points along the course [%]
MAT_Z = (0.025, 0.12)


def rot(q, yaw_deg):
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    return np.stack([c * q[:, 0] + s * q[:, 1], -s * q[:, 0] + c * q[:, 1], q[:, 2]], 1)


def find_box(q, bearing=18.0, rmin=1.0):
    """front face of the obstacle in a floor frame -> dict(yaw [deg], x, y, w) or None"""
    r = np.hypot(q[:, 0], q[:, 1])
    m = (q[:, 2] > 0.15) & (q[:, 2] < 0.5) & (q[:, 0] > 0.25) & (r > rmin) & (r < 10.5) & \
        (np.abs(np.degrees(np.arctan2(q[:, 1], q[:, 0]))) < bearing)
    f = q[m]
    if len(f) < 40:
        return None
    h, xe, ye = np.histogram2d(f[:, 0], f[:, 1], bins=[np.arange(0, 10.6, 0.1), np.arange(-4, 4.01, 0.1)])
    i, j = np.unravel_index(np.argmax(h), h.shape)
    c = np.array([xe[i] + 0.05, ye[j] + 0.05])
    for _ in range(4):
        k = np.hypot(f[:, 0] - c[0], f[:, 1] - c[1]) < 0.9
        if k.sum() < 30:
            return None
        c = f[k, :2].mean(0)
    g = f[k, :2]
    ax = np.linalg.svd(g - g.mean(0), full_matrices=False)[2][0]       # along the face
    nrm = np.array([-ax[1], ax[0]])
    nrm = nrm if nrm[0] > 0 else -nrm
    yaw = float(np.degrees(np.arctan2(nrm[1], nrm[0])))
    if abs(yaw) > 30:                                                  # a blob, not a face
        return None
    a = rot(np.c_[g, np.zeros(len(g))], yaw)
    x = float(np.median(a[:, 0]))
    a = a[np.abs(a[:, 0] - x) < 0.06]                                  # the face itself (side faces dropped)
    return dict(yaw=yaw, x=float(np.median(a[:, 0])), y=float((np.percentile(a[:, 1], 2) + np.percentile(a[:, 1], 98)) / 2),
                w=float(np.percentile(a[:, 1], 98) - np.percentile(a[:, 1], 2)), n=int(len(a)),
                sd=float(np.std(a[:, 0])))


def box_top(q, b):
    """top height of the obstacle: points on / above the front face inside its width"""
    m = (q[:, 0] > b["x"] - 0.08) & (q[:, 0] < b["x"] + 1.0) & (np.abs(q[:, 1] - b["y"]) < b["w"] / 2 - 0.05) & \
        (q[:, 2] > 0.25) & (q[:, 2] < 1.3)
    z, x = q[m, 2], q[m, 0]
    if len(z) < 20:
        return None
    out = dict(n=int(len(z)), p90=float(np.percentile(z, 90)), p95=float(np.percentile(z, 95)), p98=float(np.percentile(z, 98)))
    top = z > out["p95"] - 0.04                                        # points of the top surface, if it is seen
    out["n_top"] = int(top.sum())
    out["depth"] = float(np.percentile(x[top], 97) - b["x"]) if top.sum() >= 15 else None
    out["top_med"] = float(np.median(z[top]))
    return out


def edge_half(x, bw=0.025):
    """upper edge of points that fill a surface up to an edge: where the density along x (3-bin mean) falls to half
    the level of the 30 cm before it.  Does not depend on how many points there are, unlike a percentile."""
    e0 = np.percentile(x, 97)
    edges = np.arange(e0 - 0.45, e0 + 0.30 + bw, bw)
    h = np.histogram(x, edges)[0].astype(float)
    hs = np.convolve(h, np.ones(3) / 3, mode="same")
    ctr = edges[:-1] + bw / 2
    half = 0.5 * np.median(h[(ctr > e0 - 0.40) & (ctr < e0 - 0.10)])
    for i in range(int(np.searchsorted(ctr, e0 - 0.10)), len(ctr)):
        if hs[i] < half:
            a, b = hs[i - 1], hs[i]
            return float(ctr[i - 1] + (bw * (a - half) / (a - b) if a > b else 0.0))
    return float(e0)


def find_mat(q, yc, x_max, self_r=0.55, half_y=1.3):
    """the mat = largest connected patch of 5 cm cells with a median height of 2.5-12 cm; edges from the points"""
    from scipy import ndimage
    x0, x1 = -7.0, x_max
    m = (q[:, 0] > x0) & (q[:, 0] < x1) & (np.abs(q[:, 1] - yc) < half_y) & (q[:, 2] > -0.1) & (q[:, 2] < 0.3) & \
        (np.hypot(q[:, 0], q[:, 1]) > self_r)
    p = q[m]
    nx, ny = int(np.ceil((x1 - x0) / CELL)), int(np.ceil(2 * half_y / CELL))
    ix = np.clip(((p[:, 0] - x0) / CELL).astype(int), 0, nx - 1)
    iy = np.clip(((p[:, 1] - yc + half_y) / CELL).astype(int), 0, ny - 1)
    flat = ix * ny + iy
    order = np.argsort(flat, kind="stable")
    fs, zs = flat[order], p[order, 2]
    u, st, c = np.unique(fs, return_index=True, return_counts=True)
    med = np.full(nx * ny, np.nan)
    for k, s0, c0 in zip(u, st, c):
        if c0 >= 3:
            med[k] = np.median(zs[s0:s0 + c0])
    med = med.reshape(nx, ny)
    on = (med > MAT_Z[0]) & (med < MAT_Z[1])
    on = ndimage.binary_closing(on, iterations=1)
    lab, n = ndimage.label(on)
    if n == 0:
        return None
    area = ndimage.sum(on, lab, range(1, n + 1)) * CELL * CELL
    k = int(np.argmax(area)) + 1
    if area[k - 1] < 0.4:
        return None
    comp = ndimage.binary_dilation(lab == k, iterations=1)
    pm = p[comp[ix, iy] & (p[:, 2] > MAT_Z[0]) & (p[:, 2] < MAT_Z[1])]
    ylo, yhi = np.percentile(pm[:, 1], 1), np.percentile(pm[:, 1], 99)
    near, far, ys = [], [], []
    for y in np.arange(ylo + 0.15, yhi - 0.15, 0.1):
        s = pm[(pm[:, 1] >= y) & (pm[:, 1] < y + 0.1), 0]
        if len(s) >= 15:
            near.append(np.percentile(s, PCT))
            far.append(np.percentile(s, 100 - PCT))
            ys.append(y + 0.05)
    if len(near) < 4:
        return None
    near, far, ys = np.array(near), np.array(far), np.array(ys)
    skew = float(np.degrees(np.arctan(np.polyfit(ys, near, 1)[0])))    # yaw of the near edge to the course normal
    xn, xf = float(np.median(near)), float(np.median(far))
    yc_m = (ylo + yhi) / 2                                             # half-density edges of all strips, de-skewed
    c = pm[(pm[:, 1] > ylo + 0.15) & (pm[:, 1] < yhi - 0.15)]
    xd = c[:, 0] - np.polyfit(ys, near, 1)[0] * (c[:, 1] - yc_m)
    xn_p, xf_p, xn, xf = xn, xf, -edge_half(-xd), edge_half(xd)
    core = pm[(pm[:, 0] > xn + 0.1) & (pm[:, 0] < xf - 0.1)]
    return dict(near=xn, far=xf, length=xf - xn, near_p=xn_p, far_p=xf_p, near_sd=float(np.std(near)), far_sd=float(np.std(far)), skew=skew,
                y=float((ylo + yhi) / 2), w=float(yhi - ylo), h=float(np.median(core[:, 2])) if len(core) else None,
                area=float(area[k - 1]), n=int(len(pm)), strips=int(len(near)))


def measure(p, floor_rmax=None):
    """p [N, 3] points in the sensor frame -> dict (None entries where nothing was found)"""
    r = np.linalg.norm(p, axis=1)
    p = p[(r > 0.4) & (r < 15.0) & np.isfinite(r)]
    n, d, _ = rs.ransac_floor(p, rmax=floor_rmax, iters=300)
    q0 = rs.floor_frame(p, n, d, np.array([1.0, 0.0, 0.0]), 0.0)
    b = find_box(q0)
    yaw = b["yaw"] if b else 0.0
    q = rot(q0, yaw)
    out = dict(height=float(d), yaw=yaw, box=b, top=box_top(q, b) if b else None, points=int(len(p)))
    out["mat"] = find_mat(q, b["y"] if b else 0.0, (b["x"] - 0.3) if b else 10.0)
    if b and out["mat"]:
        out["gap"] = b["x"] - out["mat"]["far"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--win", type=int, default=10, help="frames per window (10 Hz)")
    ap.add_argument("--floor-rmax", type=float, default=None)
    ap.add_argument("--truth-mat", type=float, default=1.15)
    ap.add_argument("--truth-gap", type=float, default=5.05)
    a = ap.parse_args()
    f = lambda v, w=6, pr=3: f"{v:{w}.{pr}f}" if v is not None else " " * (w - 1) + "-"  # noqa: E731
    print("station   frames | all frames: sensor h  yaw   mat near   far    len   width  h[cm] skew | box face  width   top p90/p95/p98/med  depth (n_top) | gap")
    rows = {}
    for st in sorted(os.listdir(a.root)):
        recs = [r for r in glob.glob(os.path.join(a.root, st, "*")) if os.path.isdir(os.path.join(r, "lidar"))]
        if not recs:
            continue
        frames, _ = rs.read_bag(sorted(glob.glob(os.path.join(recs[0], "lidar", "*.db3")))[0])
        m = measure(np.concatenate(frames), a.floor_rmax)
        mt, b, tp = m["mat"], m["box"], m["top"]
        print(f"{st:8s} {len(frames):5d}   |            {m['height']:.3f} {m['yaw']:+5.1f}  "
              f"{f(mt and mt['near'])} {f(mt and mt['far'])} {f(mt and mt['length'])} {f(mt and mt['w'])} {f(mt and mt['h'] * 100, 5, 1)} {f(mt and mt['skew'], 5, 1)} | "
              f"{f(b and b['x'])} {f(b and b['w'])}  {f(tp and tp['p90'])}/{f(tp and tp['p95'])}/{f(tp and tp['p98'])}/{f(tp and tp['top_med'])} "
              f"{f(tp and tp['depth'])} ({tp['n_top'] if tp else 0}) | {f(m.get('gap'))}", flush=True)
        ws = [measure(np.concatenate(frames[i:i + a.win]), a.floor_rmax) for i in range(0, len(frames) - a.win + 1, a.win)]
        rows[st] = (m, ws)
    print(f"\n{a.win}-frame windows: mean (std) [m]; '-' = not found in some window")
    print("station  windows  found mat/box | mat near          far             length          | box face         top p95          top med        | gap")
    for st, (m, ws) in rows.items():
        def ms(get):
            v = [get(w) for w in ws]
            v = [x for x in v if x is not None]
            return f"{np.mean(v):6.3f} ({np.std(v):.3f})" if v else "       -       "
        nm, nb = sum(1 for w in ws if w["mat"]), sum(1 for w in ws if w["box"])
        print(f"{st:8s} {len(ws):4d}     {nm:3d}/{nb:<3d}     | {ms(lambda w: w['mat'] and w['mat']['near'])} {ms(lambda w: w['mat'] and w['mat']['far'])} "
              f"{ms(lambda w: w['mat'] and w['mat']['length'])} | {ms(lambda w: w['box'] and w['box']['x'])} {ms(lambda w: w['top'] and w['top']['p95'])} "
              f"{ms(lambda w: w['top'] and w['top']['top_med'])} | {ms(lambda w: w.get('gap'))}")
    print(f"\nagainst the tape (mat length {a.truth_mat} m, mat far edge -> box face {a.truth_gap} m, box height from the folder name c5 = 0.60 / c8 = 0.80 m):")
    print("station   mat length err [cm]   gap err [cm]   top err p95 / med [cm]     (window means)")
    for st, (m, ws) in rows.items():
        ht = 0.60 if st.startswith("c5") else 0.80
        def mean(get):
            v = [get(w) for w in ws]
            v = [x for x in v if x is not None]
            return np.mean(v) if v else None
        ln, gp = mean(lambda w: w["mat"] and w["mat"]["length"]), mean(lambda w: w.get("gap"))
        t95, tm = mean(lambda w: w["top"] and w["top"]["p95"]), mean(lambda w: w["top"] and w["top"]["top_med"])
        print(f"{st:8s}  {f(ln and (ln - a.truth_mat) * 100, 8, 1)}            {f(gp and (gp - a.truth_gap) * 100, 8, 1)}       "
              f"{f(t95 and (t95 - ht) * 100, 6, 1)} / {f(tm and (tm - ht) * 100, 6, 1)}")


if __name__ == "__main__":
    main()
