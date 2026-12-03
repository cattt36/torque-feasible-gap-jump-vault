import sys, os, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import real_scan as rs, course_measure as cm
root = sys.argv[1]
for st in sys.argv[2:]:
    rec = [r for r in glob.glob(os.path.join(root, st, "*")) if os.path.isdir(os.path.join(r, "lidar"))][0]
    frames, _ = rs.read_bag(sorted(glob.glob(os.path.join(rec, "lidar", "*.db3")))[0])
    for name, fr in (("all", frames), ("win0", frames[:10])):
        p = np.concatenate(fr)
        r = np.linalg.norm(p, axis=1); p = p[(r > 0.4) & (r < 15)]
        n, d, _ = rs.ransac_floor(p, iters=300)
        q0 = rs.floor_frame(p, n, d, np.array([1.0, 0, 0]), 0.0)
        b = cm.find_box(q0); q = cm.rot(q0, b["yaw"])
        c = np.abs(q[:, 1] - b["y"]) < 0.5
        xs = np.arange(1.9, 4.2, 0.05)
        hm = np.histogram(q[c & (q[:, 2] > 0.025) & (q[:, 2] < 0.12), 0], xs)[0]
        hf = np.histogram(q[c & (q[:, 2] > -0.03) & (q[:, 2] <= 0.025), 0], xs)[0]
        print(f"{st} {name}: x bin start / mat-height points / floor points (|y - yc| < 0.5)")
        print(" ".join(f"{x:.2f}:{a}/{f}" for x, a, f in zip(xs, hm, hf)))
        m = (np.abs(q[:, 0] - b["x"]) < 0.08) & (np.abs(q[:, 1] - b["y"]) < b["w"] / 2 - 0.05)
        zs = np.arange(0.0, 1.0, 0.02)
        print("  box face z-hist (2 cm):", " ".join(f"{z:.2f}:{k}" for z, k in zip(zs, np.histogram(q[m, 2], zs)[0])))
        m2 = (q[:, 0] > b["x"] + 0.08) & (q[:, 0] < b["x"] + 1.0) & (np.abs(q[:, 1] - b["y"]) < b["w"] / 2 - 0.05) & (q[:, 2] > 0.3)
        print("  behind-face points:", int(m2.sum()), "z pct 10/50/90:", np.round(np.percentile(q[m2, 2], [10, 50, 90]), 3) if m2.sum() > 5 else "-")
