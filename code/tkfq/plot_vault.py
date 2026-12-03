"""Side (x-z) and front (y-z) views of the reference around the vault, with the obstacle."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _s1 import s1
from build_ref_tkfq import Geoms, obstacle_profile

root, size, key, out = sys.argv[1:5]
step = int(sys.argv[5]) if len(sys.argv) > 5 else 6
r = s1.load_robot(); geoms = Geoms(r)
d = np.load(os.path.join(root, size, f"{key}_Dynamics.npz"))
rep = json.load(open(os.path.join(root, size, f"{key}_report.json")))
ob = rep["obstacle"]; Q = d["qpos"]; clr = d["obstacle_clearance_m"]; hand = d["hand_contact"]; fc = d["foot_contact"]
near = np.where(np.abs(Q[:, 0] - ob["x"]) < 0.9)[0]
frames = list(range(near[0], near[-1] + 1, step))
n = len(frames); cols = 8; rows = int(np.ceil(n / cols))
fig, axes = plt.subplots(2 * rows, cols, figsize=(cols * 2.3, rows * 4.6))
axes = np.atleast_2d(axes)
bodies = ["pelvis", "left_hip_pitch_link", "left_knee_link", "left_ankle_roll_link", "right_hip_pitch_link", "right_knee_link", "right_ankle_roll_link",
          "torso_link", "left_shoulder_pitch_link", "left_elbow_link", "left_wrist_yaw_link", "right_shoulder_pitch_link", "right_elbow_link", "right_wrist_yaw_link"]
bid = {b: mujoco.mj_name2id(r.m, mujoco.mjtObj.mjOBJ_BODY, b) for b in bodies}
chains = [("pelvis", "left_hip_pitch_link", "left_knee_link", "left_ankle_roll_link"), ("pelvis", "right_hip_pitch_link", "right_knee_link", "right_ankle_roll_link"),
          ("pelvis", "torso_link"), ("torso_link", "left_shoulder_pitch_link", "left_elbow_link", "left_wrist_yaw_link"),
          ("torso_link", "right_shoulder_pitch_link", "right_elbow_link", "right_wrist_yaw_link")]
colors = ["tab:blue", "tab:red", "k", "tab:cyan", "tab:orange"]
for i, t in enumerate(frames):
    r.d.qpos[:] = Q[t]; mujoco.mj_kinematics(r.m, r.d)
    P, Rr, N = geoms.points(r.d)
    for v, (a, b) in enumerate(((0, 2), (1, 2))):
        ax = axes[2 * (i // cols) + v, i % cols]
        for ch, c in zip(chains, colors):
            xs = np.array([r.d.xpos[bid[x]] for x in ch]); ax.plot(xs[:, a], xs[:, b], "-", color=c, lw=1.5)
        for p, rr, nme in zip(P, Rr, N):
            col = "tab:red" if nme.startswith("right") else ("tab:blue" if nme.startswith("left") else "gray")
            ax.add_patch(plt.Circle((p[a], p[b]), rr, color=col, alpha=0.25, lw=0))
        if v == 0:
            for poly in obstacle_profile(ob):
                ax.add_patch(plt.Polygon(poly, closed=True, color="tab:green", alpha=0.5))
            ax.set_xlim(ob["x"] - 1.0, ob["x"] + 1.0)
            ax.set_title(f"f{t} clr {clr[t]*100:.0f}cm {'H' if hand[t] else ''}{'L' if fc[t,0] else ''}{'R' if fc[t,1] else ''}", fontsize=7)
        else:
            ax.add_patch(plt.Rectangle((ob["y"] - ob["width"] / 2, 0), ob["width"], ob["top_z"], color="tab:green", alpha=0.5))
            ax.set_xlim(ob["y"] - 1.0, ob["y"] + 1.0)
        ax.set_ylim(-0.05, 1.9); ax.set_aspect("equal"); ax.tick_params(labelsize=5)
        ax.axhline(0, color="k", lw=0.5)
for j in range(n, rows * cols):
    axes[2 * (j // cols), j % cols].axis("off"); axes[2 * (j // cols) + 1, j % cols].axis("off")
fig.suptitle(f"{key}: top rows x-z (run ->), bottom rows y-z (seen from behind, left = +y)  red = right side, blue = left side", fontsize=9)
fig.tight_layout(); fig.savefig(out, dpi=70)
print("saved", out, n)
