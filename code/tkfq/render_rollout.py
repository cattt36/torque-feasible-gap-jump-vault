"""Offline render of teacher rollouts (eval_gapvault.py --save-rollouts) in their course: the simulated robot
states are played back in the scene of <clip>_bridge.json (mat = no-step zone, cuboid obstacle).

Use an evaluation with the exact standing start (no start offset): the scene is placed from the first frame.

Usage: MUJOCO_GL=egl python render_rollout.py <eval_dir> <scene_dir> <out.mp4> --clips Large_001,Small_004 [--label text]
"""
import argparse
import json
import os

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_spec

from render_ref import COLORS

BW = 327.0


def model_for(scene, clip):
    meta = json.load(open(os.path.join(scene, f"{clip}_bridge.json")))
    spec = get_spec()
    for name, p in meta["parts"].items():
        if p["center"][2] < -5:
            continue
        g = spec.worldbody.add_geom()
        g.name, g.type, g.size, g.pos = f"course_{name}", mujoco.mjtGeom.mjGEOM_BOX, p["half"], p["center"]
        g.rgba = COLORS.get(name, [0.5, 0.5, 0.5, 1])
    fl = spec.worldbody.add_geom()
    fl.name, fl.type, fl.size, fl.rgba = "floor", mujoco.mjtGeom.mjGEOM_PLANE, [30, 30, 0.1], [0.25, 0.27, 0.3, 1]
    light = spec.worldbody.add_light()
    light.pos, light.dir = [5, -3, 6], [0, 0.3, -1]
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 720
    return spec.compile()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("eval_dir")
    ap.add_argument("scene")
    ap.add_argument("out")
    ap.add_argument("--clips", required=True, help="comma separated clip suffixes, e.g. Large_001,Small_004")
    ap.add_argument("--label", default="teacher")
    ap.add_argument("--every", type=int, default=2)
    args = ap.parse_args()
    font, small = ImageFont.load_default(size=26), ImageFont.load_default(size=20)
    frames = []
    for cs in args.clips.split(","):
        clip = f"GapJumpVault-{cs}"
        z = np.load(os.path.join(args.eval_dir, f"rollout_{clip}.npz"), allow_pickle=True)
        ref = np.load(os.path.join(args.scene, f"{clip}_motion.npz"))["body_pos_w"][:, 0]
        lay = json.load(open(os.path.join(args.scene, f"{clip}_layout.json")))
        ok = np.where(z["success"])[0]
        e = int(ok[0]) if len(ok) else 0
        fr = np.clip(z["frame"][:, e].astype(int), 0, len(ref) - 1)
        org = z["root_pos"][0, e] - ref[fr[0]]
        v = z["valid"][:, e].copy()
        back = np.zeros_like(v)
        back[1:] = z["frame"][1:, e] < z["frame"][:-1, e]   # the env reset itself at the end of the clip
        v &= ~(np.cumsum(back) > 0)
        T = int(v.sum()) - 1   # tau_ratio / forces are taken after the step: the last one already belongs to the reset robot
        Q = np.concatenate([z["root_pos"][:T, e] - org, z["root_quat"][:T, e], z["joint_pos"][:T, e]], axis=1).astype(float)
        hand, tau = z["obst_hand_force"][:T, e] / BW, z["tau_ratio"][:T, e]
        m = model_for(args.scene, clip)
        data = mujoco.MjData(m)
        ren = mujoco.Renderer(m, 720, 1280)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        head = f"{cs.replace('_', ' ')}:  mat {lay['pit']['length']:.2f} m,  obstacle top {lay['obstacle']['top_z']:.2f} m"
        hp = 0.0
        for t in range(0, T, args.every):
            data.qpos[:] = Q[t]
            mujoco.mj_forward(m, data)
            cam.lookat[:] = [Q[t, 0] + 0.6, Q[t, 1], 0.9]
            cam.distance, cam.azimuth, cam.elevation = 5.0, 70.0, -12.0
            ren.update_scene(data, cam)
            img = Image.fromarray(ren.render())
            d = ImageDraw.Draw(img)
            hp = max(hp, float(hand[max(t - args.every + 1, 0):t + 1].max()))
            d.text((20, 14), f"{args.label}  |  simulation, policy rollout", fill=(255, 255, 255), font=font)
            d.text((20, 50), head, fill=(255, 255, 255), font=small)
            d.text((20, 78), f"t = {t / 50:5.2f} s    largest torque / limit = {float(tau[max(t - args.every + 1, 0):t + 1].max()):.2f}"
                             f"    hand force peak so far = {hp:.2f} BW", fill=(255, 255, 255), font=small)
            frames.append(np.asarray(img))
        frames += [frames[-1]] * 25
        ren.close()
        print(clip, "env", e, "success", bool(z["success"][e]), "steps", T, "hand peak %.2f BW" % hand.max(), "tau max %.2f" % tau[:max(T - 2, 1)].max())
    import imageio.v2 as imageio
    imageio.mimsave(args.out, frames, fps=50 / args.every, codec="libx264", quality=7)
    print("saved", args.out, len(frames))


if __name__ == "__main__":
    main()
