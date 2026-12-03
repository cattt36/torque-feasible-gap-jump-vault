"""Offline render of a reference clip in its course (decks, pit, vault obstacle): kinematic playback
of <clip>_Dynamics.npz with the parts of <clip>_bridge.json.  For checking the scene before training.

Usage: MUJOCO_GL=egl python render_ref.py <ref_dir/size> <scene_dir> <clip> <out.mp4> [--sheet out.png]
"""
import argparse
import json
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_spec  # noqa: E402

COLORS = {"deck_a": [0.55, 0.55, 0.58, 1], "deck_b": [0.55, 0.55, 0.58, 1], "block": [0.25, 0.45, 0.8, 1],
          "bar": [0.9, 0.5, 0.1, 1], "bar_base": [0.8, 0.7, 0.5, 1], "box20": [0.9, 0.5, 0.1, 1],
          "mat_0": [0.75, 0.15, 0.15, 1], "mat_1": [0.75, 0.15, 0.15, 1], "mat_2": [0.75, 0.15, 0.15, 1], "mat_3": [0.75, 0.15, 0.15, 1]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("scene")
    ap.add_argument("clip")
    ap.add_argument("out")
    ap.add_argument("--sheet", default=None)
    ap.add_argument("--every", type=int, default=2)
    args = ap.parse_args()
    meta = json.load(open(os.path.join(args.scene, f"{args.clip}_bridge.json")))
    dyn = os.path.join(args.ref, f"{args.clip}_Dynamics.npz")
    if os.path.exists(dyn):
        d = np.load(dyn)
        Q = d["qpos"].copy()
        Q[:, 2] += meta.get("deck_h", 0.0)
    else:  # make_course.py output: the scene dir holds <clip>_motion.npz (flat floor, mat instead of the pit)
        d = np.load(os.path.join(args.scene, f"{args.clip}_motion.npz"))
        Q = np.concatenate([d["body_pos_w"][:, 0], d["body_quat_w"][:, 0], d["joint_pos"]], axis=1).astype(float)
    fps = float(d["fps"])
    spec = get_spec()
    for name, p in meta["parts"].items():
        if p["center"][2] < -5:
            continue
        g = spec.worldbody.add_geom()
        g.name = f"course_{name}"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size = p["half"]
        g.pos = p["center"]
        g.rgba = COLORS.get(name, [0.5, 0.5, 0.5, 1])
    fl = spec.worldbody.add_geom()
    fl.name, fl.type, fl.size, fl.rgba = "floor", mujoco.mjtGeom.mjGEOM_PLANE, [30, 30, 0.1], [0.25, 0.27, 0.3, 1]
    light = spec.worldbody.add_light()
    light.pos, light.dir = [5, -3, 6], [0, 0.3, -1]
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 720
    m = spec.compile()
    data = mujoco.MjData(m)
    ren = mujoco.Renderer(m, 720, 1280)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    frames, sheet = [], []
    T = len(Q)
    sheet_idx = set(np.linspace(0, T - 1, 24).astype(int).tolist())
    for t in range(0, T, args.every):
        data.qpos[:] = Q[t]
        mujoco.mj_forward(m, data)
        cam.lookat[:] = [Q[t, 0] + 0.6, Q[t, 1], 0.9]
        cam.distance, cam.azimuth, cam.elevation = 5.0, 70.0, -12.0
        ren.update_scene(data, cam)
        frames.append(ren.render().copy())
    import imageio.v2 as imageio
    imageio.mimsave(args.out, frames, fps=fps / args.every, codec="libx264", quality=7)
    if args.sheet:
        from PIL import Image
        cam2 = mujoco.MjvCamera()
        cam2.type = mujoco.mjtCamera.mjCAMERA_FREE
        tiles = []
        for t in sorted(sheet_idx):
            data.qpos[:] = Q[t]
            mujoco.mj_forward(m, data)
            cam2.lookat[:] = [Q[t, 0] + 0.3, Q[t, 1], 0.8]
            cam2.distance, cam2.azimuth, cam2.elevation = 4.2, 90.0, -10.0
            ren.update_scene(data, cam2)
            tiles.append(Image.fromarray(ren.render()).resize((426, 240)))
        W = Image.new("RGB", (426 * 6, 240 * 4))
        for i, im in enumerate(tiles):
            W.paste(im, ((i % 6) * 426, (i // 6) * 240))
        W.save(args.sheet)
    print("saved", args.out, len(frames))


if __name__ == "__main__":
    main()
