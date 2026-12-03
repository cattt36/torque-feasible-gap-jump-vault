"""Sim2sim chain videos of GapJumpVault on the recommended real layout (user request, same style as the
project-1 videos tools/e2e_robot_demo.py: English text only, left panel with the chain, right the robot).

  python gv_demo.py run      instruction -> instr_router (gv2) -> router r3 on the measured course -> sim2sim
                             (tkfq/sim2sim_gv.py, explicit PD, CPU MuJoCo) of the selected motion, N trials
  python gv_demo.py render   (MUJOCO_GL=egl, mesa)  -> OUT/exec_<id>.mp4, then the composed OUT/<id>.mp4

Layout (recommended real site): mat 1.15 m, start -> mat near edge 2.17 m, mat far edge -> box front face 5.40 m,
box 0.31 m thick; box 0.61 m (sets ref_siteK4{S,L}_kall) or 0.81 m (ref_siteK6R{S,L}_kall); course e0000 of the set
(placement jitter +-5 cm).  Execution condition: sensor latency U(0, 20 ms), pose lag of the course map U(20, 40 ms).
"""
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
H = "/root/gpufree-data/hnu_v2"
D = f"{H}/data/tkfq"
EXPORT = f"{H}/deploy_exports/gv/z19u_K4S"
LATENT = f"{H}/runs/latent_gv1/seed42/Z3"
OUT = os.environ.get("HNU_DEMO_OUT", f"{H}/runs/videos/gv_sim2sim_Q")
N_TRIALS = int(os.environ.get("HNU_DEMO_TRIALS", "10"))
COND = dict(latency=(0.0, 0.02), scan_lag=(0.02, 0.04))
FONT_R, FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
SETS = {0.61: ("siteK4S", "siteK4L"), 0.81: ("siteK6RS", "siteK6RL")}
DEMOS = [
    dict(id="D1", box=0.61, text="Jump over the pit, then jump over the box without using your hands."),
    dict(id="D2", box=0.61, text="Jump over the pit, then vault over the box with one hand."),
    dict(id="D3", box=0.81, text="Jump over the pit and then jump over the obstacle."),
    dict(id="D4", box=0.81, text="Cross the pit and get past the obstacle."),
    dict(id="D5", box=0.61, text="Bring me a cup of water."),
]
NAME = {"S": "jump", "L": "vault"}


def course_of(scene, clip):
    lay = json.load(open(f"{scene}/{clip}_layout.json"))
    x0 = lay["start_root"][0]
    return dict(pit=lay["pit"]["length"], h=lay["obstacle"]["top_z"], near=lay["pit"]["x_near"] - x0,
                obs=lay["obstacle"]["x"] - x0)


def run():
    from instr_router import InstrRouter
    from router3 import Router
    from sim2sim_gv import Sim
    os.makedirs(OUT, exist_ok=True)
    ir = InstrRouter(LATENT, "gv2")
    rt = Router(f"{D}/ref_aug4ku_kall/GapJumpVault", f"{D}/z_gv1/Z3", f"{D}/envelope_r3.json")
    sim = Sim(EXPORT, pd="explicit")
    for d in DEMOS:
        sS, sL = SETS[d["box"]]
        sceneS = f"{D}/ref_{sS}_kall/GapJumpVault"
        clipS = sorted(f[:-11] for f in os.listdir(sceneS) if f.endswith("_motion.npz"))[0]
        c = course_of(sceneS, clipS)
        d["course"] = {k: round(float(v), 3) for k, v in c.items()}
        q = ir.ask(d["text"])
        d["sem"] = q
        if q["cls"] == "reject":
            d.update(go=False, why="instruction not a command for this course")
            print(d["id"], "instruction rejected", q["p"])
            continue
        r = rt.route(c, {"jump": "S", "vault": "L", "either": ""}[q["cls"]])
        d["judge"] = {NAME[z]: {k: v for k, v in j.items()} for z, j in r["judge"].items()}
        if not r["strategy"]:
            d.update(go=False, why=r["why"])
            print(d["id"], "refused", r["why"])
            continue
        z = r["strategy"]
        sc = f"{D}/ref_{(sS, sL)['SL'.index(z)]}_kall/GapJumpVault"
        clip = sorted(f[:-11] for f in os.listdir(sc) if f.endswith("_motion.npz"))[0]
        assert abs(course_of(sc, clip)["obs"] - c["obs"]) < 1e-6, "S and L sets must hold the same courses"
        zt = np.load(f"{D}/z_gv1/Z3_{(sS, sL)['SL'.index(z)]}/{clip}_z.npy")
        d.update(go=True, strategy=NAME[z], overridden=bool(r["overridden"]), clip=clip, trial=r["trial"]["trial"],
                 k=round(float(r["trial"]["k"]), 2))
        rng = np.random.default_rng(int(d["id"][1:]))
        res = []
        for t in range(N_TRIALS):
            rec = sim.run(f"{sc}/{clip}_motion.npz", f"{sc}/{clip}_bridge.json", zt, hold=0.5, rng=rng, **COND)
            res.append(dict(success=bool(rec["success"]), why=rec["why"], tau_max=float(rec["tau"].max()),
                            lat_ms=rec["lag_steps"] * 20))
            if t == 0:
                np.savez_compressed(f"{OUT}/trace_{d['id']}.npz", qpos=rec["qpos"], mocap_pos=sim.data.mocap_pos.copy(),
                                    mocap_quat=sim.data.mocap_quat.copy(), frame=np.array(rec["frame"]), tau=rec["tau"],
                                    success=rec["success"], why=rec["why"], control_dt=sim.dt * sim.dec)
        d["trials"] = res
        print(d["id"], q["cls"], "->", d["strategy"], "(overridden)" if d["overridden"] else "", clip,
              f"sim2sim {sum(x['success'] for x in res)}/{len(res)}", [x["why"] for x in res if not x["success"]], flush=True)
    json.dump(dict(demos=DEMOS, export=EXPORT, cond={k: list(v) for k, v in COND.items()}),
              open(f"{OUT}/demo.json", "w"), indent=1)


def render():
    import mujoco
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype(FONT_R, 20)
    dm = json.load(open(f"{OUT}/demo.json"))
    m = mujoco.MjModel.from_binary_path(f"{EXPORT}/scene.mjb")
    m.vis.global_.offwidth, m.vis.global_.offheight = 1280, 720
    W, Hh, slow = 660, 720, float(os.environ.get("HNU_DEMO_SLOW", "1.5"))
    rnd = mujoco.Renderer(m, Hh, W)
    for d in dm["demos"]:
        if not d.get("go"):
            continue
        tr = np.load(f"{OUT}/trace_{d['id']}.npz")
        dd = mujoco.MjData(m)
        dd.mocap_pos[:], dd.mocap_quat[:] = tr["mocap_pos"], tr["mocap_quat"]
        q0 = tr["qpos"]
        cam = mujoco.MjvCamera()
        cam.type, cam.distance, cam.elevation, cam.azimuth = mujoco.mjtCamera.mjCAMERA_FREE, 5.0, -18.0, 90.0
        dt = float(tr["control_dt"])
        out = f"{OUT}/exec_{d['id']}.mp4"
        ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{Hh}",
                               "-r", "25", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", out], stdin=subprocess.PIPE)
        look = np.r_[q0[0, 0:2], 0.6]
        n = len(q0)
        step = 1.0 / (25 * slow * dt)
        res = "Success" if bool(tr["success"]) else f"Failed ({str(tr['why'])})"
        i = 0.0
        while True:
            k = min(int(round(i)), n - 1)
            dd.qpos[:] = q0[k]
            mujoco.mj_forward(m, dd)
            look = 0.9 * look + 0.1 * np.r_[dd.qpos[0], 0.0, 0.6]
            cam.lookat[:] = look
            rnd.update_scene(dd, cam)
            im = Image.fromarray(rnd.render())
            dr = ImageDraw.Draw(im)
            dr.text((14, 10), f"{d['id']}  {d['strategy']}  |  sim2sim (CPU MuJoCo)  |  {slow:g}x slower", font=font,
                    fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
            dr.text((14, 40), f"t = {k * dt:4.1f} s", font=font, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
            if k == n - 1:
                dr.text((14, 70), f"Result: {res}", font=font, fill=(120, 255, 120) if res == "Success" else (255, 110, 110),
                        stroke_width=2, stroke_fill=(0, 0, 0))
            ff.stdin.write(np.asarray(im).tobytes())
            if k == n - 1:
                for _ in range(25):
                    ff.stdin.write(np.asarray(im).tobytes())
                break
            i += step
        ff.stdin.close()
        ff.wait()
        print("->", out, res, flush=True)
    compose(dm)


def compose(dm):
    import re
    from PIL import Image, ImageDraw, ImageFont
    f = lambda s, b=False: ImageFont.truetype(FONT_B if b else FONT_R, s)  # noqa: E731
    W, Hh, PW, fps = 1280, 720, 620, 25

    def wrap(dr, text, size, width):
        line, lines = "", []
        for ch in re.findall(r"[A-Za-z0-9’'.,;:!?()-]+\s*|\s+|.", text):
            if dr.textlength(line + ch, font=f(size)) > width and line.strip():
                lines.append(line)
                line = ch.lstrip()
            else:
                line += ch
        return lines + [line]

    def panel(d, stage, final=False):
        im = Image.new("RGB", (PW, Hh), (24, 26, 32))
        dr = ImageDraw.Draw(im)
        y = 18
        dr.text((24, y), f"{d['id']}  Gap jump + obstacle  |  box {d['box']:.2f} m", font=f(18, True), fill=(150, 200, 255))
        y += 36
        dr.text((24, y), "1. Command", font=f(21, True), fill=(255, 255, 255))
        y += 32
        for ln in wrap(dr, f"“{d['text']}”", 20, PW - 60):
            dr.text((40, y), ln, font=f(20), fill=(255, 230, 150))
            y += 28
        p = d["sem"]["p"]
        dr.text((40, y), f"-> {d['sem']['cls']}   (P jump {p['jump']:.2f}, vault {p['vault']:.2f}, either {p['either']:.2f}, "
                         f"reject {p['reject']:.2f})", font=f(16), fill=(200, 200, 200))
        y += 36
        if stage < 2:
            return im
        if d["sem"]["cls"] == "reject":
            dr.text((40, y), "Refused: not a command for this course", font=f(20, True), fill=(255, 110, 110))
            return im
        c = d["course"]
        dr.text((24, y), "2. Course (one LiDAR measurement at the start)", font=f(21, True), fill=(255, 255, 255))
        y += 32
        for s in (f"pit (mat) length {c['pit']:.2f} m,  obstacle top {c['h']:.2f} m",
                  f"start -> pit {c['near']:.2f} m,  start -> obstacle {c['obs']:.2f} m"):
            dr.text((40, y), s, font=f(18), fill=(220, 220, 220))
            y += 27
        y += 12
        if stage < 3:
            return im
        dr.text((24, y), "3. Router (validated envelope + torque limits)", font=f(21, True), fill=(255, 255, 255))
        y += 32
        for z in ("jump", "vault"):
            j = d["judge"][z]
            ok = j["feasible"]
            dr.text((40, y), f"{z:5s}  {'feasible' if ok else 'not feasible'}   success {j['p_succ'] * 100:.0f} %,  "
                             f"leg torque at limit {j['p_leg'] * 100:.0f} %", font=f(17), fill=(120, 230, 120) if ok else (255, 140, 120))
            y += 26
        if d.get("go"):
            s = f"Decision: {d['strategy']}" + ("  (instruction overridden)" if d["overridden"] else "")
            dr.text((40, y + 4), s, font=f(19, True), fill=(255, 210, 90) if d["overridden"] else (120, 230, 120))
            y += 34
            dr.text((40, y), f"Motion {d['trial'].replace('GapJumpVault-', '')}, course scale k = {d['k']:.2f}", font=f(17),
                    fill=(200, 200, 200))
        else:
            dr.text((40, y + 4), "Decision: refuse", font=f(19, True), fill=(255, 110, 110))
        y += 40
        if stage < 4 or not d.get("go"):
            return im
        dr.text((24, y), "4. Execution", font=f(21, True), fill=(255, 255, 255))
        y += 32
        for s in ("Student policy (latent + height scan), CPU MuJoCo,", "joint PD in the controller, torque clipped to limits,",
                  "sensor latency 0-20 ms, map pose lag 20-40 ms"):
            dr.text((40, y), s, font=f(16), fill=(170, 170, 170))
            y += 24
        if final:
            tr = d["trials"]
            y += 8
            dr.text((40, y), f"This run: {'Success' if tr[0]['success'] else 'Failed'}   |   {sum(t['success'] for t in tr)}"
                             f" of {len(tr)} sim2sim runs succeed", font=f(19, True),
                    fill=(120, 230, 120) if tr[0]["success"] else (255, 110, 110))
            y += 30
            dr.text((40, y), f"max joint torque / limit {max(t['tau_max'] for t in tr):.2f}", font=f(17), fill=(200, 200, 200))
        return im

    dark = np.full((Hh, W - PW, 3), 12, np.uint8)
    for d in dm["demos"]:
        out = f"{OUT}/{d['id']}_{d.get('strategy', 'refuse')}_box{int(round(d['box'] * 100))}.mp4"
        ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{Hh}",
                               "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", out], stdin=subprocess.PIPE)

        def hold(st, sec, right=dark, final=False):
            fr = np.concatenate([np.array(panel(d, st, final)), right], 1).tobytes()
            for _ in range(max(1, int(round(sec * fps)))):
                ff.stdin.write(fr)

        hold(1, 2.5)
        if d["sem"]["cls"] == "reject":
            hold(2, 3.0)
        else:
            hold(2, 2.5)
            hold(3, 4.0)
            last = dark
            if d.get("go"):
                r = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", f"{OUT}/exec_{d['id']}.mp4", "-f", "rawvideo",
                                    "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
                frames = np.frombuffer(r, np.uint8).reshape(-1, Hh, W - PW, 3)
                p4 = np.array(panel(d, 4))
                for fr in frames[:-25]:
                    ff.stdin.write(np.concatenate([p4, fr], 1).tobytes())
                last = frames[-1]
            hold(4 if d.get("go") else 3, 3.0, last, final=True)
        ff.stdin.close()
        ff.wait()
        print("->", out, flush=True)
    names = [f"{d['id']}_{d.get('strategy', 'refuse')}_box{int(round(d['box'] * 100))}.mp4" for d in dm["demos"]]
    open(f"{OUT}/list.txt", "w").write("".join(f"file '{n}'\n" for n in names))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", f"{OUT}/list.txt", "-c", "copy",
                    f"{OUT}/GapJumpVault_sim2sim_all.mp4"])
    print("->", f"{OUT}/GapJumpVault_sim2sim_all.mp4")


if __name__ == "__main__":
    {"run": run, "render": render}[sys.argv[1]]()
