"""Test of the odometry code of sdk2_g1_example.py in MuJoCo, no robot: fake unitree_sdk2py, the real G1.policy_loop
with a simulated plant.  Scenarios: odometry = true pose / frozen at the start / stops after 2 s."""
import json, os, sys, time, types
import numpy as np
PKG = sys.argv[1]
sys.path.insert(0, os.path.join(PKG, "code"))
subs = {}
class FakeSub:
    def __init__(self, topic, typ): self.topic = topic
    def Init(self, cb, depth): subs[self.topic] = cb
for name in ["unitree_sdk2py", "unitree_sdk2py.core", "unitree_sdk2py.core.channel", "unitree_sdk2py.idl",
             "unitree_sdk2py.idl.unitree_go", "unitree_sdk2py.idl.unitree_go.msg", "unitree_sdk2py.idl.unitree_go.msg.dds_"]:
    sys.modules[name] = types.ModuleType(name)
sys.modules["unitree_sdk2py.core.channel"].ChannelSubscriber = FakeSub
sys.modules["unitree_sdk2py.core.channel"].ChannelFactoryInitialize = lambda *a: None
sys.modules["unitree_sdk2py.idl.unitree_go.msg.dds_"].SportModeState_ = object
import mujoco
import gv_session as GS
import gv_pkg_check as PC
import sdk2_g1_example as SE
from gv_deploy_check import Plant

def msg(pos, quat):
    return types.SimpleNamespace(position=list(pos), imu_state=types.SimpleNamespace(quaternion=list(quat), rpy=[0, 0, 0]))

class SimG1(SE.G1):
    def __init__(self, P, r, odom):
        self.P, self.r, self.pose, self.odom = P, r, "ext", odom
        self.mode, self.t_end, self.k, self.xmax = "run", None, 0, 0.0
    def state(self, take_dv=True, ext=True):
        P, d = self.P, self.P.d
        if self.k > 0:
            for _ in range(P.dec):
                P.tau = self.r.torque(d.qpos[P.qadr], d.qvel[P.vadr])
                d.ctrl[:] = P.tau[P.act_j]
                mujoco.mj_step(P.M, d)
                P.imu.add(d.qpos[3:7], d.sensordata[P.acc], P.dt)
        if self.k == 0:
            self.p0, self.q0_ = d.qpos[0:3].copy(), d.qpos[3:7].copy()
        self.k += 1
        self.xmax = max(self.xmax, float(d.qpos[0]))
        if self.odom == "frozen":
            SE.ODOM.on_msg(msg(self.p0, self.q0_))
        elif self.odom == "true" or (self.odom == "stale" and self.k < 100):
            SE.ODOM.on_msg(msg(d.qpos[0:3], d.qpos[3:7]))
        s = P.state()
        if ext:
            s.ext_pos, s.ext_yaw = SE.get_ext_pose()
        return s

P = Plant(os.path.join(PKG, "models", "z29f"))
rng = np.random.default_rng(1)
SE.ODOM = SE.UnitreeOdom()
print("subscribed:", list(subs))
for cid, h, pref, odom in [("C1", 0.61, "jump", "true"), ("C1", 0.61, "jump", "true"), ("C3", 0.81, "vault", "true"),
                           ("C3", 0.81, "vault", "true"), ("C1", 0.61, "jump", "frozen"), ("C3", 0.81, "vault", "frozen"),
                           ("C1", 0.61, "jump", "stale")]:
    S = PC.SITE
    c = dict(pit=S["pit"], h=h, near=S["near"], obs=S["near"] + S["pit"] + S["gap"] + GS.THICK / 2)
    args = types.SimpleNamespace(site="", bag="", frames=0, course=f"{c['pit']},{c['h']},{c['near']},{c['obs']}",
                                 y_box=S["y_box"], yaw_deg=0.0, pref=pref, strict=False, out=f"/tmp/odt_{cid}.json")
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        GS.plan(args)
    p = json.load(open(args.out))
    r = GS.Runner(os.path.join(PKG, "models", "z29f"), p, pose_source="ext")
    cm = json.loads(json.dumps(p["course_map"]))
    j = rng.uniform(-1, 1, 3) * 0.05
    cm["boxes"][0]["center"][0] += j[0]; cm["boxes"][1]["center"][0] += j[1]; cm["boxes"][1]["center"][1] += j[2]
    d = P.d
    mujoco.mj_resetData(P.M, d); PC.place(P, cm)
    d.qpos[0:3], d.qpos[3:7] = [0.0, 0.0, 0.8], [1, 0, 0, 0]; d.qpos[P.qadr] = r.q0; mujoco.mj_forward(P.M, d)
    foot = min(d.xpos[b][2] for b in range(P.M.nbody) if "ankle_roll" in (mujoco.mj_id2name(P.M, mujoco.mjtObj.mjOBJ_BODY, b) or ""))
    d.qpos[2] -= foot - 0.035; mujoco.mj_forward(P.M, d); P.imu.take(); P.tau[:] = 0
    g = SimG1(P, r, odom)
    r.start(g.state())
    t0 = time.time()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        g.policy_loop(f"/tmp/odt_{cid}_{odom}.npz")
    L = r.pol.log
    pe, pg = np.array(L["pose"]), np.array(L.get("pose_gv", [[0, 0, 0, 0]]))
    face = min(b["center"][0] - b["half"][0] for b in p["course_map"]["boxes"] if not b["mat"])
    n = min(len(pe), len(pg)); m = pe[:n, 0] < face - 0.3
    dxy = np.hypot(*(pg[:n, :2] - pe[:n, :2]).T)
    fall = d.qpos[2] < 0.35 or SE.np.linalg.norm(d.qpos[3:7]) and PC.rot(d.qpos[3:7])[2, 2] < 0.5
    print(f"{cid} {pref:5s} odom={odom:6s}: steps {g.k}, mode {g.mode}, true x max {g.xmax:.2f} m (mat near {S['near']:.2f}, "
          f"box face {face:.2f}), final x {d.qpos[0]:.2f} z {d.qpos[2]:.2f}, max |gv-ext| before face {dxy[m].max() if m.any() else float('nan'):.3f} m, "
          f"msgs: {buf.getvalue().strip().replace(chr(10), ' / ')}  ({time.time() - t0:.0f} s)", flush=True)
