"""Export a GapJumpVault student for sim2sim / deployment.  Runs on the CPU (MuJoCo-Warp on device "cpu"),
so no GPU is needed.

  HNU_GAPVAULT_ROOT=<scene root> python export_gv.py --student <student_N.pt> --latent-dir <z dir> --out <dir>
                                                     [--envs 2] [--hold 0.5] [--trace-steps 650]

Start as on the robot: standing still in the frame-0 pose of the clip, reference clock held for --hold s.
Writes to <dir>:
  policy_meta.json  observation layout (term, size, history), joint order, default pose, action scale / offset, PD gains,
                    effort limits, control / physics step, scan grid, course parts with their half sizes, mocap index of
                    every part, z offsets, student checkpoint (the network is rebuilt from it with torch)
  policy.onnx       the student network (normaliser included) for the robot runtime tkfq/gv_deploy.py
  scene.mjb         the compiled single-env scene (G1 + course parts as mocap bodies)
  trace.npz         one nominal rollout per env in the training simulator: MuJoCo state, sensors, mocap poses, student
                    observation and action, clip frame and hold flag per control step -> parity check of sim2sim_gv.py
"""
import argparse
import json
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--student", required=True)
ap.add_argument("--latent-dir", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--envs", type=int, default=2)
ap.add_argument("--hold", type=float, default=0.5)
ap.add_argument("--trace-steps", type=int, default=650)
a = ap.parse_args()

import torch  # noqa: E402

ck = torch.load(a.student, map_location="cpu", weights_only=False)
if ck.get("scan"):
    os.environ["HNU_SCAN"] = ck["scan"]
sd = torch.load(ck["teacher"], map_location="cpu", weights_only=False)["actor_state_dict"]
os.environ["HNU_GV_GEOM"] = "1" if sd["mlp.0.weight"].shape[1] == 189 else "0"
os.environ.update(HNU_START_FRAC="1.0", HNU_REST_FRAC="1", HNU_HOLD=f"{a.hold},{a.hold}", HNU_HOLD_P="1",
                  HNU_REST_XY="0", HNU_REST_YAW="0", HNU_EP_LEN=os.environ.get("HNU_EP_LEN", "12"))
for k in ("HNU_SCAN_ERR", "HNU_SCAN_LAG", "HNU_SCAN_INFL"):
    os.environ.pop(k, None)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import hnu_tasks  # noqa: F401,E402
from distill_train import student_from_ckpt  # noqa: E402
from hnu_tasks import gapvault_distill as gd  # noqa: E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402


def to_np(v):
    t = v if isinstance(v, torch.Tensor) else torch.as_tensor(v)
    return np.array(t.detach().float().cpu().numpy(), copy=True)   # copy: the simulator views share memory


def tl(v):
    return v.detach().cpu().tolist() if isinstance(v, torch.Tensor) else v


def main():
    os.makedirs(a.out, exist_ok=True)
    group = ck["obs_group"]
    cfg = gd.hnu_gapvault_distill_env_cfg(play=True, hist=ck.get("hist", 5), latent_dir=a.latent_dir,
                                         z_offsets=tuple(ck.get("z_offsets", (0, 10, 25, 40))))
    cfg.commands["motion"].start_clip_mode = "env_mod"
    cfg.scene.num_envs = a.envs
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    obs, _ = env.reset()
    robot = env.scene["robot"]
    act = env.action_manager.get_term("joint_pos")
    st = student_from_ckpt(ck, env.action_manager.total_action_dim, "cpu")
    om = env.observation_manager
    terms = om.active_terms[group]
    dims = [int(np.prod(d)) for d in om.group_obs_term_dim[group]]
    tcfg = {n: om.get_term_cfg(group, n) for n in terms}
    layout = [dict(name=n, dim=d // max(tcfg[n].history_length, 1), history=int(tcfg[n].history_length), total=d)
              for n, d in zip(terms, dims)]
    assert sum(dims) == int(ck["obs_dim"]), (sum(dims), ck["obs_dim"])
    m = env.sim.mj_model
    jn = list(robot.joint_names)
    kp, kd, eff = {}, {}, {}
    for i in range(m.nu):
        j = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(m.actuator_trnid[i, 0])).split("/")[-1]
        kp[j], kd[j] = float(m.actuator_gainprm[i, 0]), float(-m.actuator_biasprm[i, 2])
        eff[j] = float(m.actuator_forcerange[i, 1])
    cmd = env.command_manager.get_term("motion")
    scan = gd._scan_setup(env, cmd)
    mocap = {}
    for b in range(m.nbody):
        if m.body_mocapid[b] >= 0:
            mocap[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)] = int(m.body_mocapid[b])
    files = sorted(os.path.join(cfg.commands["motion"].motion_file, f) for f in os.listdir(cfg.commands["motion"].motion_file)
                   if f.endswith("_motion.npz"))
    clips = [os.path.basename(f).replace("_motion.npz", "") for f in files]
    meta = dict(
        student=os.path.abspath(a.student), obs_group=group, latent_dir=a.latent_dir, it=ck.get("it"),
        obs_dim=int(ck["obs_dim"]), act_dim=int(env.action_manager.total_action_dim), obs_layout=layout,
        z_offsets=list(ck.get("z_offsets", (0, 10, 25, 40))), hist=ck.get("hist", 5),
        joint_names=jn, body_names=list(robot.body_names),
        default_joint_pos=tl(robot.data.default_joint_pos[0]),
        action_scale=tl(act._scale[0]), action_offset=tl(act._offset[0]),
        kp=[kp[j] for j in jn], kd=[kd[j] for j in jn], effort_limit=[eff[j] for j in jn],
        actuator_joint=[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(m.actuator_trnid[i, 0])).split("/")[-1]
                        for i in range(m.nu)],
        sim=dict(timestep=float(m.opt.timestep), decimation=int(cfg.decimation), control_dt=float(env.step_dt)),
        scan=dict(x=gd.SCAN_X.tolist(), y=gd.SCAN_Y.tolist(), clamp=[-1.5, 1.0], parts=list(cmd.bridge_parts),
                  half=tl(scan["half"]), is_mat=tl(scan["is_mat"])),
        mocap=mocap, heading_bias_deg=0.0, hold_s=a.hold,
        noise_in_training={n: tl([tcfg[n].noise.n_min, tcfg[n].noise.n_max]) for n in terms
                           if getattr(tcfg[n], "noise", None) is not None},
        motion_dir=cfg.commands["motion"].motion_file, trace_clips=[clips[i % len(clips)] for i in range(a.envs)],
    )
    json.dump(meta, open(os.path.join(a.out, "policy_meta.json"), "w"), indent=1)
    mujoco.mj_saveModel(m, os.path.join(a.out, "scene.mjb"), None)
    # ONNX for the robot runtime (gv_deploy.py, numpy + onnxruntime): obs [N, obs_dim] -> actions [N, act_dim]
    dummy = torch.zeros(1, int(ck["obs_dim"]))
    torch.onnx.export(st, (dummy,), os.path.join(a.out, "policy.onnx"), input_names=["obs"], output_names=["actions"],
                      dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}}, opset_version=17, dynamo=False)
    rec = {k: [] for k in ("qpos", "qvel", "mocap_pos", "mocap_quat", "sensordata", "obs", "action", "frame", "hold",
                           "done", "ctrl")}
    d = env.sim.data
    with torch.inference_mode():
        for _ in range(a.trace_steps):
            o = env.obs_buf[group].float() if hasattr(env, "obs_buf") else obs[group].float()
            ac = st(o)
            for k, v in (("qpos", d.qpos), ("qvel", d.qvel), ("mocap_pos", d.mocap_pos), ("mocap_quat", d.mocap_quat),
                         ("sensordata", d.sensordata), ("obs", o), ("action", ac)):
                rec[k].append(to_np(v))
            rec["frame"].append(to_np(cmd.time_steps - cmd.motion.clip_start[cmd.clip_id]))
            rec["hold"].append(to_np(getattr(cmd, "hold", torch.zeros(a.envs))))
            obs, _, term, trunc, _ = env.step(ac)
            rec["ctrl"].append(to_np(d.ctrl))
            rec["done"].append(to_np(term | trunc))
    np.savez_compressed(os.path.join(a.out, "trace.npz"), env_origins=to_np(env.scene.env_origins),
                        clip_id=to_np(cmd.clip_id), **{k: np.stack(v) for k, v in rec.items()})
    dn = np.stack(rec["done"])
    print("exported", a.out, "obs_dim", ck["obs_dim"], "layout", [(t["name"], t["dim"], t["history"]) for t in layout])
    print("trace clips", meta["trace_clips"], "first done step per env", [int(np.argmax(dn[:, e])) if dn[:, e].any() else -1 for e in range(a.envs)])


if __name__ == "__main__":
    main()
