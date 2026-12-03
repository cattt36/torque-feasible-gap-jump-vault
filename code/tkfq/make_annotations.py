"""Annotation JSON of the gap-jump + vault task (sizes L and S), in the format of the current
LLM_annotation files of CT / 3PR / 5PR, restricted to the parts that help skill learning:

  Human_Metrics            contact_state, step_info, obstacle_relation, kinematics
                           (no `dynamics`, no `human_semantics`: both gave no gain, see paper Sec. 8.1)
  Retargeted_Robot_Metrics as stage4_annotations/regen_robot_metrics.py (stage-1 reference based),
                           plus `obstacle_relation` of the robot-scale layout, `robot_semantics` rules_v1,
                           `execution` once expert rollouts exist (--rollouts)

Segments follow the force-plate phases: prepared (run-up) | take-off stance / flight pairs |
vault flight | landing.  Times are on the force-plate clock of the take, as in the other tasks.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _s1 import s1  # noqa: E402,F401  (stubs quadprog, puts stage1_reference on the path)
sys.path.insert(0, os.path.join(HERE, "..", "stage4_annotations"))
import regen_robot_metrics as rg  # noqa: E402
from common import H, SRC, list_trials, load_supp  # noqa: E402
from build_ref_tkfq import NOMINAL, read_phase, read_rigid_bodies  # noqa: E402

TASK = dict(
    task_name_en="Gap jump to vault",
    task_id="GapJumpVault",
    task_family=["obstacle_negotiation", "gap_jumping", "vaulting", "consecutive_obstacle_negotiation",
                 "dynamic_whole_body_motion"],
)
GOAL = {
    "L": "Leap across the pit without touching it, keep the momentum through the run-up, clear the block with a "
         "one-hand speed vault and land on both feet.",
    "S": "Leap across the pit without touching it, keep the momentum through the run-up, clear the hurdle with a "
         "running jump without hand support and land on both feet.",
}
VARIANT = {"L": "large (GapJumpVault-Large): 2.0 m pit, 1.0 m vaulting block, one-hand speed vault",
           "S": "small (GapJumpVault-Small): 1.5 m pit, 0.5 m hurdle, running jump without hands"}
CLEAR_TOL = 0.02  # m, tolerance of the capsule clearance check when labelling the vault as collision-free
UNITS = {"length": "m", "time": "s", "angle": "deg", "force": "N", "moment": "Nm", "power": "W"}
JOINT_MAPPING = {"trunk_joint": "waist_pitch_joint", "side_joints": {
    "L": {"hip": "left_hip_pitch_joint", "knee": "left_knee_joint", "ankle": "left_ankle_pitch_joint"},
    "R": {"hip": "right_hip_pitch_joint", "knee": "right_knee_joint", "ankle": "right_ankle_pitch_joint"}}}


def rnd(x, n=6):
    return None if x is None else round(float(x), n)


class Trial(rg.Trial):
    """Stage-1 trial whose phase clock differs from the file clock by a per-trial offset."""

    def __init__(self, r, ref_dir, name, off_file):
        super().__init__(r, ref_dir, name)
        self.off = int(off_file)
        d = np.load(os.path.join(ref_dir, f"{name}_Dynamics.npz"))
        self.clear = d["obstacle_clearance_m"]
        self.hand = d["hand_contact"]
        self.hand_f = d["hand_force_world"]

    def idx(self, t_src):
        return int(round(t_src * self.fps)) + self.off - self.crop0

    def time(self, i):
        return (np.asarray(i) + self.crop0 - self.off) / self.fps


def rom_h(x, t):
    if len(x) < 2:
        return None
    i, j = int(np.argmin(x)), int(np.argmax(x))
    return dict(ROM=rnd(x[j] - x[i], 3), min_time_s=rnd(t[i], 5), max_time_s=rnd(t[j], 5))


def human_kinematics(hk, key, a, b, t0, fps, side):
    """ROM block of a support segment.  a, b: BVH frame range; side: support side ('L' | 'R')."""
    n = len(hk[f"{key}/trunk_flexion"])
    a, b = max(a, 0), min(b, n)
    if b - a < 3:
        return {}
    t = t0 + (np.arange(a, b) - a) / fps
    sw = "R" if side == "L" else "L"
    g = lambda nme: hk[f"{key}/{nme}"][a:b]
    out = {"trunk_flexion_deg": rom_h(g("trunk_flexion"), t)}
    for role, s in (("support", side), ("swing", sw)):
        out[f"{role}_knee_flexion_deg"] = rom_h(g(f"knee_flexion_{s}"), t)
        out[f"{role}_ankle_dorsiflexion_deg"] = rom_h(g(f"ankle_dorsi_{s}"), t)
        out[f"{role}_hip_flexion_deg"] = rom_h(g(f"hip_flexion_{s}"), t)
    out["pelvis_tilt_deg"] = rom_h(g("pelvis_tilt"), t)
    order = ["trunk_flexion_deg", "support_knee_flexion_deg", "support_ankle_dorsiflexion_deg", "support_hip_flexion_deg",
             "pelvis_tilt_deg", "swing_knee_flexion_deg", "swing_ankle_dorsiflexion_deg", "swing_hip_flexion_deg"]
    return {k: out[k] for k in order if out[k] is not None}


def fwd(p_mm):
    return -p_mm[2] / 1000.0  # the subject runs towards -Z


def build_doc(r, ti, rep, lay, supp, rbs, hk, ref_dir, rollouts, data_code):
    size, key = ti["size"], ti["key"]
    nom = NOMINAL[size]
    steps, landing = read_phase(size, ti["num"])
    tr = Trial(r, ref_dir, key, rep["phase_to_file_offset_frames"])
    fps = tr.fps
    sv = supp[key]
    ob_h = rbs.get(key)
    ob_ok = ob_h is not None and (size == "L" or ob_h["name"].startswith("Rigid"))
    ob_fwd = fwd(ob_h["p_mm"]) if ob_ok else None

    # ---- environment
    pit, ob = lay["pit"], lay["obstacle"]
    env = {"obstacles": [
        {"type": "line_marked_pit", "geometry_source": "two tape lines at the facing edges of the take-off and landing force plates (positions from the plate centres); length = user value",
         "derived_geometry": {"length_m": nom["pit_len"]},
         "robot_scale": {"x_near_m": pit["x_near"], "x_far_m": pit["x_far"], "length_m": pit["length"],
                         "nominal_length_m": pit["nominal_length"], "near_edge_shift_m": pit.get("near_edge_shift"), "far_edge_shift_m": pit.get("far_edge_shift"), "depth_m": pit["depth"]}},
        {"type": "vault_block" if size == "L" else "hurdle_bar",
         "geometry_source": "rigid_body + hand marker on the top" if size == "L" else "rigid_body",
         "rigid_body": {"center_m": [rnd(v / 1000, 3) for v in ob_h["p_mm"]] if ob_ok else None,
                        "rotation_quat_xyzw": [0, 0, 0, 1]},
         "derived_geometry": {"height_m": nom["top_h"], "length_m": nom["len_top"], "width_m": nom["width"]},
         "robot_scale": {k + ("_m" if k != "kind" else ""): v for k, v in ob.items() if k != "kind"}},
    ], "layout_frame": lay["frame"], "human_to_robot_scale": lay["human_to_robot_scale"]}
    if size == "L" and sv["hand"] is not None:
        env["obstacles"][1]["boundary_markers_m"] = {"top_upper": [rnd(v / 1000, 3) for v in sv["hand"]["p_mm"]]}

    # ---- segments on the phase clock
    crop_t0 = float(tr.time(0))
    crop_t1 = float(tr.time(tr.T - 1))
    segs = []

    def add(phase, t0, t1, hm):
        sid = f"P{len(segs) + 1:02d}"
        segs.append(dict(segment_id=sid, gait_phase=phase,
                         time=dict(start_s=rnd(t0, 3), end_s=rnd(t1, 3), duration_s=rnd(t1 - t0, 3),
                                   start_frame=int(round(t0 * 1000)), end_frame=int(round(t1 * 1000))),
                         Human_Metrics=hm))

    def bvh_idx(t):
        return int(round(t * fps)) + tr.off

    ev = sv["steps"] + ([sv["takeoff"]] if size == "S" else [])
    ev_fwd = [fwd(e["p_mm"]) if np.isfinite(e["p_mm"]).all() else None for e in ev]
    land_fwd = fwd(sv["landing"]["p_mm"])
    first = "LR"[steps[0][0]]
    add("prepared", max(crop_t0, 0.0), steps[0][1],
        dict(contact_state=dict(phase_type="run_up", incoming_event="run_up", outgoing_event=f"{first}_IC_TO",
                                support_transition=None),
             step_info={}, obstacle_relation={"pit_length_m": nom["pit_len"], "obstacle_top_height_m": nom["top_h"]},
             kinematics={}))
    count = {"L": 0, "R": 0}
    n = len(steps)
    for i, (foot, t0, t1) in enumerate(steps):
        s = "LR"[foot]
        w = "R" if s == "L" else "L"
        count[s] += 1
        side = "left" if s == "L" else "right"
        orel = {}
        if i == 0:
            orel = {"role": "pit_take_off", "pit_length_m": nom["pit_len"]}
        elif i == 1:
            orel = {"role": "pit_landing", "pit_length_m": nom["pit_len"]}
        elif i == n - 1:
            orel = {"role": "vault_take_off", "obstacle_top_height_m": nom["top_h"]}
            if ob_fwd is not None and i < len(ev_fwd) and ev_fwd[i] is not None:
                orel["takeoff_to_obstacle_distance_m"] = rnd(ob_fwd - ev_fwd[i], 4)
        add(f"{side}_foot_take_off", t0, t1,
            dict(contact_state=dict(phase_type=f"{side}_support_to_toe_off", incoming_event=f"{s}_IC_TO",
                                    outgoing_event="flight", support_transition=f"{side}_support_to_toe_off"),
                 step_info={"support_step_index": {s: count[s]}, "swing_step_index": {w: count[s]}},
                 obstacle_relation=orel,
                 kinematics=human_kinematics(hk, key, bvh_idx(t0), bvh_idx(t1), t0, fps, s)))
        last = i == n - 1
        f1 = landing[0] if last else steps[i + 1][1]
        nxt = "landing" if last else f"{'LR'[steps[i + 1][0]]}_IC_TO"
        sl = {}
        if not last and i + 1 < len(ev_fwd) and ev_fwd[i] is not None and ev_fwd[i + 1] is not None:
            d = np.linalg.norm((np.array(ev[i + 1]["p_mm"]) - np.array(ev[i]["p_mm"]))[[0, 2]]) / 1000
            sl = {"step_length_m": {"LR"[steps[i + 1][0]]: rnd(d, 6)}} if d < 4.0 else {}  # mistyped table rows
        elif last and ev_fwd[min(i, len(ev_fwd) - 1)] is not None:
            sl = {"step_length_m": {"LR": rnd(land_fwd - ev_fwd[min(i, len(ev_fwd) - 1)], 6)}}
        orel = {}
        if i == 0:
            orel = {"role": "pit_crossing", "pit_length_m": nom["pit_len"]}
            if "step_length_m" in sl:
                orel["gap_jump_length_m"] = list(sl["step_length_m"].values())[0]
        if last:
            orel = {"role": "vault", "obstacle_top_height_m": nom["top_h"], "hand_support": size == "L"}
            if ob_fwd is not None:
                if ev_fwd[min(i, len(ev_fwd) - 1)] is not None:
                    orel["takeoff_to_obstacle_distance_m"] = rnd(ob_fwd - ev_fwd[min(i, len(ev_fwd) - 1)], 4)
                orel["landing_to_obstacle_distance_m"] = rnd(land_fwd - ob_fwd, 4)
                # lowest foot point while it passes over the obstacle (lab frame, human scale)
                a, b = max(bvh_idx(t1), 0), min(bvh_idx(f1), len(hk[f"{key}/trunk_flexion"]))
                zs = []
                for nme in ("pos_toe_L", "pos_toe_R", "pos_ankle_L", "pos_ankle_R"):
                    p = hk[f"{key}/{nme}"][a:b]
                    over = np.abs(-p[:, 2] - ob_fwd) < nom["len_top"] / 2 + 0.05
                    if over.any():
                        zs.append(float(p[over, 1].min()))
                if zs:
                    orel["min_foot_height_over_obstacle_m"] = rnd(min(zs), 4)
                    orel["min_foot_clearance_m"] = rnd(min(zs) - nom["top_h"], 4)
            if size == "L" and sv["hand"] is not None:
                orel["hand_support_height_m"] = rnd(sv["hand"]["p_mm"][1] / 1000, 4)
        add("flight", t1, f1,
            dict(contact_state=dict(phase_type="flight_phase", incoming_event="flight", outgoing_event=nxt,
                                    support_transition="no_support"),
                 step_info=sl, obstacle_relation=orel, kinematics={}))
    l1 = min(landing[1], crop_t1)
    orel = {"role": "vault_landing"}
    if ob_fwd is not None:
        orel["landing_to_obstacle_distance_m"] = rnd(land_fwd - ob_fwd, 4)
    add("landing", landing[0], max(l1, landing[0] + 0.05),
        dict(contact_state=dict(phase_type="landing", incoming_event="landing", outgoing_event=None,
                                support_transition="double_support"),
             step_info={}, obstacle_relation=orel, kinematics={}))

    # ---- robot side
    rolls = []
    if rollouts:
        for p in sorted(glob.glob(os.path.join(rollouts, f"rollout_{key}*.npz"))):
            rolls.append(dict(np.load(p)))
    weight = tr.mass * rg.G
    n_ok = 0
    for seg in segs:
        ts, te = seg["time"]["start_s"], seg["time"]["end_s"]
        a, b = tr.idx(ts), tr.idx(te)
        a_c, b_c = max(a, 0), min(b, tr.T)
        align = dict(sample_rate_hz=fps, start_index=a_c, end_index=b_c, source_start_s=ts, source_end_s=te,
                     alignment_method="timestamp_plus_clock_offset_minus_crop", crop_start_frame=tr.crop0,
                     phase_to_file_offset_frames=tr.off)
        if b_c - a_c < 3:
            seg["Retargeted_Robot_Metrics"] = dict(
                npz_alignment=align, kinematics={}, obstacle_relation={}, dynamics={}, feasibility={},
                data_availability=dict(status="unavailable_outside_task_crop", start_index=a_c, end_index=b_c))
            continue
        sides = rg.support_side(tr, a_c, b_c, seg)
        roll = rg.rollout_segment_stats(rolls, tr, a_c, b_c)
        m = rg.robot_metrics(tr, a_c, b_c, sides, roll)
        role = seg["Human_Metrics"]["obstacle_relation"].get("role")
        orel = {}
        if role in ("pit_take_off", "pit_crossing", "pit_landing"):
            orel = {"pit_length_m": pit["length"], "pit_nominal_length_m": pit["nominal_length"],
                    "pit_free_gap_m": pit["free_gap"]}
        if role in ("vault_take_off", "vault", "vault_landing"):
            c = tr.clear[a_c:b_c]
            c = c[np.isfinite(c)]
            orel = {"obstacle_top_height_m": ob["top_z"], "obstacle_kind": ob["kind"]}
            if len(c):
                orel["min_clearance_m"] = rnd(c.min(), 4)
            if role == "vault":
                orel["root_lift_applied_m"] = rep["root_lift_m"]
                hs = tr.hand[a_c:b_c]
                orel["hand_support"] = bool(hs.any())
                if hs.any():
                    orel["hand_support_duration_s"] = rnd(hs.sum() / fps, 3)
                    orel["hand_force_over_weight_max"] = rnd(np.linalg.norm(tr.hand_f[a_c:b_c], axis=1).max() / weight, 3)
        avail = dict(status="complete" if (a_c == a and b_c == b) else "partial", start_index=a_c, end_index=b_c)
        rm = dict(npz_alignment=align, kinematics={k: rg.rom(v) for k, v in m["kinematics"].items() if v is not None},
                  obstacle_relation=orel, dynamics=m["dynamics"], feasibility=m["feasibility"], data_availability=avail)
        rm["execution"] = m["execution"] if "execution" in m else dict(status="pending_expert_rollouts")
        sem = rg.rule_semantics(seg, dict(m), sides, tr, a_c, b_c, TASK["task_id"])
        # task rules on the existing vocabulary: clearing the pit / the obstacle
        if role in ("pit_crossing", "vault") and "min_clearance_m" in orel or role == "pit_crossing":
            ok = (not rep["pit_violations"]) if role == "pit_crossing" else orel["min_clearance_m"] >= -CLEAR_TOL
            src = ("Retargeted_Robot_Metrics.obstacle_relation.pit_free_gap_m" if role == "pit_crossing"
                   else "Retargeted_Robot_Metrics.obstacle_relation.min_clearance_m")
            val = pit["free_gap"] if role == "pit_crossing" else orel["min_clearance_m"]
            for atom in (("collision_avoidance",) if role == "pit_crossing" else ("collision_avoidance", "torso_clearance")):
                for lst in ("skill_atoms", "unknown_atoms", "known_absent_atoms"):
                    if atom in sem[lst]:
                        sem[lst].remove(atom)
                (sem["skill_atoms"] if ok else sem["known_absent_atoms"]).append(atom)
                if ok:
                    sem["evidence"].append(dict(atom=atom, source=src, value=json.dumps(val)))
            from robot_semantic_schema import CANONICAL_ATOMS
            from robot_semantic_generation_utils import derive_control_objectives
            sem["skill_atoms"] = [x for x in CANONICAL_ATOMS if x in sem["skill_atoms"]]
            sem["known_absent_atoms"] = sorted(set(sem["known_absent_atoms"]))
            sem["robot_control_objectives"] = derive_control_objectives(sem["skill_atoms"])
        sem["provenance"] = "rules_v1 (deterministic) + gap/vault clearance rules"
        rm["robot_semantics"] = sem
        seg["Retargeted_Robot_Metrics"] = rm
        n_ok += 1

    doc = dict(
        trial_id=key,
        task=dict(task_name_en=TASK["task_name_en"], task_id=TASK["task_id"], task_family=TASK["task_family"],
                  task_goal=GOAL[size], size_variant=VARIANT[size]),
        Human_coordinate_system=dict(global_frame="lab", forward_axis="-Z", lateral_axis="+X", vertical_axis="+Y", units=UNITS),
        Robot_model=dict(name="G1", nq=36, nv=35, nu=29, mass_kg=tr.mass, source="mjlab g1.xml"),
        Robot_coordinate_system=dict(global_frame="canonical (start root at the origin, runway along +X)", forward_axis="+X",
                                     lateral_axis="+Y", vertical_axis="+Z", units=UNITS),
        joint_mapping=JOINT_MAPPING,
        environment=env,
        subject_model=dict(body_height_m=1.8, body_weight_kg=76.0, subject=ti["subject"]),
        reference_quality=dict(qc_pass=rep["qc_pass"], qc_fail=rep["qc_fail"], source_holds=rep["source_holds"],
                               plate_step_removed_m=rep["plate_step_removed_m"], root_lift_m=rep["root_lift_m"],
                               obstacle_clearance_min_m=rep["clearance_min_m"], torque_ratio_max=rep["torque_ratio_max"],
                               root_speed_max_m_s=rep["root_speed_max"], peak_grf_over_weight=rep["peak_grf_over_weight"]),
        segments=segs,
        robot_annotation_version="stage4_regen_v1+tkfq_v1",
    )
    return doc, n_ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=os.path.join(H, "data", "tkfq", "ref_v1"))
    ap.add_argument("--out", default=os.path.join(H, "data", "tkfq", "annot_v1"))
    ap.add_argument("--data-code", default=os.path.join(H, "data", "data_code"))
    ap.add_argument("--rollouts", default=None)
    ap.add_argument("--sizes", default="LS")
    args = ap.parse_args()
    sys.path.insert(0, args.data_code)
    r = s1.load_robot()
    rbs = read_rigid_bodies()
    names = {"L": "GapJumpVault-Large", "S": "GapJumpVault-Small"}
    report = []
    for size in args.sizes:
        hk = np.load(os.path.join(HERE, "data", f"human_kin_{size}.npz"))
        supp = load_supp(size)
        out_dir = os.path.join(args.out, "LLM_annotation", names[size])
        os.makedirs(out_dir, exist_ok=True)
        ref_dir = os.path.join(args.ref, size)
        for ti in list_trials(size):
            key = ti["key"]
            rp = os.path.join(ref_dir, f"{key}_report.json")
            if not os.path.exists(rp):
                report.append(dict(trial=key, status="no_reference"))
                continue
            rep = json.load(open(rp))
            lay = json.load(open(os.path.join(ref_dir, f"{key}_layout.json")))
            steps, landing = read_phase(size, ti["num"])
            if not steps or landing is None:
                report.append(dict(trial=key, status="no_force_plate_phases"))
                print(json.dumps(report[-1]), flush=True)
                continue
            try:
                doc, n_ok = build_doc(r, ti, rep, lay, supp, rbs, hk, ref_dir,
                                      os.path.join(args.rollouts, size) if args.rollouts else None, args.data_code)
            except Exception as ex:
                import traceback
                report.append(dict(trial=key, status="error", error=repr(ex), tb=traceback.format_exc()[-500:]))
                print(json.dumps(report[-1]), flush=True)
                continue
            with open(os.path.join(out_dir, key + ".json"), "w", encoding="utf-8") as fo:
                json.dump(doc, fo, indent=1, ensure_ascii=False)
            # per-trial robot metric files, as stage4 regen_robot_metrics.py writes for CT / 3PR / 5PR
            kin_json = dict(robot_model=doc["Robot_model"], segments={})
            dyn_json = dict(robot_model=doc["Robot_model"], segments={})
            for seg in doc["segments"]:
                rm = seg["Retargeted_Robot_Metrics"]
                if not rm.get("kinematics"):
                    continue
                kin_json["segments"][seg["segment_id"]] = dict(npz_alignment=rm["npz_alignment"], kinematics=rm["kinematics"],
                                                               obstacle_relation=rm["obstacle_relation"])
                dyn_json["segments"][seg["segment_id"]] = dict(dynamics=rm["dynamics"], feasibility=rm["feasibility"],
                                                               data_availability=rm["data_availability"], execution=rm.get("execution"))
            for sub, obj, suffix in (("Kinematics", kin_json, "_Kinematics.json"), ("Dynamics", dyn_json, "_Dynamics.json")):
                d2 = os.path.join(args.out, "Retargeted", sub, names[size])
                os.makedirs(d2, exist_ok=True)
                with open(os.path.join(d2, key + suffix), "w", encoding="utf-8") as fo:
                    json.dump(obj, fo, indent=1, ensure_ascii=False)
            report.append(dict(trial=key, status="ok", segments=len(doc["segments"]), segments_with_data=n_ok,
                               qc_pass=rep["qc_pass"]))
            print(json.dumps(report[-1]), flush=True)
    json.dump(report, open(os.path.join(args.out, "annotation_report.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
