"""Table of the stage-1 reports of both sizes."""
import glob, json, os, sys
import numpy as np
root = sys.argv[1]
keys = ["frames", "scale", "fit_rms_m", "plate_match", "annotation_offset_frames", "root_speed_max", "root_speed_p95", "root_lin_acc_p99", "torque_ratio_max",
        "torque_over_frames_pct", "peak_grf_over_weight", "residual_stance_p95", "residual_flight_p95", "com_height_max_m",
        "clearance_before_lift_m", "root_lift_m", "clearance_min_m", "hand_force_over_weight_max", "arm_torque_ratio_max_in_support",
        "self_collision_frames", "self_penetration_max_mm", "sole_penetration_max_mm", "soft_limit_frames_pct", "vel_ratio_max"]
for size in "LS":
    reps = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(root, size, "*_report.json")))]
    print(f"===== size {size}: {len(reps)} trials")
    for k in keys:
        v = np.array([r[k] for r in reps if r.get(k) is not None], float)
        if len(v): print(f"  {k:34s} min {v.min():8.3f}  med {np.median(v):8.3f}  max {v.max():8.3f}")
    for k in ("length", "free_gap", "nominal_length", "near_edge_shift", "far_edge_shift"):
        v = np.array([r["pit"][k] for r in reps]); print(f"  pit.{k:30s} min {v.min():8.3f}  med {np.median(v):8.3f}  max {v.max():8.3f}")
    for k in ("x", "y", "top_z"):
        v = np.array([r["obstacle"][k] for r in reps]); print(f"  obstacle.{k:25s} min {v.min():8.3f}  med {np.median(v):8.3f}  max {v.max():8.3f}")
    v = np.array([r["obstacle"]["x"] - r["pit"]["x_far"] for r in reps]); print(f"  pit far edge -> obstacle centre   min {v.min():8.3f}  med {np.median(v):8.3f}  max {v.max():8.3f}")
    hp = np.array([r["source_holds"]["held_pct_in_run"] for r in reps]); lh = np.array([r["source_holds"]["longest_hold_in_run"] for r in reps])
    print(f"  held frames in run %: med {np.median(hp):.1f} max {hp.max():.1f}; longest hold: med {np.median(lh):.0f} max {lh.max()}")
    print("  pit violations:", [(r["trial"][-3:], len(r["pit_violations"])) for r in reps if r["pit_violations"]])
    print("  fit dropped:", [(r["trial"][-3:], r["fit_dropped_events"]) for r in reps if r["fit_dropped_events"]])
    if size == "L":
        print("  no hand support:", [r["trial"][-3:] for r in reps if r["hand_support"] is None])
        d = np.array([r["hand_support"]["dur_s"] for r in reps if r["hand_support"]]); print(f"  hand support duration s: min {d.min():.2f} med {np.median(d):.2f} max {d.max():.2f}")
        c = np.array([r["hand_support"]["arm_correction_max_rad"] for r in reps if r["hand_support"]]); print(f"  arm IK correction rad: med {np.median(c):.2f} max {c.max():.2f}")
    print("  QC pass:", sum(r["qc_pass"] for r in reps), "/", len(reps), " fails:", [(r["trial"][-3:], r["qc_fail"]) for r in reps if not r["qc_pass"]])
    print("  pit table (trial: near, far, len, free):", [(r["trial"][-3:], r["pit"]["x_near"], r["pit"]["x_far"], r["pit"]["length"]) for r in reps if abs(r["pit"]["length"] - r["pit"]["nominal_length"]) > 0.08])
    print("  trial  frm  held% hold  vmax  acc99 tauR  grf  resS resF  clr0   lift  clr   selfmm  pm")
    for r in reps:
        print(f"  {r['trial'][-3:]} {r['subject']} {r['frames']:4d} {r['source_holds']['held_pct_in_run']:5.1f} {r['source_holds']['longest_hold_in_run']:3d} {r['root_speed_max']:5.2f} {r['root_lin_acc_p99']:6.1f} {r['torque_ratio_max']:5.2f} {r['peak_grf_over_weight']:5.2f} {r['residual_stance_p95']:4.2f} {r['residual_flight_p95']:4.2f} {r['clearance_before_lift_m']:6.3f} {r['root_lift_m']:5.3f} {r['clearance_min_m']:6.3f} {r['self_penetration_max_mm']:5.1f} {r['plate_match']:5.2f} {r.get('lift_geom') or ''}")
