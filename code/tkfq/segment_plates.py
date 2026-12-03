"""Force-plate phase segmentation for size S (GapJumpVault-Small), in the format of
Human metrics/Phase/GapJumpVault-Large/*_segmentation.csv, plus the obstacle rigid-body pose of
every trial of both sizes.

Input: the jointly exported mocap csv (120 Hz; plate forces in the world frame, vertical = Fy;
no force gaps in the 05-22 tasks).  Times in the output are on the csv clock (frame/120), the
frame columns are in ms like the size-L files (which were cut from the 1000 Hz force file).
"""
import csv
import glob
import os
import re
import sys

import numpy as np

FZ_ON, FZ_OFF, MIN_MS = 40.0, 20.0, 60.0


def read_joint_csv(path):
    with open(path, encoding="gbk", errors="replace") as f:
        rows = list(csv.reader(f))
    i_hdr = next(i for i, r in enumerate(rows) if r and r[0].strip() == "Frame")
    i_name = next(i for i, r in enumerate(rows) if len(r) > 1 and r[1].strip() == "Name")
    names, hdr = rows[i_name], rows[i_hdr]
    data = [r for r in rows[i_hdr + 1:] if len(r) > 10]
    T = len(data)
    time = np.array([float(r[1]) for r in data])
    # rigid body pose: Rotation X,Y,Z,W then Position X,Y,Z  (columns 2..8)
    rb = np.array([[float(x) if x not in ("", None) else np.nan for x in r[2:9]] for r in data])
    plates = {}
    for c, n in enumerate(names):
        m = re.fullmatch(r"ForcePlate(\d+)", n.strip())
        if m and hdr[c].strip() == "Fy":
            pid = int(m.group(1))
            fy = np.array([float(r[c]) if c < len(r) and r[c] not in ("", None) else np.nan for r in data])
            cop = np.array([[float(r[c + 5 + k]) if c + 5 + k < len(r) and r[c + 5 + k] not in ("", None) else np.nan
                             for k in range(3)] for r in data])
            plates[pid] = (fy, cop)
    return time, rb, plates, names[2].strip()


def contacts(time, fy):
    """Hysteresis threshold on |Fy| -> list of (t_on, t_off, peak, mean)."""
    f = np.abs(np.nan_to_num(fy))
    f = f - np.median(f[: max(20, len(f) // 20)])  # offset at rest
    out, on, s = [], False, 0
    for i, v in enumerate(f):
        if not on and v > FZ_ON:
            on, s = True, i
        elif on and v < FZ_OFF:
            on = False
            if (time[i] - time[s]) * 1000 >= MIN_MS:
                out.append((time[s], time[i], float(f[s:i].max()), float(f[s:i].mean()), s, i))
    return out


def segment(path, out_csv):
    time, rb, plates, rbname = read_joint_csv(path)
    ev = []
    for pid, (fy, cop) in plates.items():
        for t0, t1, pk, mean, s, e in contacts(time, fy):
            if pk > 400:
                ev.append(dict(plate=pid, t0=t0, t1=t1, peak=pk, mean=mean, cop=np.nanmedian(cop[s:e], 0)))
    ev.sort(key=lambda x: x["t0"])
    # run: single-foot steps in sequence; landing: last contact(s), two plates overlapping in time
    rows = []
    if not ev:
        return None, rb, rbname
    last_t0 = ev[-1]["t0"]
    land = [e for e in ev if e["t0"] > last_t0 - 0.15 and e is not None]
    land = land if len(land) <= 2 else land[-2:]
    steps = [e for e in ev if e not in land]
    # steps alternate L, R, ... starting with the left foot (Supplement table)
    ms = lambda t: int(round(t * 1000))
    # rows follow the Chinese format of the existing phase files (read by build_ref_tkfq.py): ready stance, StepN_<foot>_on_plate, flight, vault flight, both feet landed, end of motion
    rows.append(["预备静止", "-", "-", 0, ms(steps[0]["t0"]), "0.0000", f"{steps[0]['t0']:.4f}", f"{steps[0]['t0']*1000:.1f}", "0.0", "-"])
    for i, e in enumerate(steps):
        foot = "左脚" if i % 2 == 0 else "右脚"
        rows.append([f"Step{i+1}_{foot}触板{e['plate']}", e["plate"], foot, ms(e["t0"]), ms(e["t1"]), f"{e['t0']:.4f}", f"{e['t1']:.4f}",
                     f"{(e['t1']-e['t0'])*1000:.1f}", f"{e['peak']:.1f}", f"{e['mean']:.1f}"])
        nxt = steps[i + 1]["t0"] if i + 1 < len(steps) else min(x["t0"] for x in land)
        name = f"腾空{i+1}" if i + 1 < len(steps) else "翻墙腾空"
        rows.append([name, "-", "-", ms(e["t1"]), ms(nxt), f"{e['t1']:.4f}", f"{nxt:.4f}", f"{(nxt-e['t1'])*1000:.1f}", "0.0", "-"])
    l0, l1 = min(x["t0"] for x in land), max(x["t1"] for x in land)
    ids = sorted(x["plate"] for x in land)
    rows.append(["双脚落地_" + "+".join(f"板{p}" for p in ids), "&".join(map(str, ids)), "双脚", ms(l0), ms(l1), f"{l0:.4f}", f"{l1:.4f}",
                 f"{(l1-l0)*1000:.1f}", f"{max(x['peak'] for x in land):.1f}", "-"])
    rows.append(["动作结束", "-", "-", ms(l1), ms(time[-1]), f"{l1:.4f}", f"{time[-1]:.4f}", f"{(time[-1]-l1)*1000:.1f}", "0.0", "-"])
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        f.write("# 事件摘要\n")
        w = csv.writer(f)
        w.writerow(["阶段", "力板", "脚", "起始帧", "结束帧", "起始时间(s)", "结束时间(s)", "持续(ms)", "峰值Fz(N)", "avgFz(N)"])
        w.writerows(rows)
    return dict(n_steps=len(steps), plates=[e["plate"] for e in steps], land=ids,
                cop=[np.round(e["cop"], 1).tolist() for e in steps + land]), rb, rbname


def main():
    src_S, out_S, src_L, out_tab = sys.argv[1:5]
    os.makedirs(out_S, exist_ok=True)
    tab = [["trial", "size", "rigid_body", "frames", "qx", "qy", "qz", "qw", "x_mm", "y_mm", "z_mm", "pos_range_mm", "n_steps", "step_plates", "land_plates"]]
    for size, src in (("S", src_S), ("L", src_L)):
        for p in sorted(glob.glob(os.path.join(src, "*.csv"))):
            b = os.path.basename(p)
            if "ForcePlate" in b:
                continue
            m = re.search(r"_(\d{3})\.csv$", b)
            num = int(m.group(1))
            if size == "S":
                key = f"GapJumpVault-Small_{num:03d}"
                info, rb, rbname = segment(p, os.path.join(out_S, f"GapJumpVault-Small_{num:03d}_segmentation.csv"))
            else:
                key = f"GapJumpVault-Large_{num:03d}"
                _, rb, _, rbname = read_joint_csv(p)
                info = None
            med = np.nanmedian(rb, 0)
            rng = np.nanmax(rb[:, 4:7], 0) - np.nanmin(rb[:, 4:7], 0)
            tab.append([key, size, rbname, len(rb)] + [f"{v:.6f}" for v in med[:4]] + [f"{v:.2f}" for v in med[4:7]] +
                       ["/".join(f"{v:.0f}" for v in rng)] +
                       ([info["n_steps"], " ".join(map(str, info["plates"])), " ".join(map(str, info["land"]))] if info else ["", "", ""]))
            print(tab[-1], flush=True)
    with open(out_tab, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(tab)


if __name__ == "__main__":
    main()
