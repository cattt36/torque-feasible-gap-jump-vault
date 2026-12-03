import glob, json, os, sys
root = sys.argv[1]
for size in "LS":
    print("== size", size, " trial subj qc | pit near far len | obst x y top | takeoff_toe->obst_front  obst_back->landing_heel | start->pit | n_foot")
    for f in sorted(glob.glob(os.path.join(root, size, "*_report.json"))):
        r = json.load(open(f)); ob = r["obstacle"]; pit = r["pit"]; st = r["stances"]
        front, back = ob["x"] - ob["len_base"] / 2, ob["x"] + ob["len_base"] / 2
        before = [s for s in st if s["toe_x"] < front]; after = [s for s in st if s["heel_x"] > back]
        to = max(before, key=lambda s: s["end"]) if before else None
        ld = min(after, key=lambda s: s["start"]) if after else None
        print(f"  {r['trial'][-3:]} {r['subject']} {'ok ' if r['qc_pass'] else 'BAD'} | {pit['x_near']:6.2f} {pit['x_far']:6.2f} {pit['length']:5.2f} | {ob['x']:6.2f} {ob['y']:5.2f} {ob['top_z']:5.3f} | "
              f"{(front - to['toe_x']) if to else float('nan'):5.2f} {(ld['heel_x'] - back) if ld else float('nan'):5.2f} | {pit['x_near']:5.2f} | {len(st)} pm {r['plate_match']:.2f} off {r['annotation_offset_frames']}")
