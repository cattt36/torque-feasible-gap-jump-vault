import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8-sig"))
for i in (0, 1, 2, 3, 11, 12, 13):
    s = d["segments"][i]; hm = s["Human_Metrics"]
    print(s["segment_id"], s["gait_phase"], json.dumps(s["time"]))
    print("   contact_state", json.dumps(hm["contact_state"]))
    print("   step_info", json.dumps(hm["step_info"]), " obstacle_relation", json.dumps(hm["obstacle_relation"]))
print(json.dumps(d["subject_model"]), json.dumps(d["joint_mapping"])[:80])
