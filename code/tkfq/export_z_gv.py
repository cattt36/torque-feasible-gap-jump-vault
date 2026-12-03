"""Per-frame z_skill tables for the GapJumpVault course clips (all variants) from a latent model trained with
tkfq/latent_train.sh.

  python export_z_gv.py --latent-root <runs/latent_gv1/seed42> --profile Z3 --out <z table dir> <scene dir> [<scene dir> ...]

The encoder sees the human-timed stage-1 reference (120 Hz, data/tkfq/latent_npz_v1), as in stage4_latent/
export_z_tables.py: frame c gets the z_skill of the 96-frame window centred on c.  A course clip (standing start,
run-up scaled by k, obstacle height variant, land-and-stand ending) carries `src_frame`, the 50 Hz frame of the
stage-1 reference each of its frames was built from, so
    z_clip[f] = z_reference[round(src_frame[f] * 120 / 50)]
(hold frames at the start / end repeat the first / last source frame).  Output: <out>/<clip>_z.npy [clip_len, D],
<out>/split.json (split of the latent model, by base trial).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage4_latent"))
import motion_latent_z as M  # noqa: E402
from export_z_tables import ckpt_normalizers  # noqa: E402
from retrieve_skill import build_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latent-root", required=True)
    ap.add_argument("--profile", default="Z3")
    ap.add_argument("--out", required=True)
    ap.add_argument("scenes", nargs="+")
    a = ap.parse_args()
    ck_path = Path(a.latent_root) / a.profile / "best_motion_latent.pt"
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    cka = ck.get("args", {}) or {}
    os.environ["HNU_TEXT_ENCODER"] = str(cka.get("text_encoder", "hash"))
    model, _, _ = build_model(ck)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()

    argv = ["--mode", "train", "--datasets", *cka["datasets"], "--allow-mixed-datasets",
            "--json-root", str(cka["json_root"]), "--npz-root", str(cka["npz_root"]),
            "--retargeted-json-root", str(cka["retargeted_json_root"]), "--ablation-profile", a.profile,
            "--output-dir", str(Path(a.out) / "_prep"), "--seed", str(cka.get("seed", 42)),
            "--text-encoder", str(cka.get("text_encoder", "hash")), "--text-dim", str(cka.get("text_dim", 128)),
            "--split-mode", str(cka.get("split_mode", "file"))]
    args = M.build_parser().parse_args(argv)
    M.apply_profile_defaults(args, argv)
    _, schema, train, val, test, normalizers, _ = M.prepare_data(args)
    normalizers = ckpt_normalizers(ck) or normalizers
    seqs = train + val + test
    ds = M.MotionWindowDataset(seqs, schema, normalizers, window=args.window, stride=args.stride,
                               skill_local_pool_frames=args.skill_local_pool_frames)
    specs, owners = [], []
    for ti, seq in enumerate(seqs):
        for c in range(len(seq.skill_frames)):
            specs.append(M.WindowSpec(trial_index=ti, start_index=c - args.window // 2, center_index=c,
                                      segment_index=M.nearest_segment_index(seq.segments, c),
                                      semantic_purity=1.0, semantic_window_weight=1.0))
            owners.append(ti)
    ds.specs = specs
    for spec in specs:  # same bookkeeping as MotionWindowDataset.__init__
        seq = seqs[spec.trial_index]
        seg = seq.segments[spec.segment_index]
        ds.segment_group_ids.setdefault((seq.trial_id, seg.segment_id), len(ds.segment_group_ids))
        ds.trial_group_ids.setdefault(seq.trial_id, len(ds.trial_group_ids))
        ds.phase_class_ids.setdefault((seq.npz_path.parent.name, seg.gait_phase), len(ds.phase_class_ids))
    zs = []
    with torch.no_grad():
        for batch in torch.utils.data.DataLoader(ds, batch_size=512, shuffle=False, num_workers=0):
            zs.append(model(M.move_batch_to_device(batch, device))["z_skill"].cpu().numpy())
    Z = np.concatenate(zs).astype(np.float32)
    owners = np.array(owners)
    zref = {seq.trial_id: Z[owners == ti] for ti, seq in enumerate(seqs)}

    os.makedirs(a.out, exist_ok=True)
    n, missing = 0, set()
    for scene in a.scenes:
        for f in sorted(glob.glob(os.path.join(scene, "*_motion.npz"))):
            clip = os.path.basename(f).replace("_motion.npz", "")
            trial = re.match(r"(GapJumpVault-(?:Large|Small)_\d+)", clip).group(1)
            if trial not in zref:
                missing.add(trial)
                continue
            zr = zref[trial]
            c = np.clip(np.round(np.load(f)["src_frame"] * 120.0 / 50.0).astype(int), 0, len(zr) - 1)
            np.save(os.path.join(a.out, f"{clip}_z.npy"), zr[c])
            n += 1
    split = dict(train=[s.trial_id for s in train], val=[s.trial_id for s in val], test=[s.trial_id for s in test],
                 latent_checkpoint=str(ck_path), z_dim=int(Z.shape[1]))
    json.dump(split, open(os.path.join(a.out, "split.json"), "w"), indent=1)
    print(json.dumps(dict(profile=a.profile, trials=len(seqs), clips=n, z_dim=int(Z.shape[1]),
                          z_std=float(Z.std(0).mean()), trials_without_latent=sorted(missing))))


if __name__ == "__main__":
    main()
