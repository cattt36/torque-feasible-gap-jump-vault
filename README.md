# Torque-Feasible Gap Jumping and Vaulting for Humanoid Robots with Envelope-Based Strategy Selection

Code, trained models, processed robot data and the deployment bundle of the project. A Unitree G1 learns from human
demonstrations to cross a no-step zone (a gap) after a run-up and then to get over a box, either by jumping over it
without hands or by vaulting over it with one hand. The two strategies form a skill library of motion-tracking
experts that is trained under the torque limits of the robot (a penalty on the demanded torque, not only on the
clipped one). A router chooses the strategy from the measured course (gap length, box height) inside a validated
operating envelope and refuses courses outside it. A student policy executes the chosen skill from proprioception, a
height scan of the course and the skill latent.

## Contents

| Path | What |
|---|---|
| `code/` | Research code (simulation is mjlab on MuJoCo-Warp): stage-1 references, course construction and augmentation, motion-tracking experts, skill encoder, students, router, instruction layer, evaluation, sim2sim and export. `code/tkfq/` holds the task-specific code, the other folders the shared framework |
| `code/data_lang/` | Instructions of the instruction layer (training, augmentation and test sets) |
| `deployment/Deployment_GV/` | Deployment bundle for sim2sim and the real G1 (Unitree SDK2 Python): ONNX student, skill latents of the two fixed courses, official locomotion policy for standing, emergency-stop logic and validation results. Its `README.md` is the handbook |
| `docs/requirements_mjlab_venv.txt` | Exact package versions of the training environment |
| `scripts/download_assets.sh` | Downloads and unpacks the release assets |
| `scripts/setup_layout.py` | Links the unpacked assets to the run paths that the scripts expect |

The human motion-capture recordings (optical motion capture, force plates, gait events) are not part of this
repository.

## Release assets (models, data, results)

The models and the processed data are too large for git and are attached to the GitHub release `v1.0` as tar.gz
parts (each below 2 GB). Only the final checkpoint of every run is included.

| Asset | Content |
|---|---|
| `models.tar.gz` | `models/teachers/<run>/`: all motion-tracking experts of the task (final `model_<iter>.pt`, `params/{env,agent}.yaml`); `models/students/<name>/`: all distilled students (final `student_<iter>.pt`, `args.json`, `train_log.jsonl`); `models/skill_encoders/latent_gv1*/`: skill encoders |
| `data_part*.tar.gz` | `data/tkfq/` of the pipeline: robot references (`ref_v1` = stage 1, `ref_v5_k*` = deployment-like courses, `ref_aug*` / `ref_lay*` = height, gap and layout augmentation, `ref_e2e*` = end-to-end course tests, `ref_site*` = real-course evaluations), scenes, z tables (`z_gv1`), envelopes of the router (`envelope_r3*.json`), splits. Augmented copies are relative symlinks, so unpack all parts into the same directory |
| `results.tar.gz` | Evaluation outputs: `results/sim2sim_gv/` (sim2sim robustness sweeps) and `results/logs/` (evaluation and training logs of the task) |

```bash
bash scripts/download_assets.sh /path/to/gjv                       # -> models/, data/, results/
python scripts/setup_layout.py /path/to/gjv --prefix-copy /path/to/gjv/code
```

### Main models

| Role | Path in the release |
|---|---|
| Skill-library teacher (jump + vault, all gap lengths and box heights) | `models/teachers/run_g5ukmix_fr/model_58991.pt` |
| Deployed student (dynamics randomisation, scan and proprioceptive latency), seeds 42 / 1 / 2 | `models/students/z29f_lay_hL_big_sf1_lag04_fr_pl1ft{,_s1,_s2}/` |
| Latency student, seeds 42 / 1 / 2 | `models/students/z19u_lay_hL_big_sf1_lag04{,_s1,_s2}/` |
| Base recipe (ablations, envelope), seeds 42 / 1 / 2 | `models/students/z7u_lay_hL_big_sf1{,_s1,_s2}/` |
| Explicit-reference baseline, seeds 42 / 1 / 2 | `models/students/s12u_lay_hL_big_sf1_lag04{,_s1,_s2}/` |
| Ablations: no height scan / no skill latent | `models/students/z9u_lay_blind_big_sf1/`, `z12u_lay_noz_big_sf1/` |
| Encoder without force-plate evidence and its students | `models/skill_encoders/latent_gv1nofp/`, `models/students/z24u_lay_hL_big_sf1_nofp{,_s1,_s2}/` |
| Student trained on the training trials only (held-out evaluation) | `models/students/z6u_tr_hL_big_sf1/` |
| Skill encoder (level Z3, seed 42) | `models/skill_encoders/latent_gv1/seed42/Z3/` |

Run names: `v*`, `a*`, `p*`, `g*` are the successive teacher rounds (`k<..>` = course scaling, `d` = derated torque
clamp, `kmix` = all course scalings in one policy, `fr` = hand-box friction randomisation). Students: `s*` = explicit
reference, `z*` = skill latent; `lay` = layout augmentation, `hL` = long height scan with heading input, `big` =
1024-512-256 network, `sf1` = every episode from rest, `lag04` = 0-40 ms scan latency, `_s1`, `_s2` = seeds.

## Pipeline and entry points

| Stage | Code |
|---|---|
| Stage-1 references (filtering, force-plate contacts, contact-aware inverse dynamics, scene) | `code/tkfq/build_ref_tkfq.py`, `run_all.sh`, `make_scene.py`, `box_envelope.py` |
| Deployment-like courses (standing start, run-up, no-step mat, stand still after landing) | `code/tkfq/make_course.py` |
| Augmentation (box height, course scaling, layouts) | `code/tkfq/make_augset.py`, `make_kset.py`, `make_variants.py`, `make_wide.py` |
| Motion-tracking experts (torque-limit penalty on the demanded torque, hand-force term) | `code/hnu_tasks/gapvault.py`, `code/train_gapvault.py`, `code/tkfq/launch_v3.sh`, `eval_v3.sh` |
| Skill encoder and z tables | `code/tkfq/latent_prep.py`, `latent_train.sh`, `export_z_gv.py`, `code/stage4_latent/` |
| Students (DAgger from the expert) | `code/hnu_tasks/gapvault_distill.py`, `code/distill_gapvault.py`, `code/tkfq/launch_distill.sh`, `eval_student.sh` |
| Evaluation (physical success criterion, torque saturation, failure locations) | `code/eval_gapvault.py`, `code/tkfq/eval_phys.sh`, `fail_where.py`, `diag_tau.py` |
| Router (operating envelope, strategy choice, refusal) and end-to-end tests | `code/tkfq/router3.py`, `make_e2e.py`, `e2e_table.py`, `e2e_tau.py` |
| Instruction layer (instruction -> z_sem -> strategy preference) | `code/tkfq/instr_router.py`, `make_gv_instr_aug.py`, `gv_chain.py` |
| Export, sim2sim and robustness sweeps | `code/tkfq/export_gv.py`, `sim2sim_gv.py`, `gv_robust.py` |
| Robot side (course measurement from the LiDAR, odometry, runtime) | `code/tkfq/gv_session.py`, `real_scan.py`, `real_batch.py`, `gv_odom.py`, `gv_deploy.py`, `gv_pkg_check.py` |

The `q_*.sh` scripts in `code/tkfq/` are the job queues that produced the results in `results/logs/` (their output
files carry the same suffix). Most scripts start with a docstring or comment that says what they do.

## Environment

Python 3.11, mjlab 1.6.0, MuJoCo 3.11.0, MuJoCo-Warp 3.11.0, warp-lang 1.17.0, PyTorch 2.14.0, rsl-rl-lib 5.4.2,
onnx 1.23.0 (full list in `docs/requirements_mjlab_venv.txt`). Training ran on NVIDIA L40 GPUs. The deployment bundle
has its own, smaller requirements (`deployment/Deployment_GV/requirements.txt`, installed by its `setup_env.sh`).

The scripts use the absolute paths of the training server: code in `/root/gpufree-data/hnu_v2/code`, data in
`/root/gpufree-data/hnu_v2/data`, runs in `/root/gpufree-data/hnu_v2/runs`, Python in
`/root/gpufree-data/venvs/mjlab/bin/python`. Either recreate this layout (a symlink is enough) or use
`scripts/setup_layout.py --prefix-copy`, which copies `code/` with the prefix replaced.

## License

Code and models: MIT (see `LICENSE`). `deployment/Deployment_GV/third_party/RoboJuDo` keeps its own license
(CC BY 4.0, see the `LICENSE` file there).
