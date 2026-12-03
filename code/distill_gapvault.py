"""DAgger distillation of the GapJumpVault tracking teacher into a deployable student (hnu_tasks/gapvault_distill.py).

  HNU_GAPVAULT_ROOT=<scene root> python distill_gapvault.py --ckpt <teacher model.pt> --obs-group student_ref \
      --num-envs 4096 --iters 3000 --out <dir>

Same loop as distill_train.py (student acts after a teacher-driven warm-up, every visited state is labelled with the
teacher action), with one teacher and the course scene (mat = no-step zone, cuboid obstacle).
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch

import gv_ckpt_env

gv_ckpt_env.apply()  # HNU_GV_GEOM from the teacher checkpoint, before the task is registered

import hnu_tasks  # noqa: F401,E402
from distill_train import make_student
from hnu_tasks.distill import ExpertActor
from hnu_tasks.gapvault_distill import hnu_gapvault_distill_env_cfg
from mjlab.envs import ManagerBasedRlEnv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="teacher checkpoint (rsl_rl)")
    ap.add_argument("--obs-group", default="student_ref", choices=["student", "student_h", "student_h_blind", "student_h_noz", "student_ref", "student_ref_h", "student_ref_blind"])
    ap.add_argument("--latent-dir", default="")
    ap.add_argument("--z-offsets", default="0,10,25,40")
    ap.add_argument("--num-envs", type=int, default=4096)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--beta-iters", type=int, default=300, help="iterations over which teacher mixing decays to 0")
    ap.add_argument("--buffer-iters", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--minibatch", type=int, default=32768)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--hidden", default="512,256,128")
    ap.add_argument("--hist", type=int, default=5)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--init-from", default=None)
    ap.add_argument("--fail-weight", type=float, default=0.0)
    ap.add_argument("--action-noise", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    device = "cuda:0"
    os.makedirs(args.out, exist_ok=True)
    json.dump(vars(args) | {k: v for k, v in os.environ.items() if k.startswith("HNU_")},
              open(os.path.join(args.out, "args.json"), "w"), indent=1)
    z_offsets = tuple(int(x) for x in args.z_offsets.split(","))
    cfg = hnu_gapvault_distill_env_cfg(hist=args.hist, latent_dir=args.latent_dir, z_offsets=z_offsets)
    if args.seed is not None:
        torch.manual_seed(args.seed)
        cfg.seed = args.seed
    cfg.scene.num_envs = args.num_envs
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    teacher = ExpertActor(args.ckpt, device)
    obs, _ = env.reset()
    s_dim = obs[args.obs_group].shape[1]
    hidden = [int(x) for x in args.hidden.split(",")]
    student = make_student("mlp", s_dim, env.action_manager.total_action_dim, hidden=hidden).to(device)
    if args.init_from:
        student.load_state_dict(torch.load(args.init_from, map_location=device, weights_only=False)["student"])
    opt = torch.optim.Adam(student.parameters(), lr=args.lr)
    noisy_env = (torch.rand(args.num_envs, 1, device=device) < 0.5).float()
    buf_o, buf_a, buf_w = [], [], []
    log = open(os.path.join(args.out, "train_log.jsonl"), "a")
    ep_len = torch.zeros(args.num_envs, device=device)
    done_lens, t0 = [], time.time()
    print(f"student obs {s_dim} ({args.obs_group}), teacher obs {obs['teacher'].shape[1]}, actions {env.action_manager.total_action_dim}", flush=True)
    for it in range(args.iters):
        beta = max(0.0, 1.0 - it / max(args.beta_iters, 1))
        it_o, it_a, it_t = [], [], []
        n_term, causes = 0, {}
        for _ in range(args.steps):
            with torch.no_grad():
                a_t = teacher(obs["teacher"])
                student.norm.update(obs[args.obs_group])
                a_s = student(obs[args.obs_group])
                act = torch.where(torch.rand(args.num_envs, 1, device=device) < beta, a_t, a_s)
                if args.action_noise > 0:
                    act = act + args.action_noise * noisy_env * torch.randn_like(act)
            it_o.append(obs[args.obs_group].to(torch.float16))
            it_a.append(a_t)
            obs, _, terminated, truncated, _ = env.step(act)
            it_t.append(terminated.clone())
            ep_len += 1
            done = terminated | truncated
            n_term += int(terminated.sum())
            if terminated.any():
                tm = env.termination_manager
                for nm in tm.active_terms:
                    k = int((tm.get_term(nm).bool() & terminated).sum())
                    if k:
                        causes[nm] = causes.get(nm, 0) + k
            if done.any():
                done_lens += ep_len[done].tolist()
                ep_len[done] = 0
        Tm = torch.stack(it_t).float()
        soon = torch.flip(torch.cummax(torch.flip(Tm, [0]), 0).values, [0])
        buf_w.append((1.0 + args.fail_weight * soon).flatten())
        buf_o.append(torch.cat(it_o))
        buf_a.append(torch.cat(it_a))
        buf_o, buf_a, buf_w = buf_o[-args.buffer_iters:], buf_a[-args.buffer_iters:], buf_w[-args.buffer_iters:]
        O, A, W = torch.cat(buf_o), torch.cat(buf_a), torch.cat(buf_w)
        losses = []
        for _ in range(args.epochs):
            perm = torch.randperm(O.shape[0], device=device)
            for i in range(0, O.shape[0], args.minibatch):
                idx = perm[i: i + args.minibatch]
                err = ((student(O[idx].float()) - A[idx]) ** 2).mean(-1)
                loss = (err * W[idx]).sum() / W[idx].sum()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                opt.step()
                losses.append(loss.item())
        if it % 10 == 0:
            rec = dict(it=it, beta=round(beta, 3), loss=sum(losses) / len(losses),
                       term_per_step=n_term / (args.steps * args.num_envs),
                       mean_ep_len=(sum(done_lens[-4000:]) / max(len(done_lens[-4000:]), 1)),
                       causes=causes, elapsed_min=round((time.time() - t0) / 60, 1))
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
        if (it + 1) % 250 == 0 or it == args.iters - 1:
            torch.save(dict(student=student.state_dict(), obs_dim=s_dim, it=it + 1, obs_group=args.obs_group, arch="mlp",
                            z_offsets=list(z_offsets), hidden=hidden, hist=args.hist, teacher=args.ckpt,
                            latent_dir=args.latent_dir, scan=os.environ.get("HNU_SCAN", "")),
                       os.path.join(args.out, f"student_{it + 1}.pt"))
    env.close()


if __name__ == "__main__":
    main()
