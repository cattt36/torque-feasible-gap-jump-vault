"""Instruction layer of GapJumpVault: instruction -> z_sem -> strategy preference for router3.py.

  python instr_router.py fit  <data_lang/gv_instructions_v1.json> <latent dir, e.g. runs/latent_gv1/seed42/Z3> [--steps 600] [--tag gv1]
  python instr_router.py test <gv_instructions_v1.json> <latent dir> [--tag gv1]         (the test split, to be scored once)
  python instr_router.py grey <gv_instructions_v1.json> <latent dir> [--tag gv1] [--acc 0.97]
  python instr_router.py ask  <latent dir> "<instruction>" [...]

The latent model is frozen.  A copy of its task-only semantic encoder (text -> z_sem) is fine-tuned together with a
linear head on the (unit-length) z_sem:
  head         4 classes: jump, vault, either (cross the course, strategy left to the robot), reject (cross-entropy)
  alignment    as in the instruction router of the first project (stage4_latent/router_finetune2.py): supervised
               contrastive objective (temperature 0.1) that pulls jump commands to the z_skill windows of the TRAIN jump
               trials (GapJumpVault-Small) and vault commands to those of the vault trials (GapJumpVault-Large), so
               that z_sem keeps addressing the skill space
Decision: reject if P(reject) > tr, otherwise the most probable of jump / vault / either.  Training length = lowest
cross-entropy on the val split (--select acc: the first version, highest val accuracy, was too noisy on 70 commands);
tr from the val split: highest in-scope accuracy subject to >= 90 % of the reject commands rejected (fallback: best
mean of the two).  --extra: more training commands (make_gv_instr_aug.py).  Output <latent dir>/gv_query_encoder_<tag>.pt (encoder, head, tr).
Grey zone (grey): confidence = probability of the decided class; tg = the smallest confidence at which the val decisions
above it are >= --acc correct; a decision below tg is not executed before the operator has confirmed the read-back
(as the grey-zone confirmation of the first project).  tg is stored in the same file.
"""
import argparse
import copy
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage4_latent"))
os.environ.setdefault("HNU_TEXT_ENCODER", "minilm")
from retrieve_skill import build_model, hashed_text_vector  # noqa: E402

CLS = ["jump", "vault", "either", "reject"]
TASK = {"jump": "GapJumpVault-Small", "vault": "GapJumpVault-Large"}


class InstrRouter:
    def __init__(self, zdir, tag=None):
        ck = torch.load(os.path.join(zdir, "best_motion_latent.pt"), map_location="cpu", weights_only=False)
        os.environ["HNU_TEXT_ENCODER"] = str((ck.get("args", {}) or {}).get("text_encoder", "hash"))
        model, schema, _ = build_model(ck)
        self.tdim = int(schema.get("text_dim", 128))
        self.qenc = copy.deepcopy(model.task_semantic_encoder).eval()
        g = np.load(os.path.join(zdir, "train_latents.npz"), allow_pickle=True)
        task = np.array([str(t).rsplit("_", 1)[0] for t in g["trial_id"]])
        K = torch.tensor(g["z_skill"], dtype=torch.float32)
        self.K = F.normalize(K, dim=-1)
        self.kj, self.kv = torch.tensor(task == TASK["jump"]), torch.tensor(task == TASK["vault"])
        self.goal = {c: sorted(set(str(x) for x, y in zip(g["task_goal"], task) if y == TASK[c]))[0] for c in TASK}
        self.head = torch.nn.Linear(self.K.shape[1], 4)
        self.tr, self.tg = 0.5, 0.0
        if tag:
            s = torch.load(os.path.join(zdir, f"gv_query_encoder_{tag}.pt"), map_location="cpu", weights_only=False)
            self.qenc.load_state_dict(s["state"])
            self.head.load_state_dict(s["head"])
            self.tr, self.tg = s["tr"], s.get("tg", 0.0)

    def branch(self, texts):
        return torch.tensor(np.stack([np.r_[hashed_text_vector(f"task_goal: {t}".strip(), self.tdim), 1.0].astype(np.float32)
                                      for t in texts]))

    def probs(self, X):
        """commands -> class probabilities [n, 4], (sJ, sV) = mean cosine of z_sem to the 5 nearest jump / vault windows"""
        with torch.no_grad():
            z = F.normalize(self.qenc(X), dim=-1)
            p, c = torch.softmax(self.head(z), 1).numpy(), z @ self.K.T
        return p, c[:, self.kj].topk(5, dim=1).values.mean(1).numpy(), c[:, self.kv].topk(5, dim=1).values.mean(1).numpy()

    def classify(self, p, tr=None):
        return np.where(p[:, 3] > (self.tr if tr is None else tr), 3, p[:, :3].argmax(1))

    def ask(self, text):
        p, sj, sv = self.probs(self.branch([text]))
        d = int(self.classify(p)[0])
        return dict(cls=CLS[d], p={c: float(v) for c, v in zip(CLS, p[0])}, s_jump=float(sj[0]), s_vault=float(sv[0]),
                    conf=float(p[0, d]), confirm=bool(p[0, d] < self.tg))


def objective(pred, y):
    ins = y < 3
    return float(np.mean(pred[ins] == y[ins])), float(np.mean(pred[~ins] == 3))


def threshold(r, p, y):
    best = None
    for tr in np.unique(np.r_[p[:, 3], 0.5]):
        a, rj = objective(r.classify(p, tr - 1e-9), y)
        key = (rj >= 0.9, a if rj >= 0.9 else 0.5 * (a + rj), -abs(float(tr) - 0.5))
        if best is None or key > best[0]:
            best = (key, float(tr) - 1e-9, a, rj)
    return best[1:]


def report(name, pred, y, conds=None):
    a, rj = objective(pred, y)
    wrong = np.mean([(p in (0, 1)) and (t in (0, 1)) and p != t for p, t in zip(pred, y) if t in (0, 1)])
    print(f"{name}: in-scope commands assigned their class {a * 100:.1f}%, reject commands rejected {rj * 100:.1f}%, "
          f"jump <-> vault confusions {wrong * 100:.1f}% of the jump / vault commands")
    print("   true \\ decided   " + "".join(f"{c:>8s}" for c in CLS))
    for i, c in enumerate(CLS):
        print(f"   {c:16s}" + "".join(f"{int(np.sum((y == i) & (pred == j))):8d}" for j in range(4)))
    if conds is not None:
        for c in sorted(set(conds)):
            m = np.array(conds) == c
            print(f"   {c:14s} correct {np.mean(pred[m] == y[m]) * 100:5.1f}%  ({m.sum()} commands)")


def fit(a):
    ins = json.load(open(a.data, encoding="utf-8"))
    r = InstrRouter(a.zdir)
    tr = {c: list(ins["train"][c]) for c in CLS}
    for c in TASK:
        tr[c].append(r.goal[c])
    if a.extra:
        ext = json.load(open(a.extra, encoding="utf-8"))["train"]
        tr = {c: tr[c] + list(ext[c]) for c in CLS}
    Xtr = r.branch([t for c in CLS for t in tr[c]])
    Ytr = torch.tensor([i for i, c in enumerate(CLS) for _ in tr[c]])
    Xva = r.branch([t for c in CLS for t in ins["val"][c]])
    yva = np.array([i for i, c in enumerate(CLS) for _ in ins["val"][c]])
    print("train " + ", ".join(f"{c} {len(tr[c])}" for c in CLS) + "; val " + ", ".join(f"{c} {len(ins['val'][c])}" for c in CLS)
          + f"; gallery {int(r.kj.sum())} jump / {int(r.kv.sum())} vault windows")
    kcls = torch.where(r.kj, 0, 1)
    torch.manual_seed(0)
    r.head.reset_parameters()
    params = list(r.qenc.parameters()) + list(r.head.parameters())
    if a.freeze:                                   # ablation: head only, encoder as trained with the latent model
        params = list(r.head.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
    best = None
    for step in range(a.steps + 1):
        if step % a.every == 0:
            r.qenc.eval()
            p, _, _ = r.probs(Xva)
            tr, acc, rj = threshold(r, p, yva)
            ce = float(-np.mean(np.log(np.maximum(p[np.arange(len(yva)), yva], 1e-9))))
            key = (rj >= 0.9, round(acc if rj >= 0.9 else 0.5 * (acc + rj), 4), step) if a.select == "acc" else (-ce, step)
            if step % (a.every * 5) == 0:
                print(f"   step {step:4d}: val cross-entropy {ce:.3f}, in-scope {acc * 100:5.1f}%, rejected {rj * 100:5.1f}% (tr {tr:.3f})")
            if best is None or key > best[0]:
                best = (key, copy.deepcopy(r.qenc.state_dict()), copy.deepcopy(r.head.state_dict()), tr, step)
            r.qenc.train(not a.freeze)
        if step == a.steps:
            break
        idx = torch.randint(0, len(r.K), (2048,))
        q = F.normalize(r.qenc(Xtr + 0.01 * torch.randn_like(Xtr)), dim=-1)
        loss = F.cross_entropy(r.head(q), Ytr)
        if not a.freeze and a.w_align > 0:
            cos = q @ r.K[idx].T
            pos = (Ytr[:, None] == kcls[idx][None, :]).float()
            logp = cos / 0.1 - torch.logsumexp(cos / 0.1, 1, keepdim=True)
            m = (Ytr < 2).float()
            loss = loss - a.w_align * (((logp * pos).sum(1) / pos.sum(1).clamp_min(1)) * m).sum() / m.sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    _, state, head, tr, step = best
    r.qenc.load_state_dict(state)
    r.head.load_state_dict(head)
    r.qenc.eval()
    r.tr = tr
    out = os.path.join(a.zdir, f"gv_query_encoder_{a.tag}.pt")
    torch.save(dict(state=state, head=head, tr=tr, steps=step, protocol="instr_router", data=os.path.basename(a.data)), out)
    print(f"chosen: {step} steps, tr {tr:.3f} -> {out}")
    p, sj, sv = r.probs(Xva)
    report("val", r.classify(p), yva)
    for t, y, d in zip([t for c in CLS for t in ins["val"][c]], yva, r.classify(p)):
        if y != d:
            print(f"   wrong: [{CLS[y]} -> {CLS[d]}] {t}")
    near = np.where(sj >= sv, 0, 1)
    print(f"   skill-space alignment (val): nearest windows are of the commanded strategy for "
          f"{np.mean(near[yva < 2] == yva[yva < 2]) * 100:.1f}% of the jump / vault commands")


def test(a):
    ins = json.load(open(a.data, encoding="utf-8"))
    if a.testset:
        ins["test"] = json.load(open(a.testset, encoding="utf-8"))["test"]
    r = InstrRouter(a.zdir, a.tag)
    rows = [(x["q"], i, x["cond"]) for i, c in enumerate(CLS) for x in ins["test"][c]]
    p, sj, sv = r.probs(r.branch([q for q, _, _ in rows]))
    pred, y = r.classify(p), np.array([i for _, i, _ in rows])
    report(f"TEST ({len(rows)} commands, tr {r.tr:.3f})", pred, y, [c for _, _, c in rows])
    for (q, i, c), d, pp in zip(rows, pred, p):
        if d != i:
            print(f"   wrong: [{CLS[i]} -> {CLS[d]}] ({c}; P " + " ".join(f"{v:.2f}" for v in pp) + f") {q}")
    json.dump([dict(q=q, expected=CLS[i], cond=c, decided=CLS[int(d)], p=[float(v) for v in pp], s_jump=float(j), s_vault=float(v))
               for (q, i, c), d, pp, j, v in zip(rows, pred, p, sj, sv)],
              open(os.path.join(a.zdir, f"gv_language_routing_{a.tag}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def grey(a):
    ins = json.load(open(a.data, encoding="utf-8"))
    if a.testset:
        ins["test"] = json.load(open(a.testset, encoding="utf-8"))["test"]
    r = InstrRouter(a.zdir, a.tag)
    f = os.path.join(a.zdir, f"gv_query_encoder_{a.tag}.pt")

    def decide(texts):
        p, _, _ = r.probs(r.branch(texts))
        d = r.classify(p)
        return d, p[np.arange(len(d)), d]

    yv = np.array([i for i, c in enumerate(CLS) for _ in ins["val"][c]])
    d, c = decide([t for k in CLS for t in ins["val"][k]])
    ok = [t for t in np.unique(c) if np.mean(d[c >= t] == yv[c >= t]) >= a.acc]
    tg = float(min(ok)) if ok else 1.0
    s = torch.load(f, map_location="cpu", weights_only=False)
    s["tg"] = tg
    torch.save(s, f)
    print(f"grey-zone threshold tg {tg:.3f} (val decisions at or above it >= {a.acc:.2f} correct) -> {f}")
    yt = np.array([i for i, k in enumerate(CLS) for _ in ins["test"][k]])
    dt, ct = decide([x["q"] for k in CLS for x in ins["test"][k]])
    for name, dd, cc, y in (("val", d, c, yv), ("test", dt, ct, yt)):
        auto, err = cc >= tg, dd != y
        inv = lambda m: int(np.sum(m & (y < 2) & (dd < 2) & (dd != y)))  # noqa: E731
        print(f"   {name}: executed without confirmation {auto.mean() * 100:.1f}% of the commands, of these correct "
              f"{np.mean(~err[auto]) * 100:.1f}%; errors sent to confirmation {np.sum(err & ~auto)} of {err.sum()}; "
              f"jump <-> vault inversions without confirmation {inv(auto)} of {inv(np.ones_like(auto))}; "
              f"reject commands executed without confirmation {int(np.sum(auto & (y == 3) & (dd != 3)))} of {int(np.sum(y == 3))}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("grey")
    p.add_argument("data")
    p.add_argument("zdir")
    p.add_argument("--tag", default="gv1")
    p.add_argument("--acc", type=float, default=0.97)
    p.add_argument("--testset", default="", help="file with another test split (gv_instructions_test_v2.json)")
    for name in ("fit", "test"):
        p = sub.add_parser(name)
        p.add_argument("data")
        p.add_argument("zdir")
        p.add_argument("--tag", default="gv1")
        p.add_argument("--steps", type=int, default=600)
        p.add_argument("--every", type=int, default=20)
        p.add_argument("--lr", type=float, default=3e-4)
        p.add_argument("--w-align", type=float, default=1.0)
        p.add_argument("--extra", default="")
        p.add_argument("--testset", default="", help="file with another test split (gv_instructions_test_v2.json)")
        p.add_argument("--select", default="ce", choices=("ce", "acc"))
        p.add_argument("--freeze", action="store_true", help="ablation: train the head only")
    p = sub.add_parser("ask")
    p.add_argument("zdir")
    p.add_argument("texts", nargs="+")
    p.add_argument("--tag", default="gv1")
    a = ap.parse_args()
    torch.set_num_threads(8)
    if a.cmd == "ask":
        r = InstrRouter(a.zdir, a.tag)
        for t in a.texts:
            d = r.ask(t)
            print(f"{d['cls']:7s} (P " + " ".join(f"{c} {v:.2f}" for c, v in d["p"].items()) + f"; sJ {d['s_jump']:.2f}, sV {d['s_vault']:.2f})  {t}" + ("   [confirm with the operator]" if d["confirm"] else ""))
    else:
        {"fit": fit, "test": test, "grey": grey}[a.cmd](a)


if __name__ == "__main__":
    main()
