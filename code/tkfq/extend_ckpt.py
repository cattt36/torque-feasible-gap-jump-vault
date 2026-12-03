"""Append n observation inputs to an rsl_rl teacher checkpoint (actor and critic): zero weights in the first layer,
fixed normalizer statistics for the new inputs, Adam moments padded with zeros.  The policy output is unchanged.

Usage: python extend_ckpt.py <src model.pt> <dst model.pt> [--n 29] [--mean 0.1] [--std 0.3]
"""
import argparse
import os

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--n", type=int, default=29)
    ap.add_argument("--mean", type=float, default=0.1)
    ap.add_argument("--std", type=float, default=0.3)
    a = ap.parse_args()
    ck = torch.load(a.src, map_location="cpu", weights_only=False)
    old = set()
    for part in ("actor_state_dict", "critic_state_dict"):
        sd = ck[part]
        w = sd["mlp.0.weight"]
        old.add(tuple(w.shape))
        sd["mlp.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], a.n, dtype=w.dtype)], 1)
        for k, v in (("_mean", a.mean), ("_var", a.std ** 2), ("_std", a.std)):
            x = sd[f"obs_normalizer.{k}"]
            sd[f"obs_normalizer.{k}"] = torch.cat([x, torch.full((1, a.n), v, dtype=x.dtype)], 1)
        print(part, tuple(w.shape), "->", tuple(sd["mlp.0.weight"].shape))
    n = 0
    for st in ck["optimizer_state_dict"]["state"].values():
        for k, v in st.items():
            if torch.is_tensor(v) and tuple(v.shape) in old:
                st[k] = torch.cat([v, torch.zeros(v.shape[0], a.n, dtype=v.dtype)], 1)
                n += 1
    print("optimizer tensors padded:", n)
    os.makedirs(os.path.dirname(os.path.abspath(a.dst)), exist_ok=True)
    torch.save(ck, a.dst)


if __name__ == "__main__":
    main()
