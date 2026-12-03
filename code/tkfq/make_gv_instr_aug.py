"""Template-built extra TRAINING commands for the GapJumpVault instruction layer (instr_router.py --extra).

  python make_gv_instr_aug.py <gv_instructions_v1.json> <out gv_instructions_aug_v1.json> [--per 60] [--seed 0]

Commands = <cross the pit> <then> <way over the obstacle>, in English and Chinese, plus obstacle-only and reversed
order forms; the way over the obstacle fixes the class (jump: no hands / vault: hand support / either: unspecified /
reject: the pit or the obstacle is used in a forbidden way, or the command has nothing to do with the course).
--per commands per class and language are drawn (reject: 1.5 x); a command that also occurs in the val or test split of
the base file is dropped.
"""
import argparse
import json

import numpy as np

EN = dict(
    pit=["jump over the pit", "leap across the pit", "clear the gap", "jump the pit", "get over the pit in one jump",
         "leap the gap", "cross the pit without touching it", "fly over the pit", "take the pit with a running jump"],
    then=[", then ", " and then ", ", after that ", " and ", ", next "],
    jump=["jump over the box", "hurdle the obstacle", "jump over the obstacle without using your hands",
          "leap over the box hands-free", "clear the box with a running jump", "hop over the barrier without touching it",
          "jump the box, no hands", "go over the obstacle by jumping only", "jump over the wall, do not vault it",
          "clear the obstacle in the air without support"],
    vault=["vault over the box", "vault the obstacle with one hand", "put a hand on the box and vault over it",
           "do a one-hand vault over the obstacle", "clear the box with a speed vault", "get over the barrier with hand support",
           "vault the box, one hand on top", "go over the obstacle by vaulting", "vault over the wall, do not just jump it",
           "support yourself on the obstacle with one arm and swing over"],
    either=["get past the obstacle", "get over the box", "pass the box", "go over the obstacle",
            "clear the obstacle any way you like", "deal with the box", "get to the other side of the obstacle",
            "overcome the barrier", "pass the wall however you want", "handle the obstacle yourself"],
    bad_pit=["walk through the pit", "step into the pit", "jump into the pit", "stop inside the pit", "crawl through the pit",
             "go around the pit", "sit down in the pit", "land in the pit"],
    bad_obs=["climb onto the box and stay there", "push the box away", "walk around the box", "sit on the obstacle",
             "kick the obstacle over", "stand on the box", "lift the box", "knock the wall down", "hide behind the box before it"],
    other=["raise your left arm", "walk backwards", "turn right", "say hello", "nod your head", "squat ten times",
           "walk to the window", "follow me", "pick up the ball", "go under the bridge", "walk over the stakes",
           "balance on one leg", "spin around", "lie down", "bow", "march on the spot", "point at the box", "look at the pit",
           "measure the pit", "tell me the time", "charge your battery", "close your eyes", "stretch your arms", "do nothing"],
    cap=lambda s: s[0].upper() + s[1:] + ".",
    rev="{o} once you are past the pit",
)
ZH = dict(
    # Chinese templates: the instruction layer accepts English and Chinese commands (pit, then, jump, vault, either, forbidden uses, unrelated commands)
    pit=["跳过坑", "跃过坑", "跨过坑", "越过坑", "一步跳过坑", "不碰坑跳过去", "飞过坑", "先跳坑", "助跑跳过坑"],
    then=["，然后", "，再", "，接着", "，之后", "，随后"],
    jump=["跳过箱子", "不用手跳过障碍物", "直接跳过障碍", "腾空越过箱子，手不碰", "像跨栏一样跳过箱子", "跳过挡板，不撑手",
          "空手跳过箱子", "用跳的过障碍", "跳过矮墙，不要翻", "不借助支撑跃过障碍物"],
    vault=["翻过箱子", "单手撑着翻过障碍物", "撑越障碍", "手扶箱顶翻过去", "用单手撑越过箱子", "手撑挡板翻过去",
           "撑一下箱子翻过去", "用翻的过障碍", "翻过矮墙，不要硬跳", "一只手支撑在障碍物上甩过去"],
    either=["过箱子", "通过障碍物", "过掉障碍", "到箱子后面去", "越过箱子，方式不限", "过挡板", "到障碍另一侧", "把箱子过掉",
            "过墙，怎么过都行", "自己想办法过障碍物"],
    bad_pit=["从坑里走过去", "踩进坑里", "跳进坑里", "停在坑里", "从坑里爬过去", "绕开坑", "坐到坑里", "落在坑里"],
    bad_obs=["爬到箱子上别下来", "把箱子推开", "从箱子旁边绕过去", "坐在障碍物上", "把障碍物踢倒", "站在箱子上",
             "把箱子抬起来", "把墙撞倒", "躲在箱子前面"],
    other=["举起左手", "倒着走", "向右转", "打个招呼", "点点头", "做十个深蹲", "走到窗边", "跟着我", "把球捡起来",
           "从桥下钻过去", "踩着桩走过去", "单腿站立", "转一圈", "躺下", "鞠个躬", "原地踏步", "指一下箱子", "看一下坑",
           "量一下坑有多长", "告诉我现在几点", "去充电", "闭上眼睛", "伸展一下手臂", "什么都别做"],
    cap=lambda s: s + "。",
    rev="过了坑以后{o}",
)


def build(v, rng, per):
    out = {}
    for c in ("jump", "vault", "either"):
        full = [v["pit"][i] + v["then"][j] + o for i in range(len(v["pit"])) for j in range(len(v["then"])) for o in v[c]]
        full += [v["rev"].format(o=o) for o in v[c]] * 2
        if c != "either":
            full += list(v[c]) * 2                                  # obstacle-only commands
        out[c] = [v["cap"](full[i]) for i in rng.choice(len(full), per, replace=False)]
    anyo = v["jump"] + v["vault"] + v["either"]
    rej = [b + v["then"][j] + o for b in v["bad_pit"] for j in range(len(v["then"])) for o in anyo[::3]]
    rej += [p + v["then"][j] + b for p in v["pit"] for j in range(len(v["then"])) for b in v["bad_obs"]]
    rej = [rej[i] for i in rng.choice(len(rej), per, replace=False)]
    rej += list(v["bad_pit"]) + list(v["bad_obs"]) + list(v["other"])
    out["reject"] = [v["cap"](t) for t in rej]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("out")
    ap.add_argument("--per", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    base = json.load(open(a.base, encoding="utf-8"))
    held = {t for c in base["val"] for t in base["val"][c]} | {x["q"] for c in base["test"] for x in base["test"][c]}
    rng = np.random.default_rng(a.seed)
    en, zh = build(EN, rng, a.per), build(ZH, rng, a.per)
    train = {c: sorted(set(en[c] + zh[c]) - held - set(base["train"][c])) for c in en}
    json.dump(dict(format="gv_instruction_aug_v1", purpose="template-built extra training commands (make_gv_instr_aug.py)",
                   seed=a.seed, per=a.per, train=train), open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(", ".join(f"{c} {len(v)}" for c, v in train.items()))
    for c, v in train.items():
        print(f"   {c}: " + " | ".join(v[i] for i in rng.choice(len(v), 4, replace=False)))


if __name__ == "__main__":
    main()
