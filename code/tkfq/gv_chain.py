"""The GapJumpVault chain up to the student, in one call:

    instruction --(instr_router.py)--> z_sem --> class jump / vault / either / reject
    measured course + class --(router3.py)--> strategy + stored trial (or refusal)
    stored trial --> z_skill / z_quality table of its clip = the latent input of the student

  python gv_chain.py <library scene dir> <z table dir> <latent dir> --envelope envelope_r3.json --course pit,h,near,obs
                     "<instruction>" ["<instruction>" ...] [--strict] [--tag gv1]

course [m, robot scale, from the one-shot LiDAR measurement at the standing start, course_measure.py]:
  pit = pit (mat) length, h = obstacle top height, near = start -> pit near edge, obs = start -> obstacle centre.
An instruction that names a strategy which is not feasible on this course is overridden by the feasible one (reported),
with --strict it is refused.  Environment as for instr_router.py (HF offline, PYTHONPATH of the latent code).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_e2e as M  # noqa: E402
from instr_router import InstrRouter  # noqa: E402
from router3 import NAME, Router  # noqa: E402


class Chain:
    def __init__(self, scene, zdir, latent, envelope, tag="gv1"):
        self.scene, self.zdir = scene, zdir
        self.instr = InstrRouter(latent, tag)
        self.router = Router(scene, zdir, envelope)

    def clip(self, t):
        """stored clip (nearest stored scale and height variant) of a selected trial record"""
        kq = min(M.KS, key=lambda v: abs(v - t["k"]))
        name = f"{t['trial']}_k{round(kq * 100):03d}{M.tag(t['dh'])}"
        if not os.path.exists(os.path.join(self.scene, f"{name}_bridge.json")):
            name = f"{t['trial']}_k{round(kq * 100):03d}"
        return name

    def run(self, text, course, strict=False):
        q = self.instr.ask(text)
        out = dict(instruction=text, sem=q, go=False, strategy=None, clip=None, z_table=None, overridden=False, why="")
        if q["cls"] == "reject":
            out["why"] = "instruction not understood as a command for this course"
            return out
        d = self.router.route(course, {"jump": "S", "vault": "L", "either": ""}[q["cls"]], strict)
        out["judge"] = d["judge"]
        if not d["strategy"]:
            out["why"] = d["why"]
            return out
        c = self.clip(d["trial"])
        out.update(go=True, strategy=NAME[d["strategy"]], clip=c, z_table=os.path.join(self.zdir, f"{c}_z.npy"),
                   overridden=d["overridden"], trial=d["trial"])
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("zdir")
    ap.add_argument("latent")
    ap.add_argument("texts", nargs="+")
    ap.add_argument("--envelope", required=True)
    ap.add_argument("--course", required=True)
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--tag", default="gv1")
    a = ap.parse_args()
    ch = Chain(a.scene, a.zdir, a.latent, a.envelope, a.tag)
    pit, h, near, obs = (float(v) for v in a.course.split(","))
    c = dict(pit=pit, h=h, near=near, obs=obs)
    print(f"course: pit {pit:.2f} m, obstacle {h:.2f} m high, start -> pit {near:.2f} m, start -> obstacle {obs:.2f} m")
    for t in a.texts:
        r = ch.run(t, c, a.strict)
        p = r["sem"]["p"]
        print(f"\"{t}\"\n   instruction: {r['sem']['cls']}  (P jump {p['jump']:.2f}, vault {p['vault']:.2f}, either {p['either']:.2f}, reject {p['reject']:.2f})")
        for z, j in (r.get("judge") or {}).items():
            print(f"   {NAME[z]:5s}: {'feasible' if j['feasible'] else 'not feasible'} (validated success {j['p_succ'] * 100:.0f} %, "
                  f"leg saturation {j['p_leg'] * 100:.0f} %)" + (f"  <- {j['why']}" if j["why"] else ""))
        if r["go"]:
            print(f"   -> GO: {r['strategy']} with {r['clip']} ({os.path.basename(r['z_table'])}, exists {os.path.exists(r['z_table'])})"
                  + ("   [instruction overridden by the course]" if r["overridden"] else ""))
        else:
            print(f"   -> REFUSE: {r['why']}")


if __name__ == "__main__":
    main()
