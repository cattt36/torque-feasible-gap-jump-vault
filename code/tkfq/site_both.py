"""Site layouts on which router r3 finds BOTH strategies feasible (the "instruction decides" demo).

  python site_both.py <library scene dir> <z table dir> <envelope_r3.json> [--thick 0.306]

For pit (mat) lengths and obstacle heights of interest: scan start -> mat near edge and mat far edge -> obstacle front
face on a 5 cm grid, list the range where jump and vault are both feasible and the most central layout (largest
square of feasible grid points around it = placement tolerance).
"""
import argparse

import numpy as np

import router3 as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("zdir")
    ap.add_argument("envelope")
    ap.add_argument("--thick", type=float, default=0.306)
    a = ap.parse_args()
    r = R.Router(a.scene, a.zdir, a.envelope)
    for pit in (0.80, 0.90, 1.00, 1.15):
        for h in (0.60, 0.65, 0.70, 0.75, 0.80):
            ok = {}
            for near in np.arange(1.6, 3.81, 0.05):
                for gap in np.arange(4.2, 6.21, 0.05):
                    c = dict(pit=pit, h=h, near=float(near), obs=float(near + pit + gap + a.thick / 2))
                    j = r.route(c)["judge"]
                    ok[round(float(near), 2), round(float(gap), 2)] = (j["S"]["feasible"], j["L"]["feasible"])
            j = r.route(dict(pit=pit, h=h, near=2.2, obs=2.2 + pit + 5.0 + a.thick / 2))["judge"]
            env = (f"envelope: jump {j['S']['p_succ'] * 100:.0f} % / leg {j['S']['p_leg'] * 100:.0f} %, "
                   f"vault {j['L']['p_succ'] * 100:.0f} % / leg {j['L']['p_leg'] * 100:.0f} %")
            both = {k for k, v in ok.items() if v[0] and v[1]}
            nj, nv = sum(v[0] for v in ok.values()), sum(v[1] for v in ok.values())
            if not both:
                print(f"pit {pit:.2f} m, box {h:.2f} m: no layout with both ({env}; grid points jump {nj}, vault {nv})")
                continue

            def margin(q):
                m = 0
                while all((round(q[0] + i * 0.05, 2), round(q[1] + k * 0.05, 2)) in both
                          for i in range(-m - 1, m + 2) for k in range(-m - 1, m + 2)):
                    m += 1
                return m

            b = np.array(sorted(both))
            cm = max(sorted(both), key=margin)
            print(f"pit {pit:.2f} m, box {h:.2f} m: both feasible on {len(both)} grid points ({env}); start -> mat "
                  f"{b[:, 0].min():.2f}-{b[:, 0].max():.2f} m, mat -> box face {b[:, 1].min():.2f}-{b[:, 1].max():.2f} m; "
                  f"most central: start -> mat {cm[0]:.2f} m, mat -> box face {cm[1]:.2f} m (placement tolerance +-{margin(cm) * 5} cm)")


if __name__ == "__main__":
    main()
