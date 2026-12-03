"""Robustness re-validation: per scene 1 nominal + N perturbed runs (fixed seeds, reproducible)."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import contextlib
import io
import json
import multiprocessing
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def run_trial(job):
    import run_loco_gv
    args = SimpleNamespace(robojudo=str(run_loco_gv.ROBOJUDO), preset=job["preset"], loco="wo_gait",
                           seconds=70., viewer=False, seed=job["seed"], placement_jitter=job["jitter"],
                           friction_scale=job["friction"], latency=job["latency"])

    class SummaryLog:
        def append(self, *args): pass

        def save(self, core, summary):
            self.result = {**job, **summary, "mode": core.mode, "reason": core.reason,
                           "transitions": core.transitions, "selected_key": core.selected_key}
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        core = run_loco_gv.setup(args)
        log = SummaryLog()
        run_loco_gv.simulate(core, args, log)
        return log.result


def wilson(k, n):
    z = 1.96
    p = k/n
    center = (p+z*z/(2*n))/(1+z*z/n)
    radius = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [float(center-radius), float(center+radius)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default=str(ROOT/"logs/revalidation.json"))
    args = ap.parse_args()
    if args.trials < 1 or args.workers < 1:
        ap.error("trials and workers must be positive")
    jobs = []
    for preset in ("C1", "C3"):
        jobs.append(dict(preset=preset, seed=0, jitter=0., friction=1., latency=0., group="nominal"))
        for seed in range(args.trials):
            rng = np.random.default_rng(seed+1130)
            jobs.append(dict(preset=preset, seed=seed, jitter=.02, friction=float(rng.uniform(.9, 1.1)),
                             latency=float(rng.choice([0., .02])), group="perturbed"))
    rows = []
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for f in as_completed([pool.submit(run_trial, j) for j in jobs]):
            row = f.result()
            rows.append(row)
            print(f"{len(rows)}/{len(jobs)} {row['preset']} {row['group']} seed={row['seed']} "
                  f"success={row['success']} {row['failure']}", flush=True)
    summary = {}
    for preset in ("C1", "C3"):
        subset = [r for r in rows if r["preset"] == preset and r["group"] == "perturbed"]
        k = sum(r["success"] for r in subset)
        nominal = next(r for r in rows if r["preset"] == preset and r["group"] == "nominal")
        summary[preset] = dict(successes=k, trials=len(subset), rate=k/len(subset), wilson_95=wilson(k, len(subset)),
                               returned_to_loco=sum(r["returned_to_loco_5s"] for r in subset),
                               max_torque_ratio=max(r["max_torque_ratio"] for r in subset),
                               nominal_success=nominal["success"])
    report = dict(summary=summary, rows=rows,
                  design="Fixed nominal map; actual box/mat XY ±2 cm, friction 0.9–1.1x, proprioceptive delay "
                         "0 or 20 ms (seeded). Ideal current external pose.",
                  success_criterion="No fall/stop or mat contact; complete GV and 5 s returned loco; "
                                    "final pelvis x > nominal box centre + 0.3 m.",
                  limitations="Simulation only, not a real-world success rate. Initial RAMP supported.")
    path.write_text(json.dumps(report, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Report: {path}", flush=True)


if __name__ == "__main__":
    main()
