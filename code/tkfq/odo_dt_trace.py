"""time profile of the own-odometry x error on one vault course at 5 ms and 1 ms (gv_shadow)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gv_robust as R
import torch
torch.set_num_threads(4)
name, sc, zd, clip = [c for c in R.courses(10) if c[0].startswith("box81_vault")][0]
z = np.load(f"{zd}/{clip}_z.npy")
for ts in (None, 0.001):
    r = R.sim_for(ts).run(f"{sc}/{clip}_motion.npz", f"{sc}/{clip}_bridge.json", z, rng=np.random.default_rng(0), pose="gv_shadow", record=True, **R.REAL)
    e = r["est"]
    print(f"== dt {ts or 0.005} {name} {clip}")
    for k in range(0, len(e), 5):
        print(f"t {k*0.02:5.2f}  x_true {e[k,4]:+.3f}  dx {e[k,0]-e[k,4]:+.3f}  dy {e[k,1]-e[k,5]:+.3f}  z_true {e[k,6]:.3f}  dz {e[k,2]-e[k,6]:+.3f}")
