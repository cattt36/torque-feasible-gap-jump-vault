"""Check of the Unitree onboard odometry before the GapJumpVault runs.  READ ONLY: subscribes, sends no
command, does not change the robot mode.

  python odom_check.py <network interface> [--secs 15]

Prints twice a second, for rt/odommodestate (~500 Hz) and rt/lf/odommodestate (~20 Hz): message rate, position
[m] and yaw [deg] of the robot in the odometry frame, and the displacement since the start of the script.

Three checks (README sec. 3):
  1. normal mode (robot standing with the Unitree controller): both topics published?  Walk the robot straight
     ahead 5 m with the remote and compare the printed displacement with the tape (error should be < 5 cm per 5 m).
  2. low-level / debug mode (robot hanging on the rope, motion control released, e.g. L2+R2): is rt/odommodestate
     still published at >= 50 Hz?  If not, the Unitree odometry cannot be used for the runs.
  3. same mode, push the hanging robot 1 m along the runway: does x change?  (It may not while the feet are off the
     ground: the estimate may use the leg contacts.)  sdk2_g1_example.py repeats check 2 at every start.
"""
import argparse
import threading
import time

import numpy as np


def yaw_of(q):
    w, x, y, z = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


class Tap:
    def __init__(self, topic, msg_type):
        from unitree_sdk2py.core.channel import ChannelSubscriber
        self.topic, self.lock = topic, threading.Lock()
        self.n, self.pos, self.yaw, self.p0 = 0, None, None, None
        self.sub = ChannelSubscriber(topic, msg_type)
        self.sub.Init(self.on_msg, 10)

    def on_msg(self, msg):
        p = np.array(msg.position, float)
        q = np.array(msg.imu_state.quaternion, float)
        yaw = yaw_of(q / np.linalg.norm(q)) if np.linalg.norm(q) > 0.5 else float(msg.imu_state.rpy[2])
        with self.lock:
            self.n += 1
            self.pos, self.yaw = p, yaw
            if self.p0 is None:
                self.p0 = p.copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("iface")
    ap.add_argument("--secs", type=float, default=15.0)
    a = ap.parse_args()
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_
    ChannelFactoryInitialize(0, a.iface)
    taps = [Tap("rt/odommodestate", SportModeState_), Tap("rt/lf/odommodestate", SportModeState_)]
    last = [0 for _ in taps]
    t_end = time.monotonic() + a.secs
    while time.monotonic() < t_end:
        time.sleep(0.5)
        row = []
        for i, t in enumerate(taps):
            with t.lock:
                hz, last[i] = (t.n - last[i]) / 0.5, t.n
                if t.pos is None:
                    row.append(f"{t.topic}: no message")
                else:
                    d = t.pos - t.p0
                    row.append(f"{t.topic}: {hz:4.0f} Hz  pos {t.pos[0]:+7.3f} {t.pos[1]:+7.3f} {t.pos[2]:+6.3f}  "
                               f"yaw {np.degrees(t.yaw):+6.1f}  moved x {d[0]:+6.3f} y {d[1]:+6.3f} "
                               f"(|xy| {np.hypot(d[0], d[1]):.3f})")
        print(" | ".join(row), flush=True)
    hi = taps[0]
    print("\nresult:", "rt/odommodestate published" if hi.n else "rt/odommodestate NOT published in this mode",
          f"({hi.n / a.secs:.0f} Hz mean)")


if __name__ == "__main__":
    main()
