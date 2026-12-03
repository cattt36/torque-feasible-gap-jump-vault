"""GapJumpVault on the Unitree G1 (29 DoF), low-level torque control with unitree_sdk2py -- REFERENCE implementation
.  Written against the unitree_sdk2py G1 low-level example (rt/lowcmd, rt/lowstate, unitree_hg IDL); NOT
run on a robot yet: go through the bench test of the README (robot hanging, sec. 5) before the first run.

  python sdk2_g1_example.py <network interface> --plan plan.json [--model ../models/z29f] [--pose ext|gv]

Threads:
  lowstate callback (500 Hz): latest joint state + IMU, IMU velocity increments for the odometry
  torque loop      (500 Hz): tau = Runner.torque(q, dq) (explicit PD on the latest policy target, |tau| <= effort limit),
                             sent as pure torque: q = dq = kp = kd = 0, tau = tau
  policy loop       (50 Hz): Runner.step(state) -> new target; stop rule / end of the motion -> damping
Phases (keyboard on the operator PC):
  [s] stand up: 3 s ramp from the current pose to the frame-0 pose of the planned motion (policy PD gains), then hold
  [g] go: takeover, the policy holds the frame-0 pose for the hold time and then runs the motion
  [d] damping at any time (also automatic on a stop condition and 1.5 s after the end of the motion)
External pose (--pose ext, REQUIRED for the real runs, sec. 3 of the README): get_ext_pose() returns the position [3]
and yaw [rad] of the robot in the fixed frame of an external odometry, at >= 50 Hz with <= 40 ms latency.  The runtime
converts it to the course frame at the takeover (only the change since the takeover is used).
connected to the Unitree onboard odometry (UnitreeOdom: unitree_go SportModeState_ on rt/odommodestate,
~500 Hz; check it first with odom_check.py, it may stop when the built-in motion control is released).  Guards: no
start without a fresh odometry, damping when it is older than ODOM_MAX_AGE during the run, damping when it departs
from the leg-inertial odometry (run in parallel, logged as pose_gv) by more than ODOM_XCHECK m (frozen odometry).
"""
import argparse
import os
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gv_deploy import GVState  # noqa: E402
from gv_odom import ImuDv, yaw_of  # noqa: E402
from gv_session import Runner  # noqa: E402

ODOM_TOPIC = "rt/odommodestate"   # Unitree onboard odometry, ~500 Hz (rt/lf/odommodestate = 20 Hz, too slow)
ODOM_MAX_AGE = 0.05               # [s] older odometry -> no start / damping during the run
ODOM_XCHECK = 1.0                 # [m] max horizontal difference to the leg-inertial odometry (frozen odometry guard)

# G1 29-DoF motor order of the SDK (unitree_hg LowCmd / LowState motor index)
SDK_JOINTS = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint", "left_ankle_pitch_joint",
    "left_ankle_roll_joint", "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint", "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint", "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint",
    "right_wrist_pitch_joint", "right_wrist_yaw_joint"]


class UnitreeOdom:
    """Unitree onboard odometry: unitree_go SportModeState_ (position [3], imu_state) on rt/odommodestate.
    Subscribe after ChannelFactoryInitialize.  The message stamp is always 0 -> the receive time is used."""

    def __init__(self, topic=ODOM_TOPIC):
        from unitree_sdk2py.core.channel import ChannelSubscriber
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_
        self.topic, self.lock = topic, threading.Lock()
        self.pos, self.yaw, self.t, self.n = None, None, None, 0
        self.sub = ChannelSubscriber(topic, SportModeState_)
        self.sub.Init(self.on_msg, 10)

    def on_msg(self, msg):
        p = np.array(msg.position, float)
        q = np.array(msg.imu_state.quaternion, float)            # w x y z
        yaw = yaw_of(q / np.linalg.norm(q)) if np.linalg.norm(q) > 0.5 else float(msg.imu_state.rpy[2])
        with self.lock:
            self.pos, self.yaw, self.t = p, yaw, time.monotonic()
            self.n += 1

    def age(self):
        with self.lock:
            return np.inf if self.t is None else time.monotonic() - self.t

    def rate(self, secs=1.0):
        n0 = self.n
        time.sleep(secs)
        return (self.n - n0) / secs

    def get(self):
        with self.lock:
            if self.t is None:
                raise RuntimeError(f"no message on {self.topic}")
            age = time.monotonic() - self.t
            if age > ODOM_MAX_AGE:
                raise RuntimeError(f"{self.topic} stale ({age * 1000:.0f} ms)")
            return self.pos.copy(), self.yaw


ODOM = None   # UnitreeOdom, created in G1.__init__ for --pose ext


def get_ext_pose():
    """(pos [3], yaw) of the robot in the frame of the external odometry; raises if missing or stale.
    To use a LiDAR-inertial odometry instead (e.g. FAST-LIO /Odometry), replace the body of this function."""
    return ODOM.get()


class G1:
    def __init__(self, iface, runner: Runner, pose):
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.utils.crc import CRC
        ChannelFactoryInitialize(0, iface)
        try:   # the sport service must not command the motors at the same time
            from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
            msc = MotionSwitcherClient()
            msc.SetTimeout(5.0)
            msc.Init()
            _, res = msc.CheckMode()
            while res["name"]:
                msc.ReleaseMode()
                time.sleep(1.0)
                _, res = msc.CheckMode()
        except Exception as e:  # noqa: BLE001
            print(f"WARNING: motion switcher: {e} -- make sure no other controller is active")
        if pose == "ext":   # after the release: the onboard odometry must still be published in the low-level mode
            global ODOM
            ODOM = UnitreeOdom()
            hz = ODOM.rate(2.0)
            print(f"odometry {ODOM.topic}: {hz:.0f} Hz after the release of the motion control")
            if hz < 50:
                raise SystemExit(f"{ODOM.topic} at {hz:.0f} Hz (< 50) in the low-level mode: the Unitree odometry cannot "
                                 "be used, connect a LiDAR-inertial odometry in get_ext_pose() (README sec. 3)")
        self.r, self.pose = runner, pose
        names = runner.pol.meta["joint_names"]
        self.p2s = np.array([SDK_JOINTS.index(n) for n in names])   # policy index -> SDK motor index
        self.crc = CRC()
        self.cmd = unitree_hg_msg_dds__LowCmd_()
        self.pub = ChannelPublisher("rt/lowcmd", LowCmd_)
        self.pub.Init()
        self.lock = threading.Lock()
        self.ls, self.imu = None, ImuDv()
        self.t_last = None
        self.sub = ChannelSubscriber("rt/lowstate", LowState_)
        self.sub.Init(self.on_state, 10)
        self.mode = "passive"          # passive | stand | run | damp
        self.stand_t0, self.q_from, self.t_end = 0.0, None, None

    # ----------------------------------------------------------------- state
    def on_state(self, msg):
        t = time.monotonic()
        with self.lock:
            self.ls = msg
            q = np.array(msg.imu_state.quaternion, float)          # w x y z
            if self.t_last is not None:
                self.imu.add(q, np.array(msg.imu_state.accelerometer, float), t - self.t_last)
            self.t_last = t

    def joints(self):
        ms = self.ls.motor_state
        q = np.array([ms[i].q for i in self.p2s])
        dq = np.array([ms[i].dq for i in self.p2s])
        tau = np.array([ms[i].tau_est for i in self.p2s])
        return q, dq, tau

    def state(self, take_dv=True, ext=True):
        with self.lock:
            q, dq, tau = self.joints()
            s = GVState(gyro=np.array(self.ls.imu_state.gyroscope, float), quat=np.array(self.ls.imu_state.quaternion, float),
                        q=q, dq=dq, tau=tau, imu_dv=self.imu.take() if take_dv else np.zeros(3))
        if self.pose == "ext" and ext:
            s.ext_pos, s.ext_yaw = get_ext_pose()
        return s

    # ----------------------------------------------------------------- command
    def send(self, tau_policy):
        tau_policy = np.clip(tau_policy, -self.r.eff, self.r.eff)     # second guard, never above the limit
        c = self.cmd
        c.mode_pr = 0
        c.mode_machine = self.ls.mode_machine
        for i in range(29):
            c.motor_cmd[i].mode = 1
            c.motor_cmd[i].q, c.motor_cmd[i].dq, c.motor_cmd[i].kp, c.motor_cmd[i].kd = 0.0, 0.0, 0.0, 0.0
            c.motor_cmd[i].tau = 0.0
        for k, i in enumerate(self.p2s):
            c.motor_cmd[i].tau = float(tau_policy[k])
        c.crc = self.crc.Crc(c)
        self.pub.Write(c)

    def torque_loop(self):
        dt = 0.002
        nxt = time.monotonic()
        while True:
            nxt += dt
            if self.ls is not None and self.mode != "passive":
                with self.lock:
                    q, dq, _ = self.joints()
                if self.mode == "stand":
                    a = min(1.0, (time.monotonic() - self.stand_t0) / 3.0)
                    goal = (1 - a) * self.q_from + a * self.r.q0
                    tau = self.r.stand_torque(q, dq, goal)
                elif self.mode == "run":
                    tau = self.r.torque(q, dq)
                else:
                    tau = self.r.damping(dq)
                self.send(tau)
            time.sleep(max(0.0, nxt - time.monotonic()))

    def policy_loop(self, log):
        dt = self.r.pol.cdt
        nxt = time.monotonic()
        pol = self.r.pol
        # the guard acts only before the box face (the leg odometry drifts in the flight phases of the jump / vault)
        x_face = min([c[0] - h[0] for c, h, mat in pol.boxes if not mat] or [np.inf])
        while self.mode == "run":
            nxt += dt
            try:
                s = self.state()
            except RuntimeError as e:          # odometry missing / stale
                print(f"STOP: {e} -> damping")
                self.mode = "damp"
                break
            out = self.r.step(s)
            if self.pose == "ext":             # frozen-odometry guard: leg-inertial odometry in parallel (logged)
                p_gv, y_gv = pol.odo_gv.update(s.q, s.quat, s.imu_dv, dt, s.gyro, s.tau)
                pol.log.setdefault("pose_gv", []).append(np.r_[p_gv, y_gv])
                pol.log.setdefault("odom_age", []).append(ODOM.age())
                if (out["pose"][0] < x_face - 0.3 and np.hypot(*(p_gv[:2] - out["pose"][:2])) > ODOM_XCHECK
                        and not out["stop"]):
                    out["stop"] = f"odometry departs from the leg odometry by > {ODOM_XCHECK} m"
            if out["stop"]:
                print(f"STOP: {out['stop']} -> damping")
                self.mode = "damp"
            elif out["done"] and self.t_end is None:
                self.t_end = time.monotonic()
            if self.t_end is not None and time.monotonic() - self.t_end > 1.5:
                print("motion done -> damping (switch to the stand controller / take the rope)")
                self.mode = "damp"
            time.sleep(max(0.0, nxt - time.monotonic()))
        self.r.save(log)
        print(f"log -> {log}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("iface")
    ap.add_argument("--plan", default="plan.json")
    ap.add_argument("--model", default=os.path.join(os.path.dirname(HERE), "models", "z29f"))
    ap.add_argument("--pose", default="ext", choices=("ext", "gv"))
    ap.add_argument("--log", default=f"run_{time.strftime('%m%d_%H%M%S')}.npz")
    a = ap.parse_args()
    r = Runner(a.model, a.plan, pose_source=a.pose)
    print(f"plan: {r.plan['strategy']} with {r.plan['clip']}  (pose source {a.pose})")
    g = G1(a.iface, r, a.pose)
    while g.ls is None:
        time.sleep(0.01)
    threading.Thread(target=g.torque_loop, daemon=True).start()
    while True:
        k = input("[s] stand  [g] go  [d] damping  [q] quit > ").strip()
        if k == "s":
            g.q_from, g.stand_t0 = g.state(take_dv=False, ext=False).q, time.monotonic()
            g.mode = "stand"
        elif k == "g":
            if g.mode != "stand" or time.monotonic() - g.stand_t0 < 3.5:
                print("stand up first ([s]) and wait until the ramp is over")
                continue
            if a.pose == "ext" and ODOM.age() > ODOM_MAX_AGE:
                print(f"no fresh odometry on {ODOM.topic} (age {ODOM.age() * 1000:.0f} ms): not starting")
                continue
            g.imu.take()
            r.start(g.state())             # raises if the robot is not in the frame-0 pose
            g.mode = "run"
            threading.Thread(target=g.policy_loop, args=(a.log,), daemon=True).start()
        elif k == "d":
            g.mode = "damp"
        elif k == "q":
            g.mode = "damp"
            time.sleep(0.5)
            break


if __name__ == "__main__":
    main()
