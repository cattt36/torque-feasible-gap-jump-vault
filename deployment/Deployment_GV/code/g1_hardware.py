"""G1 SDK2 transport and a single, monitored torque writer; imports SDK only on connect."""
from collections import deque
from dataclasses import asdict, dataclass
import json
import socket
import threading
import time

import numpy as np

from gv_deploy import GVState
from gv_odom import ImuDv, yaw_of
from sdk2_g1_example import SDK_JOINTS
from operator_controls import BUTTON_BITS, REMOTE_ESTOP_BUTTON


@dataclass(frozen=True)
class HardwareConfig:
    domain_id: int = 0
    lowstate_topic: str = "rt/lowstate"
    lowcmd_topic: str = "rt/lowcmd"
    odom_topic: str = "rt/odommodestate"
    lowstate_max_age_s: float = 0.05
    odom_max_age_s: float = 0.05
    policy_max_age_s: float = 0.1
    lowstate_min_hz: float = 400.
    odom_min_hz: float = 50.
    observe_s: float = 2.
    release_attempts: int = 5
    rpc_timeout_s: float = 2.
    motor_dt_s: float = 0.002
    final_damping_s: float = 0.5

    def __post_init__(self):
        if self.domain_id < 0 or self.release_attempts < 1:
            raise ValueError("Invalid DDS domain/release attempts")
        for key, value in asdict(self).items():
            if isinstance(value, float) and (not np.isfinite(value) or value <= 0):
                raise ValueError(f"Invalid {key}")
        if self.motor_dt_s != 0.002:
            raise ValueError("This deployment requires a 500 Hz motor loop")
        if self.odom_max_age_s > 0.05 or self.lowstate_max_age_s > 0.05 or self.policy_max_age_s > 0.1:
            raise ValueError("Hardware watchdogs may not exceed deployment limits")

    @classmethod
    def load(cls, path):
        with open(path) as stream:
            return cls(**json.load(stream))


class NativeSDK:
    def __init__(self, iface, cfg):
        if iface not in dict((name, idx) for idx, name in socket.if_nameindex()):
            raise ValueError(f"Network interface not found: {iface}")
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.utils.crc import CRC
        from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient

        ChannelFactoryInitialize(cfg.domain_id, iface)
        self.subscriber_class, self.publisher_class = ChannelSubscriber, ChannelPublisher
        self.types = {"lowstate": LowState_, "odom": SportModeState_, "lowcmd": LowCmd_}
        self.make_command = unitree_hg_msg_dds__LowCmd_
        self.crc = CRC()
        self.client_class = MotionSwitcherClient
        self.cfg = cfg

    def subscribe(self, topic, kind, callback):
        sub = self.subscriber_class(topic, self.types[kind])
        sub.Init(callback, 10)
        return sub

    def publisher(self, topic):
        pub = self.publisher_class(topic, self.types["lowcmd"])
        pub.Init()
        return pub

    def mode_client(self):
        client = self.client_class()
        client.SetTimeout(self.cfg.rpc_timeout_s)
        client.Init()
        return client


class G1Transport:
    def __init__(self, joint_names, effort, cfg, sdk, clock=time.monotonic, sleep=time.sleep):
        if len(joint_names) != 29 or set(joint_names) != set(SDK_JOINTS):
            raise ValueError("Expected exactly the G1 29 SDK joints")
        self.eff = np.asarray(effort, float).copy()
        if self.eff.shape != (29,) or not np.isfinite(self.eff).all() or np.any(self.eff <= 0):
            raise ValueError("Invalid effort limits")
        self.p2s = [SDK_JOINTS.index(n) for n in joint_names]
        self.cfg, self.sdk, self.clock, self.sleep = cfg, sdk, clock, sleep
        self.lock = threading.Lock()
        self.low = self.odom = None
        self.low_stamp = self.odom_stamp = None
        self.low_count = self.odom_count = 0
        self.input_error = ""
        self.remote_stop = threading.Event()
        self.remote_buttons = 0
        self.remote_presses = deque(maxlen=64)
        self.imu = ImuDv()
        self.pub = self.cmd = None
        self.owned = False
        self.resources = []
        self.resources.append(sdk.subscribe(cfg.lowstate_topic, "lowstate", self.on_lowstate))
        self.resources.append(sdk.subscribe(cfg.odom_topic, "odom", self.on_odom))

    @staticmethod
    def vector(value, size, name):
        a = np.asarray(value, float)
        if a.shape != (size,) or not np.isfinite(a).all():
            raise ValueError(f"Invalid {name}")
        return a.copy()

    def on_lowstate(self, msg):
        try:
            # Same Unitree packet layout as RoboJuDo's unitreeRemoteController:
            # little-endian uint16 at bytes 2:4, bit 8 = A (REMOTE_ESTOP_BUTTON). Latch on press, not release.
            # Any combination containing A (e.g. L2+A) also latches.
            remote = bytes(msg.wireless_remote)
            if len(remote) < 4:
                raise ValueError("Invalid wireless remote packet")
            mask = int.from_bytes(remote[2:4], "little")
            if mask & (1 << BUTTON_BITS[REMOTE_ESTOP_BUTTON]):
                self.remote_stop.set()
            with self.lock:
                rising = mask & ~self.remote_buttons
                self.remote_presses.extend(name for name,bit in BUTTON_BITS.items() if rising & (1 << bit))
                self.remote_buttons = mask
            now = self.clock()
            quat = self.vector(msg.imu_state.quaternion, 4, "IMU wxyz")
            norm = np.linalg.norm(quat)
            if not .9 < norm < 1.1:
                raise ValueError("Invalid IMU quaternion norm")
            quat /= norm
            gyro = self.vector(msg.imu_state.gyroscope, 3, "gyro")
            acc = self.vector(msg.imu_state.accelerometer, 3, "acceleration")
            if len(msg.motor_state) < 29:
                raise ValueError("Fewer than 29 motor states")
            values = [self.vector([getattr(msg.motor_state[i], attr) for i in self.p2s], 29, attr)
                      for attr in ("q", "dq", "tau_est")]
            with self.lock:
                if self.low_stamp is not None:
                    dt = now-self.low_stamp
                    if 0 < dt <= self.cfg.lowstate_max_age_s:
                        self.imu.add(quat, acc, dt)
                self.low = (*values, quat, gyro, int(msg.mode_machine))
                self.low_stamp = now
                self.low_count += 1
        except Exception as exc:
            with self.lock:
                self.input_error = f"lowstate: {exc}"

    def on_odom(self, msg):
        try:
            pos = self.vector(msg.position, 3, "odometry position")
            quat = self.vector(msg.imu_state.quaternion, 4, "odometry quaternion")
            norm = np.linalg.norm(quat)
            if not .9 < norm < 1.1:
                raise ValueError("Invalid odometry quaternion norm")
            with self.lock:
                self.odom = (pos, yaw_of(quat/norm))
                self.odom_stamp = self.clock()
                self.odom_count += 1
        except Exception as exc:
            with self.lock:
                self.input_error = f"odometry: {exc}"

    def ages(self):
        with self.lock:
            now = self.clock()
            return (float("inf") if self.low_stamp is None else now-self.low_stamp,
                    float("inf") if self.odom_stamp is None else now-self.odom_stamp)

    def state(self):
        with self.lock:
            now = self.clock()
            if self.input_error:
                raise RuntimeError(self.input_error)
            if self.low_stamp is None or now-self.low_stamp > self.cfg.lowstate_max_age_s:
                raise RuntimeError("Lowstate missing or stale")
            if self.odom_stamp is None or now-self.odom_stamp > self.cfg.odom_max_age_s:
                raise RuntimeError("Odometry missing or stale")
            q, dq, tau, quat, gyro, _ = self.low
            pos, yaw = self.odom
            return GVState(gyro.copy(), quat.copy(), q.copy(), dq.copy(), tau.copy(),
                           self.imu.take(), pos.copy(), yaw, now)

    def feedback(self):
        with self.lock:
            if self.low is None:
                return None, None, float("inf")
            return self.low[0].copy(), self.low[1].copy(), self.clock()-self.low_stamp

    def take_remote_presses(self):
        with self.lock:
            presses=list(self.remote_presses)
            self.remote_presses.clear()
            return presses

    def observe(self, seconds=None, cancelled=lambda: False):
        duration = self.cfg.observe_s if seconds is None else seconds
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError("Observation duration must be positive")
        start = self.clock()
        deadline = start+duration
        with self.lock:
            n0, o0 = self.low_count, self.odom_count
        while self.clock() < deadline:
            if cancelled():
                raise RuntimeError("Startup cancelled")
            self.sleep(max(0., min(.02, deadline-self.clock())))
        elapsed = self.clock()-start
        state = self.state()
        with self.lock:
            hz, ohz = (self.low_count-n0)/elapsed, (self.odom_count-o0)/elapsed
        result = dict(lowstate_hz=hz, odom_hz=ohz, quaternion_wxyz=state.quat.tolist(),
                      position=state.ext_pos.tolist(), joint_count=len(state.q),
                      mode_machine=self.low[-1], remote_estop_button=REMOTE_ESTOP_BUTTON,
                      remote_estop_latched=self.remote_stop.is_set(),
                      passed=bool(hz >= self.cfg.lowstate_min_hz and ohz >= self.cfg.odom_min_hz
                                  and not self.remote_stop.is_set()))
        return result

    def acquire(self, cancelled=lambda: False):
        if self.owned:
            raise RuntimeError("Control ownership already acquired")
        client = self.sdk.mode_client()
        for attempt in range(self.cfg.release_attempts+1):
            if cancelled() or self.remote_stop.is_set():
                raise RuntimeError("Startup cancelled")
            code, mode = client.CheckMode()
            if code != 0 or not isinstance(mode, dict) or "name" not in mode:
                raise RuntimeError(f"Cannot verify motion mode: {code}, {mode}")
            if not mode["name"]:
                break
            if attempt == self.cfg.release_attempts:
                raise RuntimeError("Motion mode remained active after bounded release attempts")
            result = client.ReleaseMode()
            status = result[0] if isinstance(result, tuple) else result
            if status != 0:
                raise RuntimeError(f"ReleaseMode failed: {result}")
            self.sleep(.2)
        report = self.observe(cancelled=cancelled)
        if not report["passed"]:
            raise RuntimeError(f"State/odometry rate insufficient after release: {report}")
        # Verify again after the observation window; never assume success from ReleaseMode alone.
        code, mode = client.CheckMode()
        if (code != 0 or not isinstance(mode, dict) or mode.get("name") != ""
                or cancelled() or self.remote_stop.is_set()):
            raise RuntimeError("Lost exclusive motion mode / startup cancelled")
        self.cmd = self.sdk.make_command()
        self.pub = self.sdk.publisher(self.cfg.lowcmd_topic)
        self.resources.append(self.pub)
        self.owned = True
        return report

    def send(self, tau):
        if not self.owned or self.pub is None:
            raise RuntimeError("No control ownership; refusing motor write")
        torque = self.vector(tau, 29, "motor torque")
        torque = np.clip(torque, -self.eff, self.eff)
        c = self.cmd
        c.mode_pr = 0
        with self.lock:
            c.mode_machine = self.low[-1]
        for motor in c.motor_cmd:
            motor.mode = 0
            motor.q = motor.dq = motor.kp = motor.kd = motor.tau = 0.
        for k, i in enumerate(self.p2s):
            c.motor_cmd[i].mode = 1
            c.motor_cmd[i].tau = float(torque[k])
        c.crc = self.sdk.crc.Crc(c)
        if self.pub.Write(c) is False:
            raise RuntimeError("DDS motor Write failed")

    def close(self):
        self.owned = False
        for resource in reversed(self.resources):
            close = getattr(resource, "Close", None)
            if close is not None:
                close()


class MotorWriter:
    def __init__(self, transport, clock=time.monotonic):
        self.robot, self.cfg, self.clock = transport, transport.cfg, clock
        self.lock = threading.Lock()
        self.fault = threading.Event()
        self.stop = threading.Event()
        self.active, self.command, self.stamp = False, None, 0.
        self.reason = ""
        self.sent, self.errors = 0, 0
        self.periods = deque(maxlen=100000)
        self.last_send = None
        self.max_torque_ratio = 0.
        self.thread = threading.Thread(target=self.run, name="single-motor-writer", daemon=True)

    def trip(self, reason):
        with self.lock:
            if not self.fault.is_set():
                self.reason = reason
            self.fault.set()

    def update(self, command, active):
        with self.lock:
            self.command, self.active, self.stamp = command, active, self.clock()

    def once(self):
        with self.lock:
            active, command, stamp = self.active, self.command, self.stamp
        if not active:
            return
        now = self.clock()
        if self.robot.remote_stop.is_set():
            self.trip(f"Unitree remote {REMOTE_ESTOP_BUTTON} emergency stop")
        q, dq, age = self.robot.feedback()
        _, odom_age = self.robot.ages()
        fresh = (q is not None and np.isfinite(q).all() and np.isfinite(dq).all()
                 and age <= self.cfg.lowstate_max_age_s)
        if not fresh or self.robot.input_error:
            self.trip("Lowstate invalid/stale; zero torque")
        elif odom_age > self.cfg.odom_max_age_s:
            self.trip("Odometry watchdog timeout")
        elif now-stamp > self.cfg.policy_max_age_s:
            self.trip("Policy watchdog timeout")
        if not fresh or self.robot.input_error:
            tau = np.zeros(29)  # do not synthesize damping from stale/nonfinite velocity
        elif self.fault.is_set():
            tau = np.clip(-2.*dq, -self.robot.eff, self.robot.eff)
        else:
            tau = command.torque(q, dq)
        try:
            self.robot.send(tau)
            self.max_torque_ratio = max(self.max_torque_ratio,
                                        float(np.max(np.abs(np.clip(tau, -self.robot.eff, self.robot.eff))
                                                        /self.robot.eff)))
            sent_at = self.clock()
            if self.last_send is not None:
                self.periods.append(sent_at-self.last_send)
            self.last_send = sent_at
            self.sent += 1
        except Exception as exc:
            self.errors += 1
            self.trip(f"Motor write error: {exc}")

    def run(self):
        deadline = self.clock()
        while not self.stop.is_set():
            deadline += self.cfg.motor_dt_s
            try:
                self.once()
            except Exception as exc:
                self.trip(f"Motor loop error: {exc}")
            delay = deadline-self.clock()
            if delay < -self.cfg.motor_dt_s:
                deadline = self.clock()
            self.stop.wait(max(0., delay))

    def close(self):
        self.trip("Shutdown")
        if self.thread.is_alive():
            time.sleep(self.cfg.final_damping_s)
            self.stop.set()
            self.thread.join(timeout=2.)
            if self.thread.is_alive():
                raise RuntimeError("Motor writer did not terminate")

    def report(self):
        periods = np.asarray(self.periods)
        return dict(sent=self.sent, write_errors=self.errors, fault=self.reason,
                    max_torque_ratio=self.max_torque_ratio,
                    observed_hz=float(1/periods.mean()) if len(periods) and periods.mean() > 0 else None,
                    period_p99_ms=float(np.percentile(periods, 99)*1000) if len(periods) else None,
                    max_period_ms=float(periods.max()*1000) if len(periods) else None)
