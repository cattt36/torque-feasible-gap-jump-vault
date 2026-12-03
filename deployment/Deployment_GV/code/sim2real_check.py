"""Offline transport checks or read-only live checks. Neither mode publishes motor commands."""
import argparse
import importlib.util
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from g1_hardware import G1Transport, HardwareConfig, MotorWriter, NativeSDK
from loco_switch import PDCommand
from sdk2_g1_example import SDK_JOINTS

ROOT = Path(__file__).resolve().parents[1]


class FakeSDK:
    """In-memory transport; no SDK import, sockets, DDS, mode RPC or physical robot."""
    def __init__(self):
        self.callbacks = {}
        self.published = []
        self.pub_created = 0
        self.release_calls = 0
        self.mode = "sport"
        self.release_code = 0
        self.check_code = 0
        self.stuck = False
        self.write_ok = True
        self.crc = SimpleNamespace(Crc=lambda cmd: 123)

    def subscribe(self, topic, kind, callback):
        self.callbacks[kind] = callback
        return SimpleNamespace(Close=lambda: None)

    def make_command(self):
        return SimpleNamespace(motor_cmd=[SimpleNamespace() for _ in range(35)])

    def publisher(self, topic):
        self.pub_created += 1
        def write(cmd):
            self.published.append(dict(tau=[m.tau for m in cmd.motor_cmd],
                                       time=time.monotonic(),
                                       gains=[(m.kp,m.kd,m.q,m.dq) for m in cmd.motor_cmd],
                                       modes=[m.mode for m in cmd.motor_cmd], crc=cmd.crc,
                                       mode_machine=cmd.mode_machine))
            return self.write_ok
        return SimpleNamespace(Write=write, Close=lambda: None)

    def mode_client(self):
        return self

    def CheckMode(self):
        return self.check_code, {"name": self.mode}

    def ReleaseMode(self):
        self.release_calls += 1
        if not self.stuck and self.release_code == 0:
            self.mode = ""
        return self.release_code


class Rig:
    def __init__(self, cfg, names, effort):
        self.t, self.feed_low, self.feed_odom = 0., True, True
        self.sdk = FakeSDK()
        self.msg = SimpleNamespace(
            motor_state=[SimpleNamespace(q=.01*i, dq=.1, tau_est=0.) for i in range(29)],
            imu_state=SimpleNamespace(quaternion=[1.,0,0,0], gyroscope=[0.,0,0],
                                      accelerometer=[0.,0,9.81]), mode_machine=5, wireless_remote=bytes(40))
        self.odom = SimpleNamespace(position=[0.,0,.8], imu_state=SimpleNamespace(quaternion=[1.,0,0,0]))
        self.robot = G1Transport(names, effort, cfg, self.sdk, clock=lambda: self.t, sleep=self.sleep)

    def sleep(self, duration):
        end = self.t+duration
        while self.t < end:
            self.t = min(end, self.t+.002)
            if self.feed_low:
                self.sdk.callbacks["lowstate"](self.msg)
            if self.feed_odom:
                self.sdk.callbacks["odom"](self.odom)


def offline(cfg, meta):
    results = []
    from operator_controls import load_profile,map_input,BUTTON_BITS,REMOTE_ESTOP_BUTTON
    sim_profile=load_profile(ROOT/'config/sim2sim.json','sim')
    real_profile=load_profile(ROOT/'config/sim2real.json','real')
    assert sim_profile['controls']=={'mode':'automatic'}
    try:
        load_profile(ROOT/'config/sim2real.json','sim')
    except ValueError:
        pass
    else:
        raise AssertionError('Hardware profile must not be accepted for sim2sim')
    assert [map_input(k,real_profile['controls']['remote']) for k in ['Start','X','Y','A','Select']]==['s','j','v','d',None]
    assert REMOTE_ESTOP_BUTTON == 'A' and BUTTON_BITS['A'] == 8
    import tempfile
    for bad in ({'Start':'stand','Select':'stop'}, {'A':'stop','Select':'stop'}):
        prof=json.loads((ROOT/'config/sim2real.json').read_text()); prof['controls']['remote']=bad
        with tempfile.NamedTemporaryFile('w',suffix='.json',delete=False) as fh: json.dump(prof,fh)
        try: load_profile(fh.name,'real')
        except ValueError: pass
        else: raise AssertionError(f'Profile without A as sole remote stop must be rejected: {bad}')
        finally: Path(fh.name).unlink()
    results.append('Separate sim/real profiles; Start/X/Y/A map to stand/jump/vault/stop; Select unbound; A must be the only remote stop')
    manual_profile=load_profile(ROOT/'config/sim2sim_gamepad.json','sim')
    assert manual_profile['controls']['remote']==real_profile['controls']['remote']
    assert manual_profile['controls']['keyboard']==real_profile['controls']['keyboard']
    import gamepad
    for layout in gamepad.LAYOUTS.values():
        assert {'Start','X','Y','A','Select'} <= set(layout['buttons'].values())
    pad=object.__new__(gamepad.Gamepad)
    import threading
    pad.buttons=gamepad.LAYOUTS['logitech_directinput']['buttons']; pad.lock=threading.Lock()
    pad.presses,pad.held=[],set(); stops=[]
    pad.stop_button,pad.on_stop=REMOTE_ESTOP_BUTTON,stops.append
    a_idx={v:k for k,v in pad.buttons.items()}
    pad.feed(gamepad.JS_BUTTON|gamepad.JS_INIT,a_idx['X'],1)   # held at open: not a press
    assert pad.take_presses()==[]
    pad.feed(gamepad.JS_BUTTON,a_idx['X'],1); pad.feed(gamepad.JS_BUTTON,a_idx['X'],0)
    pad.feed(gamepad.JS_BUTTON,a_idx['Start'],1); pad.feed(gamepad.JS_BUTTON,a_idx['Start'],1)
    assert pad.take_presses()==['Start'] and stops==[]
    pad.feed(gamepad.JS_BUTTON|gamepad.JS_INIT,a_idx['A'],1)   # A held at open still latches stop
    assert stops==['A']
    results.append('Manual sim2sim gamepad profile uses the same Start/X/Y/A + keyboard bindings as sim2real; '
                   'Logitech D/X layouts decode rising edges, A latches stop')
    names, effort = meta["joint_names"], np.array(meta["effort_limit"])
    def new():
        return Rig(cfg, names, effort)
    def expect_failure(fn):
        try:
            fn()
        except (RuntimeError, ValueError):
            return
        raise AssertionError("Failure was expected")

    buttons=new()
    for name in ('Start','X','Y'):
        raw=bytearray(40)
        raw[2:4]=(1 << BUTTON_BITS[name]).to_bytes(2,'little')
        buttons.msg.wireless_remote=bytes(raw)
        buttons.sleep(.006)
        assert buttons.robot.take_remote_presses()==[name]
        buttons.sleep(.006)
        assert buttons.robot.take_remote_presses()==[]
    results.append('Unitree Start/X/Y are rising-edge commands; holding a button does not repeat')

    rig = new()
    report = rig.robot.observe()
    assert report["passed"] and rig.sdk.pub_created == 0 and rig.sdk.release_calls == 0
    expect_failure(lambda: rig.robot.send(np.zeros(29)))
    results.append("Read-only subscribe creates no publisher and never releases motion mode")

    remote = new()
    raw = bytearray(40)
    raw[2:4] = (1 << 3).to_bytes(2, "little")
    remote.msg.wireless_remote = bytes(raw)
    remote.sleep(.002)
    assert not remote.robot.remote_stop.is_set()
    raw[2:4] = (1 << 8).to_bytes(2, "little")
    remote.msg.wireless_remote = bytes(raw)
    remote.sleep(.002)
    assert remote.robot.remote_stop.is_set()
    remote.msg.wireless_remote = bytes(40)
    remote.sleep(.002)
    assert remote.robot.remote_stop.is_set()
    expect_failure(remote.robot.acquire)
    assert remote.sdk.pub_created == 0
    results.append("A (bit 8), not Select (bit 3), latches on press and blocks arming after release")

    rig.robot.acquire()
    assert rig.sdk.pub_created == 1 and rig.sdk.release_calls == 1
    tau = np.arange(29.)*10
    rig.robot.send(tau)
    sent = rig.sdk.published[-1]
    for i,n in enumerate(names):
        assert sent["tau"][SDK_JOINTS.index(n)] == min(tau[i], effort[i])
    assert sent["gains"] == [(0.,0.,0.,0.)]*35
    assert sent["modes"] == [1]*29+[0]*6 and sent["crc"] == 123
    results.append("29 SDK joint mapping, pure torque fields, second effort clip, unused motors and CRC")

    reverse = Rig(cfg, list(reversed(names)), effort[::-1])
    reverse.robot.observe()
    reverse.robot.acquire()
    np.testing.assert_allclose(reverse.robot.state().q, [.01*SDK_JOINTS.index(n) for n in reversed(names)])
    reverse.robot.send(tau[::-1])
    np.testing.assert_equal(reverse.sdk.published[-1]["tau"], sent["tau"])
    results.append("Permuted policy joint order maps to the same SDK motor commands")

    for failure in ("check", "release", "stuck", "odom", "cancel"):
        broken = new()
        broken.robot.observe()
        if failure == "check": broken.sdk.check_code = 1
        if failure == "release": broken.sdk.release_code = 1
        if failure == "stuck": broken.sdk.stuck = True
        if failure == "odom": broken.feed_odom = False
        expect_failure(lambda: broken.robot.acquire(cancelled=lambda: failure == "cancel"))
        assert not broken.robot.owned and broken.sdk.pub_created == 0
        assert broken.sdk.release_calls <= cfg.release_attempts
    results.append("RPC error, failed/stuck release, lost odometry and cancelled startup cannot arm")

    cmd = PDCommand(np.ones(29), np.ones(29)*40, np.ones(29)*2, effort)
    writer = MotorWriter(rig.robot, clock=lambda: rig.t)
    writer.update(cmd, True)
    writer.once()
    assert not writer.fault.is_set()
    rig.sleep(.102)  # sensor callbacks continue; policy stops updating
    writer.once()
    assert writer.fault.is_set() and "Policy watchdog" in writer.reason
    np.testing.assert_allclose(rig.sdk.published[-1]["tau"][:29], -.2)
    writer.update(cmd, True)
    writer.once()
    np.testing.assert_allclose(rig.sdk.published[-1]["tau"][:29], -.2)
    results.append("Policy stall produces fresh-feedback damping; fault cannot be cleared by new targets")

    rig.feed_low = False
    rig.sleep(.052)
    writer.once()
    np.testing.assert_equal(rig.sdk.published[-1]["tau"], np.zeros(35))
    results.append("Stale motor feedback produces zero torque, never damping based on stale velocity")

    rig = new()
    rig.robot.observe()
    rig.robot.acquire()
    writer = MotorWriter(rig.robot, clock=lambda: rig.t)
    writer.update(cmd, True)
    writer.trip("operator stop")
    writer.once()
    np.testing.assert_allclose(rig.sdk.published[-1]["tau"][:29], -.2)
    results.append("Operator stop reaches motor writer without another policy tick")

    rig.sdk.write_ok = False
    writer.once()
    assert writer.errors == 1
    rig.sdk.write_ok = True
    rig.msg.imu_state.quaternion = [np.nan,0,0,0]
    rig.sleep(.002)
    expect_failure(rig.robot.state)
    writer.once()
    np.testing.assert_equal(rig.sdk.published[-1]["tau"], np.zeros(35))
    results.append("Rejected DDS writes and nonfinite IMU data latch faults")

    return dict(passed=True, checks=results, scope="In-memory fake SDK only; no hardware/network",
                native_sdk_installed=importlib.util.find_spec("unitree_sdk2py") is not None)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("offline", "read-only"), default="offline")
    ap.add_argument("--iface")
    ap.add_argument("--seconds", type=float, default=5.)
    ap.add_argument("--expect-estop-button", action="store_true",
                    help="Read-only: press the remote A button during observation to verify the actual button path")
    ap.add_argument("--config", default=str(ROOT/"config/real_g1.json"))
    ap.add_argument("--out", default=str(ROOT/"logs/sim2real_check.json"))
    args = ap.parse_args()
    if args.expect_estop_button and args.mode != "read-only":
        ap.error("--expect-estop-button requires --mode read-only")
    cfg = HardwareConfig.load(args.config)
    meta = json.loads((ROOT/"models/z29f/policy_meta.json").read_text())
    result = {"passed": False, "mode": args.mode}
    robot = None
    try:
        if args.mode == "offline":
            result.update(offline(cfg, meta))
        else:
            if not args.iface:
                ap.error("--iface is required for read-only live checks")
            sdk = NativeSDK(args.iface, cfg)
            robot = G1Transport(meta["joint_names"], meta["effort_limit"], cfg, sdk)
            if args.expect_estop_button:
                print(f"Press remote A (emergency stop) within {args.seconds:g}s; read-only, no motor commands.", flush=True)
            result.update(robot.observe(args.seconds))
            if args.expect_estop_button:
                result["passed"] = bool(result["remote_estop_latched"]
                                        and result["lowstate_hz"] >= cfg.lowstate_min_hz
                                        and result["odom_hz"] >= cfg.odom_min_hz)
                result["expected_estop_button_detected"] = result["remote_estop_latched"]
            result["scope"] = "Read-only subscriptions; no publisher and no motion-mode RPC"
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if robot is not None:
            robot.close()
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print(f"Report: {path}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
