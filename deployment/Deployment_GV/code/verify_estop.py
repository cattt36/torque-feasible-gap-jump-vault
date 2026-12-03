"""Exercise the real motor loop and real CLI lifecycle against in-memory SDK doubles."""
import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace

import numpy as np

import g1_hardware
from g1_hardware import HardwareConfig, MotorWriter
from loco_switch import PDCommand
from sim2real_check import FakeSDK, Rig, ROOT


def wait_for(predicate, timeout=2.):
    end = time.monotonic()+timeout
    while time.monotonic() < end:
        if predicate():
            return
        time.sleep(.001)
    raise AssertionError("Timed out waiting for stop behavior")


def threaded_checks(meta):
    result = []
    cfg = replace(HardwareConfig(), observe_s=.02, final_damping_s=.03)
    for case in ("operator", "remote_A", "policy_stall", "odom_loss", "lowstate_loss", "invalid_IMU", "DDS_error"):
        rig = Rig(cfg, meta["joint_names"], meta["effort_limit"])
        rig.robot.observe()
        rig.robot.acquire()
        # Ownership tests use a virtual clock; the following motor/feeder loops use actual wall time.
        rig.robot.clock = time.monotonic
        rig.robot.on_lowstate(rig.msg)
        rig.robot.on_odom(rig.odom)
        stop_feed = threading.Event()
        feed_low, feed_odom = threading.Event(), threading.Event()
        feed_low.set()
        feed_odom.set()
        def feed():
            while not stop_feed.is_set():
                if feed_low.is_set(): rig.robot.on_lowstate(rig.msg)
                if feed_odom.is_set(): rig.robot.on_odom(rig.odom)
                stop_feed.wait(.001)
        feeder = threading.Thread(target=feed, daemon=True)
        feeder.start()
        motor = MotorWriter(rig.robot)
        cmd = PDCommand(np.ones(29), np.full(29,40.), np.full(29,2.), rig.robot.eff)
        motor.update(cmd, True)
        motor.thread.start()
        try:
            wait_for(lambda: motor.sent >= 5)
            start_index, trigger = len(rig.sdk.published), time.monotonic()
            if case == "operator": motor.trip("keyboard d")
            if case == "remote_A":
                raw = bytearray(40)
                raw[2:4] = (1 << 8).to_bytes(2, "little")
                rig.msg.wireless_remote = bytes(raw)
            if case == "odom_loss": feed_odom.clear()
            if case == "lowstate_loss": feed_low.clear()
            if case == "invalid_IMU": rig.msg.imu_state.quaternion = [float("nan"),0,0,0]
            if case == "DDS_error": rig.sdk.write_ok = False
            wait_for(motor.fault.is_set)
            expected = 0. if case in ("lowstate_loss", "invalid_IMU") else -.2
            if case == "DDS_error":
                wait_for(lambda: motor.errors >= 1)
                # Broken DDS cannot guarantee a physical stop. Verify damping is attempted on recovery.
                rig.sdk.write_ok = True
            wait_for(lambda: len(rig.sdk.published) > start_index
                     and np.allclose(rig.sdk.published[-1]["tau"][:29], expected))
            stopped = [row for row in rig.sdk.published[start_index:]
                       if np.allclose(row["tau"][:29], expected)]
            response_ms = (stopped[0]["time"]-trigger)*1000
            # A new policy target must not unlock a stop.
            motor.update(cmd, True)
            prior = motor.sent
            wait_for(lambda: motor.sent >= prior+3)
            np.testing.assert_allclose(rig.sdk.published[-1]["tau"][:29], expected)
            result.append(dict(case=case, passed=True, first_stop_attempt_ms=response_ms,
                               output="zero torque" if expected == 0 else "limited damping",
                               transport_delivery_verified=False, reason=motor.reason))
        finally:
            motor.close()
            stop_feed.set()
            feeder.join(timeout=1.)
            rig.robot.close()
    return result


def child(args):
    """Run the actual real() control entry, with fake sensors/motors only."""
    import run_loco_gv
    meta = json.loads((ROOT/"models/z29f/policy_meta.json").read_text())
    stop = threading.Event()
    sdk = FakeSDK()
    rig = Rig(HardwareConfig(), meta["joint_names"], meta["effort_limit"])
    def feed():
        while not stop.is_set():
            if "lowstate" in sdk.callbacks: sdk.callbacks["lowstate"](rig.msg)
            if "odom" in sdk.callbacks: sdk.callbacks["odom"](rig.odom)
            stop.wait(.001)
    feeder = threading.Thread(target=feed, daemon=True)
    feeder.start()
    g1_hardware.NativeSDK = lambda iface, cfg: sdk
    class Core:
        dt = .02
        mode = "PASSIVE"
        reason = ""
        command = PDCommand(np.ones(29), np.full(29,40.), np.full(29,2.), np.array(meta["effort_limit"]))
        r = SimpleNamespace(pol=SimpleNamespace(meta=meta), eff=np.array(meta["effort_limit"]))
        def request(self, command, s, now):
            if command == "s": self.mode = "RAMP"
        def tick(self, *a): pass
        def damp(self, reason, now): self.mode, self.reason = "DAMP", reason
    class Log:
        def append(self, *a): pass
        def save(self, core, summary):
            summary.update(core_mode=core.mode, core_reason=core.reason)
            Path(args.child_report).write_text(json.dumps(summary))
    runtime_args = SimpleNamespace(hardware_config=args.child_config, iface="FAKE", input_mode=args.child_input,
                                   config=str(ROOT/'config/sim2real.json'))
    try:
        code = run_loco_gv.real(Core(), runtime_args, Log())
    finally:
        stop.set()
        feeder.join(timeout=1.)
        Path(args.child_report+".writes").write_text(json.dumps([
            {"time": row["time"], "tau": row["tau"][:29]} for row in sdk.published]))
    return code


def process_checks():
    results = []
    with tempfile.TemporaryDirectory(prefix="gv-estop-") as directory:
        root = Path(directory)
        config = root/"hardware.json"
        config.write_text(json.dumps(asdict(replace(HardwareConfig(), observe_s=.1))))
        for case in ("d", "q", "EOF", "SIGINT", "SIGTERM", "SIGHUP", "single_key_d", "single_key_q"):
            report = root/f"{case}.json"
            keys = case.startswith("single_key")
            master = slave = None
            if keys:
                import pty
                master, slave = pty.openpty()
            command = [sys.executable, __file__, "--child-report", str(report), "--child-config", str(config),
                       "--child-input", "keys" if keys else "line"]
            proc = subprocess.Popen(command, stdin=slave if keys else subprocess.PIPE,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0)
            if slave is not None: os.close(slave)
            output = bytearray()
            def until(marker):
                end = time.monotonic()+8
                while marker not in output:
                    if time.monotonic() > end:
                        raise AssertionError(output.decode(errors="replace"))
                    ready, _, _ = select.select([proc.stdout], [], [], .1)
                    if ready:
                        data = os.read(proc.stdout.fileno(), 4096)
                        if not data:
                            raise AssertionError(output.decode(errors="replace"))
                        output.extend(data)
            def send(value):
                if keys: os.write(master, value)
                else:
                    proc.stdin.write(value)
                    proc.stdin.flush()
            try:
                until(b"Mode: PASSIVE")
                send(b"s" if keys else b"s\n")
                until(b"Mode: RAMP")
                trigger = time.monotonic()
                if case in ("d", "single_key_d"):
                    send(b"d" if keys else b"d\n")
                    until(b"Mode: DAMP")
                    send(b"q" if keys else b"q\n")
                elif case in ("q", "single_key_q"):
                    send(b"q" if keys else b"q\n")
                elif case == "EOF": proc.stdin.close()
                else: proc.send_signal(getattr(signal, case))
                code = proc.wait(timeout=5)
                assert code == (130 if case.startswith("SIG") else 0), (case, code, output)
                summary = json.loads(report.read_text())
                writes = json.loads(Path(str(report)+".writes").read_text())
                stopped = [row for row in writes if row["time"] >= trigger and np.allclose(row["tau"], -.2)]
                assert stopped and np.allclose(writes[-1]["tau"], -.2), case
                assert summary["core_mode"] == "DAMP", summary
                assert not any(not np.allclose(row["tau"], -.2) for row in writes
                               if row["time"] >= stopped[0]["time"]), case
                results.append(dict(case=case, passed=True, exit_code=code,
                                    first_stop_attempt_ms=(stopped[0]["time"]-trigger)*1000,
                                    last_output="limited damping", writer=summary["motor_writer"]))
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
                if master is not None: os.close(master)
                proc.stdout.close()
                if proc.stdin is not None and not proc.stdin.closed: proc.stdin.close()
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(ROOT/"logs/estop_validation.json"))
    ap.add_argument("--child-report", help=argparse.SUPPRESS)
    ap.add_argument("--child-config", help=argparse.SUPPRESS)
    ap.add_argument("--child-input", default="line", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.child_report:
        return child(args)
    meta = json.loads((ROOT/"models/z29f/policy_meta.json").read_text())
    report = dict(passed=False, scope="Real software threads/processes, fake SDK; no physical motor/network",
                  limitations=["Not a hard real-time bound", "SIGKILL, host freeze, power and DDS loss require hardware protection",
                               "No physical braking distance or radio-link behavior tested"])
    try:
        report["threaded"] = threaded_checks(meta)
        report["process"] = process_checks()
        report["passed"] = True
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
