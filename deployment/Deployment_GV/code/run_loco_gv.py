"""Fixed course: official loco -> GV -> official loco. Default backend is simulation."""
import argparse
from collections import deque
from dataclasses import replace
import json
import os
from pathlib import Path
import queue
import select
import sys
import threading
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# Bundled copy (release) first; sibling checkout (development tree) as fallback.
ROBOJUDO = next((d for d in (ROOT/"third_party/RoboJuDo", ROOT.parent/"RoboJuDo") if d.is_dir()),
                ROOT/"third_party/RoboJuDo")


def setup(args):
    sys.path.insert(0, str(Path(args.robojudo).resolve()))
    from loco_adapter import OfficialLoco
    from loco_switch import LocoGVSwitch
    from gv_session import Runner

    from gv_deploy import GVPolicy
    choices = {}
    for key, preset in (("j", "C1"), ("v", "C3")):
        runner = Runner(str(ROOT / "models/z29f"), str(ROOT / "presets" / f"{preset}.json"), pose_source="ext")
        hold = GVPolicy(str(ROOT / "models/z29f"))
        choices[key] = (runner, hold)
    r, hold = choices["j" if args.preset == "C1" else "v"]
    loco = OfficialLoco(r.pol.meta["joint_names"], args.loco, r.kp, r.kd)
    switch = LocoGVSwitch(r, loco, hold_policy=hold, choices=choices)
    # Load/JIT warm-up before opening DDS or starting timers; reset all temporal state afterwards.
    from gv_deploy import GVState
    s = GVState(np.zeros(3), np.array([1., 0, 0, 0]), r.q0.copy(), np.zeros(29),
                np.zeros(29), np.zeros(3), np.array([0., 0, 0.8]), 0.)
    for _ in range(10):
        loco.target(s, np.zeros(3))
    loco.reset()
    for runner, preview in choices.values():
        s.q = runner.q0.copy()
        runner.start(s)
        runner.step(s)
        preview.reset(runner.plan["course_map"], runner.z, s, pose_source="ext", hold=3600.,
                      start_yaw=runner.plan["start_yaw"])
        preview.step(s)
        # Warm-up must not leak history or pose into the actual run.
        runner.started = False
        runner.pol.log = {}
        runner.q_target = runner.q0.copy()
        del preview.log
    return switch


class SessionLog:
    def __init__(self, root, args, switch):
        self.path = Path(root) / (time.strftime("%Y%m%d_%H%M%S") + f"_{time.time_ns()%1000000:06d}")
        self.path.mkdir(parents=True, exist_ok=False)
        self.rows = []
        (self.path / "config.json").write_text(json.dumps(vars(args), indent=2))
        (self.path / "fixed_plan.json").write_text(json.dumps(switch.base_plan, indent=2))
        if hasattr(args,"config"):
            (self.path/"profile.json").write_text(Path(args.config).read_text())
        if getattr(args,"backend",None)=="real":
            (self.path/"hardware_config.json").write_text(Path(args.hardware_config).read_text())

    def append(self, s, core, now):
        self.rows.append((now, core.mode, s.q.copy(), s.dq.copy(), core.command.q.copy(),
                          np.r_[s.ext_pos, s.ext_yaw]))

    def save(self, core, summary):
        if self.rows:
            fields = ("time", "mode", "q", "dq", "q_target", "pose")
            np.savez_compressed(self.path / "session.npz", **{
                name: np.asarray([row[i] for row in self.rows]) for i, name in enumerate(fields)})
        if core.used:
            core.r.save(str(self.path / "gv.npz"))
            (self.path / "takeover_plan.json").write_text(json.dumps(core.r.plan, indent=2))
        if core.hold_policy is not None and hasattr(core.hold_policy, "log"):
            core.hold_policy.save_log(str(self.path / "prepare.npz"))
        summary.update(mode=core.mode, reason=core.reason, transitions=core.transitions,
                       selected_key=core.selected_key)
        (self.path / "fixed_plan.json").write_text(json.dumps(core.base_plan, indent=2))
        (self.path / "summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2), flush=True)
        print(f"Logs: {self.path}", flush=True)


class SimOperator:
    """Manual sim2sim input: Logitech pad (Unitree names) + single-key terminal, same bindings as sim2real."""

    def __init__(self, args):
        from operator_controls import load_profile, map_input, REMOTE_ESTOP_BUTTON
        config = getattr(args, "config", None) or str(ROOT/"config/sim2sim.json")  # batch callers: automatic
        profile = load_profile(config, "sim")
        self.manual = profile["controls"]["mode"] == "manual"
        self.map_input, self.estop = map_input, REMOTE_ESTOP_BUTTON
        self.stop = threading.Event()
        self.stop_reason = ""
        self.inputs = queue.Queue()
        self.pad = self.terminal = None
        self.closed = threading.Event()
        if not self.manual:
            return
        controls = profile["controls"]
        self.keyboard, self.remote = controls["keyboard"], controls["remote"]
        if args.gamepad_device != "none":
            from gamepad import Gamepad
            self.pad = Gamepad(args.gamepad_device, args.gamepad_layout, stop_button=REMOTE_ESTOP_BUTTON,
                               on_stop=self.trip)
            print(f"Gamepad {self.pad.path}: {self.pad.name} (layout {self.pad.layout})", flush=True)
        if sys.stdin.isatty():
            import termios
            import tty
            self.terminal = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin.fileno())
            threading.Thread(target=self.reader, daemon=True).start()
        elif self.pad is None:
            raise RuntimeError("Manual sim needs a gamepad or a terminal for keys")
        print(f"Manual sim2sim. Gamepad: {self.remote}; keyboard: {self.keyboard}", flush=True)
        print("Press Start/s to stand (robot is supported until then).", flush=True)

    def trip(self, reason):
        if not self.stop.is_set():
            self.stop_reason = ("Gamepad disconnected" if reason == "disconnect"
                                else f"Gamepad {reason} emergency stop")
            self.stop.set()

    def reader(self):
        while not self.closed.is_set():
            ready, _, _ = select.select([sys.stdin], [], [], 0.1)
            if not ready:
                continue
            raw = os.read(sys.stdin.fileno(), 1)
            if not raw:
                self.inputs.put("q")
                return
            mapped = self.map_input(raw.decode("ascii", errors="ignore").lower(), self.keyboard)
            if mapped:
                self.inputs.put(mapped)

    def commands(self):
        out = []
        while not self.inputs.empty():
            out.append(self.inputs.get_nowait())
        if self.pad is not None:
            out += [m for m in (self.map_input(b, self.remote) for b in self.pad.take_presses()) if m]
        return out

    def close(self):
        self.closed.set()
        if self.pad is not None:
            self.pad.close()
        if self.terminal is not None:
            import termios
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.terminal)


def simulate(core, args, log):
    import mujoco
    from gv_deploy_check import Plant
    from gv_pkg_check import place
    from gv_odom import yaw_of

    p = Plant(str(ROOT / "models/z29f"))
    p.dt, p.dec = 0.002, 10
    p.M.opt.timestep = p.dt
    d = p.d
    mujoco.mj_resetData(p.M, d)
    actual_course = json.loads(json.dumps(core.base_plan["course_map"]))
    rng = np.random.default_rng(args.seed)
    for box in actual_course["boxes"]:
        box["center"][:2] = (np.array(box["center"][:2])
                              +rng.uniform(-args.placement_jitter,args.placement_jitter,2)).tolist()
    place(p, actual_course)
    p.M.geom_friction[:,0] *= args.friction_scale
    d.qpos[:3], d.qpos[3:7] = [0., 0., 0.8], [1., 0, 0, 0]
    d.qpos[p.qadr] = core.loco.q0
    mujoco.mj_forward(p.M, d)
    foot = min(d.xpos[b][2] for b in range(p.M.nbody)
               if "ankle_roll" in (mujoco.mj_id2name(p.M, mujoco.mjtObj.mjOBJ_BODY, b) or ""))
    d.qpos[2] -= foot - 0.035
    mujoco.mj_forward(p.M, d)
    p.imu.take()
    support_pose = d.qpos[:7].copy()
    max_ratio, mat_touch, result = 0., False, False
    completed_loco = False
    old_mode = None
    lag = round(args.latency/core.dt)
    history = deque(maxlen=lag+1)
    viewer = None
    operator = SimOperator(args)
    manual = operator.manual
    scene_key = "j" if args.preset == "C1" else "v"
    quit_requested = False
    if args.viewer:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(p.M, d)
    try:
        for i in range(round(args.seconds/core.dt)):
            wall = time.monotonic()
            now = float(d.time)
            s = p.state()
            s.t, s.ext_pos, s.ext_yaw = now, d.qpos[:3].copy(), yaw_of(d.qpos[3:7])
            history.append(s)
            s = replace(history[0], t=now, imu_dv=s.imu_dv, ext_pos=s.ext_pos, ext_yaw=s.ext_yaw)
            if manual:
                commands = operator.commands()  # may latch the A stop; record that reason first
                if operator.stop.is_set():
                    core.damp(operator.stop_reason, now)
                for command in commands:
                    if command == "q":
                        quit_requested = True
                        core.damp("operator quit", now)
                    elif command == "d":
                        core.damp("operator stop", now)
                    elif command in ("j", "v") and command != scene_key:
                        print(f"Rejected: scene {args.preset} has a "
                              f"{'0.61 m box (X/j = jump)' if scene_key == 'j' else '0.81 m box (Y/v = vault)'}",
                              flush=True)
                    else:
                        try:
                            core.request(command, s, now)
                        except ValueError as exc:
                            print(f"Rejected: {exc}", flush=True)
            elif i == 0:
                core.request("s", s, now)
            if not manual and core.mode == "LOCO" and not core.used and now-core.since >= 3:
                try:
                    core.request("j" if args.preset == "C1" else "v", s, now)
                except ValueError as exc:
                    if now-core.since > 8:
                        core.damp(str(exc), now)
            core.tick(s, now)
            log.append(s, core, now)
            if core.mode != old_mode:
                print(f"{now:.2f}s: {core.mode} {core.reason}", flush=True)
                old_mode = core.mode
            if core.mode == "DAMP" and (not manual or quit_requested):
                break
            for _ in range(p.dec):
                p.tau = core.command.torque(d.qpos[p.qadr], d.qvel[p.vadr])
                # Same second effort guard as real G1.send.
                p.tau = np.clip(p.tau, -core.r.eff, core.r.eff)
                max_ratio = max(max_ratio, float(np.max(np.abs(p.tau)/core.r.eff)))
                d.ctrl[:] = p.tau[p.act_j]
                mujoco.mj_step(p.M, d)
                if core.mode in ("PASSIVE", "RAMP"):
                    # Startup harness only: the real preparation also needs external support.
                    # Release completely before testing either learned policy.
                    d.qpos[:7] = support_pose
                    d.qvel[:6] = 0
                    mujoco.mj_forward(p.M, d)
                p.imu.add(d.qpos[3:7], d.sensordata[p.acc], p.dt)
                if core.mode in ("GV", "RETURN"):
                    mat_touch |= p.mat_contact()
            if d.qpos[2] < 0.35:
                core.damp("simulation pelvis below 0.35 m", now)
                if not manual:
                    break
            if viewer:
                viewer.sync()
                if not viewer.is_running():
                    break
            if viewer or manual:
                time.sleep(max(0., core.dt-(time.monotonic()-wall)))
            if core.used and core.mode == "LOCO" and now-core.since >= 5 and not completed_loco:
                completed_loco = True
                # Keep the original gv_pkg_check completion criterion: pelvis > box centre + 0.3 m.
                box_x = max(b["center"][0]+0.3
                            for b in core.base_plan["course_map"]["boxes"] if not b["mat"])
                result = bool(d.qpos[0] > box_x and not mat_touch)
                if not manual:
                    break
                print(f"Course {'PASSED' if result else 'FAILED'} (pelvis x {d.qpos[0]:.3f} m, "
                      f"need > {box_x:.3f}); press q or close the viewer to finish.", flush=True)
    finally:
        operator.close()
        if viewer:
            viewer.close()
        log.save(core, dict(success=result, mat_touch=bool(mat_touch), max_torque_ratio=max_ratio,
                            returned_to_loco_5s=completed_loco,
                            failure=("" if result else core.reason or ("mat contact" if mat_touch else
                                     "insufficient box clearance" if completed_loco else "simulation incomplete")),
                            final_position=d.qpos[:3].tolist(), simulated_seconds=float(d.time),
                            startup_support=("base held until Start and during RAMP" if manual else "base held during RAMP only"),
                            seed=args.seed, placement_jitter=args.placement_jitter,
                            friction_scale=args.friction_scale, proprioceptive_delay_steps=lag,
                            control_mode="manual" if manual else "automatic"))
    return 0 if result else 1


def real(core, args, log):
    import signal
    from g1_hardware import G1Transport, HardwareConfig, MotorWriter, NativeSDK
    from operator_controls import load_profile, map_input, REMOTE_ESTOP_BUTTON

    profile=load_profile(args.config,"real")
    keyboard_bindings=profile["controls"]["keyboard"]
    remote_bindings=profile["controls"]["remote"]

    cfg = HardwareConfig.load(args.hardware_config)
    robot = G1Transport(core.r.pol.meta["joint_names"], core.r.eff, cfg, NativeSDK(args.iface, cfg))
    motor = MotorWriter(robot)
    inputs = queue.Queue()
    terminal_settings = None
    previous_sigterm = previous_sighup = None
    startup_reports = {}
    exit_code = 0
    input_thread = None

    def submit(command):
        # Stop input reaches the motor writer even when policy inference/RPC is blocked.
        if command in ("d", "q"):
            motor.trip("operator stop")
        inputs.put(command)

    def reader():
        pending = b""
        while not motor.stop.is_set():
            try:
                ready, _, _ = select.select([sys.stdin], [], [], 0.1)
                if not ready:
                    continue
                raw = os.read(sys.stdin.fileno(), 1 if args.input_mode == "keys" else 4096)
                if not raw:
                    submit("q")
                    return
                if args.input_mode == "keys":
                    key = raw.decode("ascii", errors="ignore").lower()
                    mapped=map_input(key,keyboard_bindings)
                    if mapped:
                        submit(mapped)
                else:
                    pending += raw
                    while b"\n" in pending:
                        line, pending = pending.split(b"\n", 1)
                        value=line.decode("ascii", errors="ignore").strip()
                        submit(map_input(value,keyboard_bindings) or value)
                    if len(pending) > 1024:
                        raise ValueError("Input command too long")
            except EOFError:
                submit("q")
                return
            except Exception as exc:
                motor.trip(f"Input reader failed: {exc}")
                inputs.put("q")
                return

    def on_sigterm(signum, frame):
        name = signal.Signals(signum).name
        if signum == signal.SIGHUP:
            # tmux kill-session / closed SSH: the terminal is gone, so printing would fail mid-cleanup.
            sys.stdout = sys.stderr = open(os.devnull, "w")
        motor.trip(name)
        raise KeyboardInterrupt(name)

    try:
        if args.input_mode == "keys":
            import termios
            import tty
            terminal_settings = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin.fileno())
        previous_sigterm = signal.signal(signal.SIGTERM, on_sigterm)
        previous_sighup = signal.signal(signal.SIGHUP, on_sigterm)
        input_thread = threading.Thread(target=reader, name="operator-input", daemon=True)
        input_thread.start()
        motor.thread.start()
        startup_reports["read_only"] = robot.observe(cancelled=motor.fault.is_set)
        if not startup_reports["read_only"]["passed"]:
            raise RuntimeError(f"Read-only checks failed: {startup_reports['read_only']}")
        robot.take_remote_presses()  # ignore button events that predate readiness
        print("Read-only checks passed. No motor publisher or mode change until s.", flush=True)
        print(f"s = acquire control + official stand; j = 0.61m jump; v = 0.81m vault; d = damping; q = exit; remote {REMOTE_ESTOP_BUTTON} = emergency stop")
        print(f"Unitree remote bindings: {remote_bindings}", flush=True)
        if args.input_mode == "line":
            print("Enter submits a command. cmd vx vy yaw = velocity; expires after 0.5 s", flush=True)
        else:
            print("Single key input; no Enter needed. Loco velocity remains zero.", flush=True)
        old_mode = None
        while True:
            now = time.monotonic()
            if robot.remote_stop.is_set():
                motor.trip(f"Unitree remote {REMOTE_ESTOP_BUTTON} emergency stop")
            if motor.fault.is_set():
                core.damp(motor.reason, now)
            s = robot.state()
            commands = []
            while not inputs.empty():
                commands.append(inputs.get_nowait())
            for button in robot.take_remote_presses():
                mapped=map_input(button,remote_bindings)
                if mapped:
                    if mapped in ("d","q"): motor.trip("remote stop")
                    commands.append(mapped)
            quit_requested = "q" in commands
            if quit_requested or "d" in commands:
                core.damp("operator stop", now)
            else:
                for command in commands:
                    try:
                        if command.startswith("cmd "):
                            core.set_velocity([float(v) for v in command.split()[1:]], now)
                        elif command == "g":
                            raise ValueError("Use j (0.61m jump) or v (0.81m vault)")
                        else:
                            if command == "s" and core.mode == "PASSIVE":
                                startup_reports["after_release"] = robot.acquire(cancelled=motor.fault.is_set)
                                robot.take_remote_presses()  # require a new press after acquisition
                                s, now = robot.state(), time.monotonic()
                            core.request(command, s, now)
                    except ValueError as exc:
                        print(f"Rejected: {exc}", flush=True)
            core.tick(s, now, robot.ages()[1])
            if core.mode == "DAMP":
                motor.trip(core.reason)
            motor.update(core.command, robot.owned and core.mode != "PASSIVE")
            log.append(s, core, now)
            if core.mode != old_mode:
                print(f"Mode: {core.mode} {core.reason}", flush=True)
                old_mode = core.mode
            if quit_requested:
                break
            time.sleep(max(0, core.dt-(time.monotonic()-now)))
    except BaseException as exc:
        motor.trip(f"{type(exc).__name__}: {exc}")
        core.damp(motor.reason, time.monotonic())
        if isinstance(exc, KeyboardInterrupt):
            exit_code = 130
        else:
            exit_code = 1
        print(f"Stopped: {motor.reason}", flush=True)
    finally:
        try:
            motor.close()
        finally:
            motor.stop.set()
            if input_thread is not None:
                input_thread.join(timeout=1.)
            if terminal_settings is not None:
                try:
                    termios.tcsetattr(sys.stdin, termios.TCSADRAIN, terminal_settings)
                except (OSError, termios.error):
                    pass  # terminal already closed (SIGHUP); still save the logs below
            if previous_sigterm is not None:
                signal.signal(signal.SIGTERM, previous_sigterm)
            if previous_sighup is not None:
                signal.signal(signal.SIGHUP, previous_sighup)
            log.save(core, dict(hardware=True, startup=startup_reports, motor_writer=motor.report(),
                                exit_code=exit_code))
            robot.close()
    return exit_code


def main():
    from operator_controls import load_profile
    pre=argparse.ArgumentParser(add_help=False)
    pre.add_argument("--backend",choices=("sim","real"),default="sim")
    pre.add_argument("--config")
    selected,_=pre.parse_known_args()
    profile_path=selected.config or str(ROOT/"config"/("sim2real.json" if selected.backend=="real" else "sim2sim.json"))
    try:
        profile=load_profile(profile_path,selected.backend)
    except (ValueError,OSError) as exc:
        pre.error(str(exc))
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", choices=("sim", "real"), default="sim")
    ap.add_argument("--config",default=profile_path)
    ap.add_argument("--preset", choices=("C1", "C3"), default="C1",
                    help="Simulation scene: C1=0.61m/jump, C3=0.81m/vault; real loads both keys")
    ap.add_argument("--loco", choices=("wo_gait", "gait"), default="wo_gait")
    ap.add_argument("--robojudo", default=str(ROBOJUDO))
    ap.add_argument("--iface", help="Unitree network interface (required for real)")
    ap.add_argument("--hardware-config", default=str(ROOT/"config/real_g1.json"))
    ap.add_argument("--input-mode", choices=("keys", "line"), default="keys")
    ap.add_argument("--seconds", type=float, default=70)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--placement-jitter", type=float, default=0.)
    ap.add_argument("--friction-scale", type=float, default=1.)
    ap.add_argument("--latency", type=float, default=0.)
    ap.add_argument("--viewer", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--gamepad-device", default="auto",
                    help="Manual sim: /dev/input/jsN, auto (first Logitech pad) or none (keyboard only)")
    ap.add_argument("--gamepad-layout", default="auto",
                    choices=("auto", "logitech_directinput", "logitech_xinput"))
    ap.add_argument("--log-dir", default=str(ROOT/"logs"))
    defaults=dict(profile.get("defaults",{}))
    if "hardware_config" in defaults and not Path(defaults["hardware_config"]).is_absolute():
        defaults["hardware_config"]=str(ROOT/defaults["hardware_config"])
    allowed={action.dest for action in ap._actions}-{ "backend", "config", "help" }
    if not defaults.keys() <= allowed:
        ap.error("Unknown or protected profile default")
    ap.set_defaults(**defaults)
    args = ap.parse_args()
    if (not all(np.isfinite(v) for v in (args.seconds,args.placement_jitter,args.friction_scale,args.latency))
            or args.seconds <= 0 or args.placement_jitter < 0 or args.friction_scale <= 0
            or not 0 <= args.latency <= .02):
        ap.error("Invalid simulation duration, jitter, friction or latency (0..0.02 s)")
    if args.backend == "real" and not args.iface:
        ap.error("--iface is required for real hardware")
    if args.backend == "real" and args.input_mode == "keys" and not sys.stdin.isatty():
        ap.error("Single-key control requires a terminal (or use --input-mode line)")
    core = setup(args)
    log = SessionLog(args.log_dir, args, core)
    return simulate(core, args, log) if args.backend == "sim" else real(core, args, log)


if __name__ == "__main__":
    sys.exit(main())
