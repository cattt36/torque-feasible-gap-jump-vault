"""Manual sim2sim end-to-end with a scripted Logitech pad (no /dev/input needed).

Case "course": Start -> Y (rejected: C1 is the 0.61 m jump scene) -> X -> must pass the course.
Case "estop":  Start -> A while in LOCO -> DAMP latched; a later X is rejected.
"""
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import gamepad
import run_loco_gv


def scripted(script):
    class FakePad:
        path, name, layout = "/dev/input/fake", "Logitech Cordless RumblePad 2", "logitech_directinput"

        def __init__(self, device, layout, stop_button=None, on_stop=None):
            self.t0, self.todo = time.monotonic(), list(script)
            self.stop_button, self.on_stop = stop_button, on_stop

        def take_presses(self):
            now, out = time.monotonic() - self.t0, []
            while self.todo and self.todo[0][0] <= now:
                name = self.todo.pop(0)[1]
                out.append(name)
                if name == self.stop_button:
                    self.on_stop(name)
            return out

        def close(self):
            pass
    return FakePad


def run(script, seconds, log_dir):
    gamepad.Gamepad = scripted(script)
    sys.argv = ["run_loco_gv.py", "--config", str(ROOT / "config/sim2sim_gamepad.json"), "--preset", "C1",
                "--no-viewer", "--seconds", str(seconds), "--log-dir", str(log_dir)]
    out = io.StringIO()
    with redirect_stdout(out):
        code = run_loco_gv.main()
    text = out.getvalue()
    summary = json.loads(text[text.index("{\n"):text.rindex("}") + 1])
    return code, summary, text


def main():
    log_dir = ROOT / "logs" / "manual_sim_test"
    results = {}
    code, s, text = run([(0.3, "Start"), (5.0, "Y"), (7.0, "X")], 26, log_dir)
    assert "Rejected: scene C1 has a 0.61 m box" in text, text
    assert s["control_mode"] == "manual" and s["selected_key"] == "j"
    assert s["success"] and s["returned_to_loco_5s"] and not s["mat_touch"], s
    results["course"] = dict(passed=True, final_position=s["final_position"], transitions=s["transitions"])
    code, s, text = run([(0.3, "Start"), (5.0, "A"), (6.0, "X"), (6.5, "Start")], 9, log_dir)
    assert s["mode"] == "DAMP" and s["reason"] == "Gamepad A emergency stop", s
    assert s["selected_key"] is None and text.count("Rejected: Damping is latched") == 2, text
    results["estop"] = dict(passed=True, reason=s["reason"], transitions=s["transitions"])
    report = dict(passed=True, scope="Scripted Logitech pad events, real sim loop, no viewer", cases=results)
    print(json.dumps(report, indent=2))
    (ROOT / "logs/manual_sim_test.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
