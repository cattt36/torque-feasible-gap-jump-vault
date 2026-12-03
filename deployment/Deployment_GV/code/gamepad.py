"""Logitech gamepad (Linux joydev) mapped onto Unitree remote button names.

Dependency-free reader for /dev/input/jsN. Physical Logitech buttons are translated to the
same logical names as the Unitree wireless remote (Start, Select, A, B, X, Y, L1, R1, L2, R2),
so sim2sim manual control uses the same Start/X/Y/A bindings as sim2real.
"""
import argparse
import array
import fcntl
import json
import os
from pathlib import Path
import select
import struct
import threading
import time

JS_EVENT = struct.Struct("<IhBB")  # time_ms, value, type, number
JS_BUTTON, JS_AXIS, JS_INIT = 0x01, 0x02, 0x80
JSIOCGNAME = lambda n: 0x80006a13 + (n << 16)
JSIOCGBUTTONS = 0x80016a12

# joydev button index -> Unitree logical name. Selected by the kernel device name.
LAYOUTS = {
    # F710 / RumblePad 2 with the back switch on "D" (hid-generic, USB 046d:c219).
    "logitech_directinput": {
        "match": ("Cordless RumblePad 2", "Logitech Dual Action", "Logitech RumblePad 2"),
        "buttons": {0: "X", 1: "A", 2: "B", 3: "Y", 4: "L1", 5: "R1", 6: "L2", 7: "R2",
                    8: "Select", 9: "Start"},
    },
    # F710 with the back switch on "X" (xpad driver, USB 046d:c21f), also F310 in X mode.
    "logitech_xinput": {
        "match": ("Gamepad F710", "Gamepad F310", "Microsoft X-Box 360 pad"),
        "buttons": {0: "A", 1: "B", 2: "X", 3: "Y", 4: "L1", 5: "R1", 6: "Select", 7: "Start"},
    },
}


def device_name(path):
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    try:
        buf = array.array("B", [0] * 128)
        fcntl.ioctl(fd, JSIOCGNAME(len(buf)), buf)
        return buf.tobytes().split(b"\0", 1)[0].decode(errors="replace")
    finally:
        os.close(fd)


def find_device(device="auto"):
    """Return (path, name). 'auto' picks the first joystick with a known Logitech layout."""
    if device != "auto":
        return device, device_name(device)
    names = []
    for sys_js in sorted(Path("/sys/class/input").glob("js*")):
        name = (sys_js / "device/name").read_text().strip()
        path = f"/dev/input/{sys_js.name}"
        names.append(f"{path}: {name}")
        if layout_for(name) is not None:
            if not os.path.exists(path):
                raise FileNotFoundError(f"{name} is attached as {sys_js.name}, but {path} does not exist "
                                        "(device nodes not visible in this container/sandbox)")
            return path, name
    raise FileNotFoundError("No supported Logitech gamepad found. Seen: " + (", ".join(names) or "none"))


def layout_for(name, override=None):
    if override and override != "auto":
        return override
    for key, layout in LAYOUTS.items():
        if any(m.lower() in name.lower() for m in layout["match"]):
            return key
    return None


class Gamepad:
    """Background reader; take_presses() returns rising-edge logical button names, like G1Transport."""

    def __init__(self, device="auto", layout="auto", stop_button=None, on_stop=None):
        self.path, self.name = find_device(device)
        self.layout = layout_for(self.name, layout)
        if self.layout not in LAYOUTS:
            raise ValueError(f"Unknown gamepad layout for {self.name!r}; pass --gamepad-layout")
        self.buttons = LAYOUTS[self.layout]["buttons"]
        self.stop_button, self.on_stop = stop_button, on_stop
        self.lock = threading.Lock()
        self.presses, self.held = [], set()
        self.error = None
        self.closed = threading.Event()
        self.fd = os.open(self.path, os.O_RDONLY | os.O_NONBLOCK)
        self.thread = threading.Thread(target=self._run, name="gamepad", daemon=True)
        self.thread.start()

    def feed(self, etype, number, value):
        if not etype & JS_BUTTON:
            return
        name = self.buttons.get(number)
        if name is None:
            return
        with self.lock:
            if value and name not in self.held:
                self.held.add(name)
                # Initial-state events (JS_INIT) report already-held buttons: never treat them as presses,
                # except the stop button, which latches whenever it is down.
                if not etype & JS_INIT:
                    self.presses.append(name)
                if name == self.stop_button and self.on_stop:
                    self.on_stop(name)
            elif not value:
                self.held.discard(name)

    def _run(self):
        try:
            while not self.closed.is_set():
                ready, _, _ = select.select([self.fd], [], [], 0.1)
                if not ready:
                    continue
                data = os.read(self.fd, JS_EVENT.size * 64)
                if not data:
                    raise OSError("gamepad disconnected")
                for off in range(0, len(data) - len(data) % JS_EVENT.size, JS_EVENT.size):
                    _, value, etype, number = JS_EVENT.unpack_from(data, off)
                    self.feed(etype, number, value)
        except OSError as exc:
            if not self.closed.is_set():
                self.error = f"Gamepad lost: {exc}"
                if self.on_stop:
                    self.on_stop("disconnect")

    def take_presses(self):
        with self.lock:
            out, self.presses = self.presses, []
        return out

    def close(self):
        self.closed.set()
        self.thread.join(timeout=1.)
        os.close(self.fd)


def main():
    ap = argparse.ArgumentParser(description="Print Unitree-named buttons as the Logitech pad is pressed.")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--layout", default="auto", choices=("auto", *LAYOUTS))
    ap.add_argument("--seconds", type=float, default=20.)
    ap.add_argument("--out")
    args = ap.parse_args()
    pad = Gamepad(args.device, args.layout)
    print(f"{pad.path}: {pad.name} -> layout {pad.layout}", flush=True)
    print("Press Start, Back(=Select), A, B, X, Y, LB, RB within "
          f"{args.seconds:g}s (Ctrl+C to end early). Read-only; nothing is commanded.", flush=True)
    seen = []
    deadline = time.monotonic() + args.seconds
    try:
        while time.monotonic() < deadline and pad.error is None:
            for name in pad.take_presses():
                seen.append(name)
                print(f"  pressed: {name}", flush=True)
            time.sleep(.02)
    except KeyboardInterrupt:
        pass
    finally:
        pad.close()
    required = ["Start", "X", "Y", "A"]
    report = dict(device=pad.path, name=pad.name, layout=pad.layout, pressed=seen,
                  required=required, passed=all(b in seen for b in required) and pad.error is None,
                  error=pad.error)
    print(json.dumps(report, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
