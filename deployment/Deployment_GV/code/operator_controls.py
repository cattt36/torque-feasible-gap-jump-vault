"""Separate simulation/hardware profiles and explicit operator bindings."""
import json
from pathlib import Path

BUTTON_BITS = {name:i for i,name in enumerate(("R1","L1","Start","Select","R2","L2","F1","F2",
                                               "A","B","X","Y","Up","Right","Down","Left"))}
REMOTE_ESTOP_BUTTON = "A"  # fixed remote emergency stop (bit 8 of wireless_remote[2:4])
ACTIONS = {"stand":"s", "jump":"j", "vault":"v", "stop":"d", "quit":"q"}


def load_profile(path, backend):
    profile=json.loads(Path(path).read_text())
    if profile.get("backend") != backend:
        raise ValueError(f"Profile backend {profile.get('backend')!r} does not match requested {backend!r}")
    controls=profile.get("controls",{})
    if backend == "real":
        check_bindings(controls)
    elif controls.get("mode") == "manual":
        # Manual sim2sim: Logitech pad translated to Unitree names, same safety rules as sim2real.
        check_bindings(controls)
        if not isinstance(controls.get("gamepad"),dict):
            raise ValueError("Manual sim2sim requires a gamepad section")
    elif controls != {"mode":"automatic"}:
        raise ValueError("Sim2sim controls must be {'mode': 'automatic'} or a manual gamepad profile")
    return profile


def check_bindings(controls):
    keyboard,remote=controls.get("keyboard",{}),controls.get("remote",{})
    if remote.get(REMOTE_ESTOP_BUTTON) != "stop":
        raise ValueError(f"{REMOTE_ESTOP_BUTTON} must remain the remote emergency stop")
    if [key for key,action in remote.items() if action=="stop"] != [REMOTE_ESTOP_BUTTON]:
        raise ValueError(f"Only {REMOTE_ESTOP_BUTTON} may be bound to the remote stop")
    if keyboard.get("d") != "stop" or keyboard.get("q") != "quit":
        raise ValueError("Keyboard d/q stop/quit fallback must remain available")
    if any(key not in BUTTON_BITS for key in remote):
        raise ValueError("Unknown Unitree remote button")
    if any(len(key)!=1 for key in keyboard):
        raise ValueError("Keyboard bindings must be single characters")
    if any(action not in ACTIONS for action in [*keyboard.values(),*remote.values()]):
        raise ValueError("Unknown operator action")


def map_input(value, bindings):
    action=bindings.get(value)
    return ACTIONS.get(action)
