#!/usr/bin/env bash
# Single entry point. Run `bash run_sim2real.sh` for the command list; README.md explains each step.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PY="${GV_PYTHON:-$PWD/.venv/bin/python}"
if [[ ! -x "$PY" ]]; then
    printf '%s\n' 'Python environment missing; run bash setup_env.sh first.' >&2
    exit 2
fi
scene() {
    case "${1:-}" in
        jump) PRESET=C1 ;;
        vault) PRESET=C3 ;;
        *) printf '%s\n' "Usage: bash run_sim2real.sh $ACTION jump|vault [options]" >&2; exit 2 ;;
    esac
}
ACTION="${1:-help}"
case "$ACTION" in
    # ---- offline (no robot) ----
    offline)
        exec "$PY" code/sim2real_check.py --mode offline
        ;;
    estop)
        exec "$PY" code/verify_estop.py
        ;;
    selftest)
        "$PY" -m unittest discover -s code -p test_loco_switch.py
        exec "$PY" code/test_manual_sim.py
        ;;
    sim)
        scene "${2:-}"; shift 2
        exec "$PY" code/run_loco_gv.py --backend sim --config config/sim2sim.json --preset "$PRESET" "$@"
        ;;
    sim-manual)
        scene "${2:-}"; shift 2
        exec "$PY" code/run_loco_gv.py --backend sim --config config/sim2sim_gamepad.json --preset "$PRESET" "$@"
        ;;
    gamepad-check)
        shift
        exec "$PY" code/gamepad.py --out logs/gamepad_check.json "$@"
        ;;
    revalidate)
        shift
        exec "$PY" code/revalidate.py "$@"
        ;;
    # ---- robot ----
    readonly)
        : "${2:?Usage: bash run_sim2real.sh readonly <iface>}"
        exec "$PY" code/sim2real_check.py --mode read-only --iface "$2" --seconds 10
        ;;
    estop-button-check)
        : "${2:?Usage: bash run_sim2real.sh estop-button-check <iface>}"
        exec "$PY" code/sim2real_check.py --mode read-only --iface "$2" --seconds 10 \
            --expect-estop-button --out logs/estop_button_check.json
        ;;
    real)
        : "${2:?Usage: bash run_sim2real.sh real <iface>}"
        exec "$PY" code/run_loco_gv.py --backend real --config config/sim2real.json --iface "$2"
        ;;
    *)
        cat <<'EOF'
Usage: bash run_sim2real.sh <command>
  offline                    interface / mapping checks with a fake SDK
  estop                      emergency-stop checks with a fake SDK
  selftest                   state-machine unit tests + scripted gamepad sim test
  sim jump|vault [--viewer]  automatic sim2sim
  sim-manual jump|vault      manual sim2sim with the Logitech gamepad (Start/X/Y/A)
  gamepad-check              print gamepad buttons as pressed
  revalidate [--workers N]   20 perturbed + 1 nominal run per scene
  readonly IFACE             robot: subscribe only, check rates
  estop-button-check IFACE   robot: subscribe only, press remote A
  real IFACE                 robot: run (Start / X / Y / A)
EOF
        ;;
esac
