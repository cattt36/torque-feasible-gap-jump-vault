#!/usr/bin/env bash
# Create .venv on top of a Python 3.11 interpreter, reusing packages it already has and
# installing only what is missing or has the wrong version (mujoco must be exactly 3.11.0).
# Interpreter: $PYTHON_BIN if set, else the first Python 3.11 among python3.11, python3 and
# conda environments (robojudo first). Slow network: set PIP_INDEX_URL to a mirror.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

is311() { "$1" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 11))' 2>/dev/null; }

find_python() {
    local c base
    for c in python3.11 python3; do
        if command -v "$c" >/dev/null && is311 "$(command -v "$c")"; then command -v "$c"; return; fi
    done
    for base in "${CONDA_PREFIX:-}" "$HOME/anaconda3" "$HOME/miniconda3" "$HOME/miniforge3" "$HOME/mambaforge" /opt/conda; do
        [[ -n "$base" && -d "$base" ]] || continue
        for c in "$base/envs/robojudo/bin/python" "$base"/envs/*/bin/python "$base/bin/python"; do
            if [[ -x "$c" ]] && is311 "$c"; then printf '%s\n' "$c"; return; fi
        done
    done
    return 1
}

if [[ -n "${PYTHON_BIN:-}" ]]; then
    is311 "$PYTHON_BIN" || { printf 'PYTHON_BIN=%s is not Python 3.11\n' "$PYTHON_BIN" >&2; exit 2; }
else
    PYTHON_BIN="$(find_python)" || {
        printf '%s\n' 'No Python 3.11 found. Install one (e.g. conda create -n gv python=3.11) and rerun,' \
                      'or pass it explicitly: PYTHON_BIN=/path/to/python3.11 bash setup_env.sh' >&2
        exit 2
    }
fi
printf 'Using %s\n' "$PYTHON_BIN"

# Packages already installed for this interpreter stay where they are; .venv only adds to them.
"$PYTHON_BIN" -m venv --system-site-packages .venv
PY=.venv/bin/python

# requirement -> import name; prints the requirements that are missing or mismatched.
missing() {
    "$PY" - <<'EOF'
import importlib.metadata as md
for line in open("requirements.txt"):
    req = line.split("#")[0].strip()
    if not req:
        continue
    name, want = (req.split("==", 1) + [""])[:2]
    name = name.strip()
    try:
        have = md.version(name)
    except md.PackageNotFoundError:
        print(req)
        continue
    if want and have != want.strip():
        print(req)
EOF
}

mapfile -t NEED < <(missing)
PIP=("$PY" -m pip install --timeout 120 --retries 10)
if printf '%s\n' "${NEED[@]}" | grep -qx torch; then
    "${PIP[@]}" torch --index-url https://download.pytorch.org/whl/cpu
    mapfile -t NEED < <(missing)
fi
if (( ${#NEED[@]} )); then
    printf 'Installing: %s\n' "${NEED[*]}"
    "${PIP[@]}" "${NEED[@]}"
else
    printf '%s\n' 'All requirements already satisfied; nothing downloaded.'
fi
if [[ -n "${UNITREE_SDK_DIR:-}" ]]; then
    "${PIP[@]}" -e "$UNITREE_SDK_DIR"
fi

mapfile -t LEFT < <(missing)
if (( ${#LEFT[@]} )); then
    printf 'Still missing: %s\n' "${LEFT[*]}" >&2
    exit 1
fi
"$PY" -c 'import mujoco, torch, onnxruntime; print("mujoco", mujoco.__version__, "torch", torch.__version__, "onnxruntime", onnxruntime.__version__)'
printf '%s\n' 'Environment ready. Next: bash run_sim2real.sh offline' \
              'Real robot additionally requires unitree_sdk2py and CycloneDDS (README section 2).'
