# G1 GapJumpVault: sim2sim / sim2real deployment handbook

Unitree G1 with 29 DoF (original hands), Unitree SDK2 Python, fixed course.
Sequence: supported stand -> official zero-velocity locomotion policy (loco) -> GV (cross the no-step zone, then jump
or vault over the box) -> back to zero-velocity loco.

On the robot the program is started with `start_g1.sh` (Sec. 4). Everything else goes through `run_sim2real.sh`. Do not
start any other Unitree or RoboJuDo control program at the same time: there must be exactly one `rt/lowcmd` publisher.

---

## 1. Buttons

The real robot and the manual simulation use **the same mapping** (`config/sim2real.json`,
`config/sim2sim_gamepad.json`; the offline check enforces that both agree).

| Unitree remote (robot) | Logitech F710 (manual sim) | Keyboard | Action |
|---|---|---|---|
| `Start` | `START` | `s` | Stand: on the robot, release the built-in motion control -> 3 s to the official stance -> zero-velocity loco |
| `X` | `X` (blue) | `j` | 0.61 m box -> **jump** |
| `Y` | `Y` (yellow) | `v` | 0.81 m box -> **vault** |
| **`A`** | **`A` (green)** | `d` | **Latched emergency stop (damping), cannot be resumed** |
| - | - | `q` | Stop and quit (on the robot the stop command is sent for another 0.5 s) |
| - | - | Ctrl+C | Same as `q` |

- Keyboard keys act immediately (no Enter). Press them in the terminal that runs the program.
- Start / X / Y trigger only **on the press edge**; holding a key does not repeat it. X / Y are accepted only after
  LOCO has settled (zero velocity for >= 1 s, joints and angular velocity settled), otherwise `Rejected: ...` is printed.
- **A is active at any time while the program runs** (also during the read-only phase on the robot). Any press of A
  latches the stop, **including button combinations that contain A (for example L1+A, L2+A)**. Do not use Unitree
  combinations that contain A while the program runs.
- After an emergency stop, releasing A and pressing Start/X/Y is rejected (`Damping is latched`). To run again: remove
  the cause -> put the robot back at the start -> restart the program.
- Each program start performs **one** GV. Afterwards the robot returns to LOCO; for the next run, go back to the start
  and restart.
- `A=stop` (and only A is bound to stop), keyboard `d=stop` and `q=quit` are fixed. The program refuses to start if they
  are removed or changed in the configuration.

---

## 2. Installation

Linux, Python 3.11 (missing packages are downloaded):

```bash
cd Deployment_GV
sha256sum -c SHA256SUMS.txt          # every line must be OK
bash setup_env.sh                    # creates .venv and installs only the missing packages (requirements.txt)
```

`setup_env.sh` looks for Python 3.11 in this order: `python3.11`, `python3`, conda environments (`~/anaconda3`,
`~/miniconda3`, ..., `robojudo` first). It prints `Using <path>` at the start. If none is found, create one with
`conda create -n gv python=3.11` or pass it explicitly: `PYTHON_BIN=/path/to/python3.11 bash setup_env.sh`.
The `.venv` reuses the packages of that Python and **downloads only missing or mismatching ones** (for example a conda
`robojudo` environment only needs `mujoco==3.11.0`, about 19 MB); the conda environment itself is not modified.
A PyPI mirror can be set with `PIP_INDEX_URL=<mirror> bash setup_env.sh`. Running `setup_env.sh` again is safe.

**The real robot also needs** Unitree SDK2 Python and CycloneDDS (install CycloneDDS first as described by Unitree)
in the same venv:

```bash
.venv/bin/python -m pip install -e /path/to/unitree_sdk2_python
.venv/bin/python -c 'from unitree_sdk2py.core.channel import ChannelFactoryInitialize; print("SDK OK")'
```

(or in one step: `UNITREE_SDK_DIR=/path/to/unitree_sdk2_python bash setup_env.sh`.)

---

## 3. sim2sim

### 3.1 Automatic (regression check, no gamepad)

```bash
bash run_sim2real.sh offline            # interface / button mapping / gamepad decoding check, must print "passed": true
bash run_sim2real.sh estop              # emergency-stop logic (real threads + mock SDK), all must pass
bash run_sim2real.sh selftest           # state-machine unit tests + scripted gamepad end-to-end test
bash run_sim2real.sh sim jump           # full 0.61 m jump sequence
bash run_sim2real.sh sim vault          # full 0.81 m vault sequence
bash run_sim2real.sh sim jump --viewer  # same with the MuJoCo viewer
bash run_sim2real.sh revalidate --workers 8   # per course 1 nominal + 20 perturbed runs, 42 in total
```

Automatic sequence: Start is pressed at t = 0, X (jump course) or Y (vault course) after 3 s of LOCO.
Pass criteria (output JSON): `success: true`, `mat_touch: false`, `returned_to_loco_5s: true`, `mode: LOCO`,
`max_torque_ratio <= 1.0`. Success means no fall, no emergency stop, no contact with the no-step mat, return to loco
after GV and hold it for 5 s, final pelvis x > box centre x + 0.3 m.

### 3.2 Manual (Logitech gamepad, rehearses the button sequence of the robot)

```bash
bash run_sim2real.sh gamepad-check      # (1) check the gamepad: press START, X, Y, A within 20 s
bash run_sim2real.sh sim-manual jump    # (2) 0.61 m box course with viewer
bash run_sim2real.sh sim-manual vault   # (3) 0.81 m box course with viewer
```

**(1) gamepad-check** prints the received button names (Unitree names) and must end with `"passed": true` (Start, X,
Y and A received). If the printed names differ from the pressed buttons (for example A shows as X), retry with
`--layout logitech_xinput` or `--layout logitech_directinput` and pass the working one to (2) and (3) as
`--gamepad-layout ...`.

**Suggested check sequence for (2) and (3):**

| Step | Action | Expected |
|---|---|---|
| 1 | Viewer opens, the robot is held at the start (like a gantry) | terminal prints `Press Start/s to stand` |
| 2 | Press `X` (not standing yet) | `Rejected: Command 'j' is not allowed in PASSIVE` |
| 3 | Press `START` | `RAMP` -> after about 3 s `LOCO`, the hold is released and the robot stands on its own |
| 4 | Press `Y` on the jump course | `Rejected: scene C1 has a 0.61 m box (X/j = jump)` (this guard exists only in simulation) |
| 5 | Press `X` (`Y` on the vault course) | `PREPARE` -> `GV` -> `RETURN` -> `LOCO`, after about 5 s `Course PASSED` |
| 6 | Press keyboard `q` or close the viewer | summary JSON and log path are printed |
| 7 | Restart, press `START`, then **`A`** in LOCO | immediately `DAMP Gamepad A emergency stop`, the robot collapses under damping |
| 8 | Press `START` / `X` again | `Rejected: Damping is latched ...`, no recovery |

Gamepad notes:
- Both positions of the F710 back switch (**D** and **X**) are supported; the mapping is chosen from the device name.
  Wake a wireless gamepad with the Logitech button first.
- `/dev/input/js0` must be readable (user in the `input` group or a matching udev rule). Without a gamepad the program
  reports `No supported Logitech gamepad`; use `--gamepad-device /dev/input/js1` to select one or
  `--gamepad-device none` for keyboard only.
- A disconnected gamepad counts as an emergency stop.
- The manual mode runs in real time. It does not quit after completion or an emergency stop until `q` is pressed or the
  viewer is closed (at most 600 s). Add `--no-viewer` to run without a window.
- `control_mode` in `logs/<time>/summary.json` is `manual`; the pass criteria are the same as in the automatic mode.

---

## 4. sim2real (the program runs on the robot)

### 4.0 Setup and roles

| Item | Content |
|---|---|
| Where the program runs | **Onboard computer of the robot**, `unitree@192.168.123.164` (default Unitree account), on the same internal network as the motor control board |
| Network interface | The interface of the robot that holds `192.168.123.164` (usually `eth0`); `start_g1.sh` detects it |
| Operator connection | First time by cable (static IP on the laptop, for example `192.168.123.99/24`); afterwards unplug the cable and use SSH over the **robot WiFi** |
| How it runs | `bash start_g1.sh` inside the tmux session `gv` on the robot. An SSH disconnect does not affect tmux, the program keeps running |
| Deployment assistant | Sec. 11: robot WiFi, installation, offline and read-only checks, then hands **one start command** to the operator |
| Operator | Gantry, hardware emergency stop, props, remote control (Start/X/Y/A), go/no-go decisions, unplugging the cable |

The deployment assistant **must not** press remote buttons, **must not** start any torque-sending program (`real`,
`start_g1.sh`) and must not release the gantry. All of these are done by the operator.

### 4.1 Start command (run by the operator on the robot)

```bash
ssh unitree@<robot IP>                       # cable: 192.168.123.164; WiFi: the IP recorded in Sec. 11
cd ~/Deployment_GV
bash start_g1.sh
```

`start_g1.sh` checks in this order: no tmux session `gv` exists (avoids two controllers) -> finds the 192.168.123.x
interface -> checks that the Python packages import -> starts `run_sim2real.sh real <interface>` in the tmux session
`gv`, also writing `logs/console_<time>.log` -> attaches to the session. The program first runs read-only checks (no
torque). After they pass it prints `Read-only checks passed` and `Mode: PASSIVE` and only then accepts Start. When the
program ends, the window stays open so the final summary can be read; press Enter to close it.

Ways to stop (mild to hard):

| Method | Where | Effect |
|---|---|---|
| Remote `A` | any time | latched damping; the program keeps sending damping until it exits |
| `d` | in the `gv` window | same as A |
| `q` | in the `gv` window | damping for 0.5 s, then exit, logs saved |
| `tmux send-keys -t gv q` | another SSH terminal | same as `q` |
| `tmux kill-session -t gv` | another SSH terminal | the program receives SIGHUP: latched damping, 0.5 s of stop commands, logs saved, exit (verified) |
| Hardware emergency stop / power off | robot | the only method that does not depend on software |

**Once the program exits (by any method), the robot receives no commands and loses support.** Before exiting, the
robot must hang on the gantry or be held by a person. `Ctrl+b` then `d` only detaches from the session and does not stop
the program; reattach with `tmux attach -t gv`.

### 4.2 First time: stand + A-button check (on the gantry, cable connected)

1. The robot hangs on the gantry with both feet on the ground, the rope can take the load at any time; one person is
   in charge of the hardware emergency stop.
2. Run `bash start_g1.sh` and wait for `Mode: PASSIVE`. **Do not press A now** (A during the read-only phase counts as
   a failure).
3. Press `Start` on the remote: the program releases the built-in motion control -> measures the rates for 2 s again
   -> 3 s to the official stance -> `Mode: LOCO`. If `State/odometry rate insufficient after release` appears, the
   program has sent no torque but the built-in control is released and only the gantry holds the robot: stop and
   report (Sec. 4.5).
4. Check the stance and the joint directions. **Do not press X/Y.**
5. Press `A` on the remote. **Pass:** the terminal shows `Mode: DAMP Unitree remote A emergency stop` and the robot goes
   into damping (joints soft, slowly sinking).
6. Press `Start` and `X` again: `Rejected: Damping is latched` must be shown.
7. Press `q` to quit (or `tmux kill-session -t gv`) and hold the robot.
8. Check the latest `logs/<time>/summary.json`: `motor_writer.write_errors` is 0; `motor_writer.observed_hz` is about
   500, `period_p99_ms` <= 3, `max_period_ms` <= 10. This is the first measurement of the 500 Hz onboard Python sender;
   if it fails, stop and report.

If everything passes, the A-button check is complete. **Unplug the cable** and use WiFi SSH from now on.

### 4.3 Afterwards: runs on the course

1. Place the props as in Sec. 6 and check them with a tape measure. **The box height must match the button that will
   be pressed (the program does not measure the box height).**
2. Put the robot (on the gantry or held) **at the start cross first: pelvis over the cross, facing +x**.
3. SSH into the robot over WiFi, run `bash start_g1.sh` and wait for `Mode: PASSIVE`.
4. Press `Start` and wait until `Mode: LOCO` has settled. **The moment Start is pressed defines the course origin; do
   not move the robot afterwards.** If it drifts by more than 10 cm or turns by more than 6 deg, the run is rejected at
   the start (`GV start moved ...`): quit with `q`, place the robot again and restart.
5. Release the gantry (or let the rope follow loosely) and check that the landing zone is clear.
6. Press `X` for the 0.61 m box, `Y` for the 0.81 m box. Normal sequence: `PREPARE -> GV -> RETURN -> LOCO`.
7. After the return to LOCO, hold the robot or hang it back on the gantry and press `q`. One GV per program start; for
   the next run go back to step 2.
8. On any anomaly (fall, DAMP, rejected start): press A or `q` first, hold the robot, keep the whole `logs/<time>/` and
   `logs/console_*.log` and report. Do not retry directly.

Suggested order: three successful jumps first, then the vault. Pause and analyse the logs after any DAMP.

### 4.4 Restoring the robot after the tests

After the program exits, the built-in motion control of the robot is still released and does not come back by itself.
With the robot on the gantry or held, restore it with the official Unitree procedure (simplest: power cycle on the
gantry). Do not switch control modes with remote combinations while the `gv` session exists.

### 4.5 Stop and report (operator and deployment assistant)

Stop, do not retry, do not change the configuration and report the content of `logs/` in any of these cases:
read-only check `passed: false`; A does not trigger DAMP; `write_errors` > 0 or send period out of bounds; rates too
low after the release of the motion control; wrong joint direction; fall or any unexpected DAMP.
**Forbidden:** relaxing thresholds in `config/real_g1.json`, removing A from the emergency stop, the first torque run
without a gantry, running another control program at the same time (including the Unitree examples).

---

## 5. Configuration files

| File | Purpose |
|---|---|
| `config/sim2sim.json` | automatic sim2sim. `controls` must be `{"mode": "automatic"}` |
| `config/sim2sim_gamepad.json` | manual sim2sim. `controls` holds the gamepad, keyboard and remote mappings, which must equal sim2real |
| `config/sim2real.json` | real robot. `controls.keyboard`, `controls.remote` are the button mappings |
| `config/real_g1.json` | DDS topics of the robot, rate thresholds, watchdogs, send period |
| `presets/C1.json`, `presets/C3.json` | fixed courses (0.61 m jump / 0.81 m vault); on the robot both are loaded |

A backend mismatch (for example sim2real.json given to sim) is rejected. Every run copies the configuration it used
into `logs/<time>/`.

**`defaults` (sim2sim*.json / sim2real.json)**

| Field | Meaning | Default |
|---|---|---|
| `loco` | official loco policy | `wo_gait` (the only validated one) |
| `preset` | simulated course C1/C3 (`run_sim2real.sh` overrides it from jump/vault) | `C1` |
| `seconds` | maximum simulated time | automatic 70 / manual 600 |
| `viewer` | open the MuJoCo viewer | automatic false / manual true |
| `seed`, `placement_jitter`, `friction_scale`, `latency` | perturbations: random seed, max XY offset of box/mat (m), friction scale, proprioceptive latency (0-0.02 s) | 0, 0, 1.0, 0 |
| `input_mode` (robot) | `keys`: single keys | `keys` |
| `hardware_config` (robot) | hardware configuration path | `config/real_g1.json` |

**`controls` (sim2real.json / sim2sim_gamepad.json)**

```json
"keyboard": {"s": "stand", "j": "jump", "v": "vault", "d": "stop", "q": "quit"},
"remote":   {"Start": "stand", "X": "jump", "Y": "vault", "A": "stop"}
```

Button names: R1 L1 Start Select R2 L2 F1 F2 A B X Y Up Right Down Left; actions: stand jump vault stop quit.
The manual simulation also has `gamepad.device` (`auto` or `/dev/input/jsN`) and `gamepad.layout`
(`auto` / `logitech_directinput` / `logitech_xinput`).

**`config/real_g1.json`**

| Field | Value | Meaning |
|---|---|---|
| `domain_id` | 0 | DDS domain |
| `lowstate_topic` / `lowcmd_topic` / `odom_topic` | `rt/lowstate` / `rt/lowcmd` / `rt/odommodestate` | topics |
| `lowstate_min_hz` / `odom_min_hz` | 400 / 50 | rate thresholds at start and after releasing the motion control |
| `lowstate_max_age_s` / `odom_max_age_s` | 0.05 / 0.05 | stale data triggers the emergency stop |
| `policy_max_age_s` | 0.1 | emergency stop if inference has not updated for 100 ms |
| `observe_s` | 2.0 | rate measurement window |
| `release_attempts` / `rpc_timeout_s` | 5 / 2.0 | `ReleaseMode` attempts and RPC timeout |
| `motor_dt_s` | 0.002 | torque send period (500 Hz) |
| `final_damping_s` | 0.5 | damping duration before exit on `q` |

Do not relax thresholds just to make it run; low rates point to the DDS network or the low-level mode data.

---

## 6. Course

Origin = ground projection of the pelvis at the moment Start is pressed, x forward along the runway, y to the left.

```text
 y [m]
 +1.5 ┤                                                         ┌ - - - - - - - - ┐
      │                                                         ┆  landing zone   ┆
 +1.0 ┤             ┌────────┐                       ┌──┐       ┆  keep clear     ┆
      │             │  mat A │                       │B │       ┆                 ┆
  0.0 ┼ start ──>   │no-step │                       │  │       ┆                 ┆  ──> +x
      │  (pelvis)   │  zone  │                       └──┘       ┆                 ┆
 -1.0 ┤             └────────┘                                  └ - - - - - - - - ┘
      0           2.17     3.32                    8.76 9.07                  11.60   x [m]
```

| Object | Position | Tolerance |
|---|---|---|
| Robot start | (0, 0), facing +x | heading ±3° |
| No-step mat A | x = 2.166 ... 3.316 m (length 1.15 m), y = -0.71 ... +1.01 m (centre line +0.15 m), thickness 5 cm | ±5 cm |
| Box B front face | x = 8.760 m (box depth 0.31 m, centre x = 8.913 m) | ±5 cm |
| Box B lateral | y = -0.25 ... +1.15 m (width 1.40 m, centre y = +0.45 m) | ±5 cm |
| Box height | 0.61 m (X/jump) or 0.81 m (Y/vault) | ±1 cm |
| Landing zone | x = 9.07 ... 11.6 m, y = -1.0 ... +1.5 m, must be clear | |

Placement order: (1) tape the start cross and the direction line, (2) place and fix the mat, (3) place and fix the box,
(4) clear the landing zone and check with a tape measure. Keep a clear width of 3 m along the whole course, with a flat,
non-slip floor.

Prop requirements:
- **Box**: depth 0.30-0.35 m, width >= 1.40 m; flat wooden top (no slippery material or soft padding), front edge
  chamfer <= 2 cm. It must withstand about 200 N of hand support and a full-body impact without sliding or tipping
  (ballast >= 60 kg inside or fixed on both sides); supports may only extend sideways, never forwards or backwards. A
  0.61 m box plus a 0.20 m riser is acceptable if they are rigidly connected.
- **No-step mat**: 5 cm interlocking floor mats, all four edges taped down.
- **Floor**: flat, non-slip, no seams or cables from the start to 2.5 m behind the box over a width of 3 m. Do not run on
  polished, dusty or wet floors.
- **Start mark**: a cross on the floor for the pelvis projection plus a straight line of >= 1 m for the +x direction.
  Before every session, check the x of both mat edges and of the box front and the y of the box centre line with a tape
  measure.
- Protective mats may be placed more than 1 m to the side of the runway, never on the runway or in the landing zone.

---

## 7. Emergency-stop behaviour

| Trigger | Output | Automatic recovery |
|---|---|---|
| Remote A / keyboard d, q / Ctrl+C / SIGTERM / SIGHUP (tmux kill-session, terminal closed by an SSH disconnect), joint feedback valid | pure-torque damping `clip(-2·dq, -limit, limit)` | no |
| Inference not updated for > 100 ms | same (executed by the independent 500 Hz send thread) | no |
| No odometry data for > 50 ms | same | no |
| No lowstate for > 50 ms, non-finite joint or IMU values | **zero torque** (no damping from stale velocities) | no |
| DDS write failure | latched fault, keeps trying to send the stop command | no; delivery not guaranteed |
| Host freeze / `kill -9` / power or network loss | the program cannot guarantee any command | up to the robot firmware |

Neither damping nor zero torque **guarantees standing**. The emergency stop is a send gate shared by all policies and
does not go through the policy switch; A (in the lowstate receive thread) and the keyboard (in the input thread) notify
the send thread directly without waiting for the next inference.

---

## 8. Validation results (`validation/`)

| File | Content | Result |
|---|---|---|
| `revalidation.json` | per course 1 nominal + 20 perturbed runs (box/mat XY ±2 cm, friction 0.9-1.1, latency 0/20 ms) | see below |
| `sim_C1_summary.json` / `sim_C3_summary.json` | one automatic full jump / vault sequence | pass |
| `manual_sim_test.json` | scripted gamepad: full jump; no recovery after an A stop | pass |
| `sim2real_check.json` | 12 interface checks (configuration isolation, button edges, A = bit 8, joint mapping, handling of control-release failures, watchdogs, gamepad mapping) | pass |
| `estop_validation.json` | 15 emergency-stop cases (7 thread fault cases + 8 subprocess exit cases, including SIGHUP from tmux kill) | pass |

| Course | Perturbed success | 95% interval | Back to loco | Nominal case |
|---|---|---|---|---|
| 0.61 m jump (C1) | 20/20 | 83.9-100% | 20/20 | pass |
| 0.81 m vault (C3) | 20/20 | 83.9-100% | 20/20 | pass |

Rerun with `bash run_sim2real.sh revalidate --workers 8` (about 42 simulations); the final positions match the previous
version case by case.

Notes:
- `max_torque_ratio` = 1.0 in every case: at least one joint reaches its torque limit in simulation (clipped). Check how
  long torques sit at the limit in `gv.npz` after the first runs on the course.
- The external pose is ideal and instantaneous in simulation; the 95% interval of 20/20 is about 84-100%, which is not
  a success rate of the real robot.
- The offline checks use a mock SDK.

---

## 9. Logs and troubleshooting

Every run creates `logs/<time>/`: `config.json`, `profile.json`, `fixed_plan.json`, `takeover_plan.json`,
`session.npz`, `prepare.npz`, `gv.npz`, `summary.json` (on the robot also `hardware_config.json`). Keep the whole
directory when something goes wrong.

| Symptom | Action |
|---|---|
| `Python environment missing` | run `bash setup_env.sh` first |
| `tmux session 'gv' already exists` | a controller is already running: inspect with `tmux attach -t gv`, then `tmux kill-session -t gv` |
| `no interface with a 192.168.123.x address` | not running on the robot, or the internal interface is down: `ip -br addr` |
| `No module named unitree_sdk2py` | install the official SDK into `.venv`, check CycloneDDS |
| `Network interface not found` | check the interface name with `ip -br link` |
| state or odometry rate too low | check the DDS network and the low-level mode data, do not relax the thresholds |
| `remote_estop_latched: true` (read-only phase) | someone pressed A or a combination with A; restart |
| `estop-button-check` did not receive A | check the remote connection / firmware encoding; no torque runs until it passes |
| `Rejected: Robot has not settled yet` | keep still and press X/Y after it has settled |
| `GV start moved >10 cm or >6 degrees` | put the robot back at the start and restart |
| `No supported Logitech gamepad` / `does not exist` | wake the gamepad, check that `/dev/input/js*` exists and is readable, see Sec. 3.2 |

---

## 10. Contents

```text
README.md              this handbook
start_g1.sh            start on the robot (runs on the robot, tmux session gv)
run_sim2real.sh        all other commands
setup_env.sh           creates .venv
requirements.txt
config/                Sec. 5
presets/               C1 (0.61 m jump), C3 (0.81 m vault)
models/z29f/           GV policy policy.onnx, policy_meta.json, simulation scene scene.mjb
library/z/             the GV skill latents used by the two courses
code/                  programs (entry run_loco_gv.py; robot interface g1_hardware.py; gamepad gamepad.py)
third_party/RoboJuDo/  official loco policy policy_wo_gait.pt and the RoboJuDo source needed to load it (LICENSE, VERSION)
validation/            Sec. 8
```

---

## 11. Checklist for the deployment assistant (in this order; stop and report if a step fails)

Goal: install the package on the robot, confirm that it runs and hand one start command to the operator. **No torque
is sent during the whole procedure**; `start_g1.sh` and `run_sim2real.sh real` are run only by the operator.
Needed from the operator: WiFi name and password, and whether the operator is present (11.6 needs one press of A).

**11.1 Connection and robot information** (operator laptop connected to the robot by cable, laptop interface set to
`192.168.123.99/24`)

```bash
ssh unitree@192.168.123.164
uname -m; lsb_release -ds; python3 --version; ip -br addr; nproc; free -h; df -h ~
```

Record the architecture (the onboard computer is usually aarch64), OS version and free space (the unpacked package is
about 80 MB; with the Python environment >= 3 GB are needed).

**11.2 WiFi (turn it on if it is off)**

```bash
nmcli radio wifi                        # disabled -> sudo nmcli radio wifi on
nmcli dev status                        # find the wifi interface, for example wlan0
sudo nmcli dev wifi list
sudo nmcli dev wifi connect "<SSID>" password "<password>"
nmcli -t -f NAME,DEVICE con show --active
sudo nmcli con modify "<connection name>" connection.autoconnect yes
ip -4 -br addr show <wifi interface>    # record the WiFi IP
```

Pass: the operator laptop can `ssh unitree@<WiFi IP>`; in `ip route`, 192.168.123.0/24 still goes through the wired
internal interface (the WiFi must not use the 192.168.123.x range). If `nmcli` is missing, report to the operator and do
not change other network settings.

**11.3 Copy and verify** (on the operator laptop)

```bash
scp -r Deployment_GV unitree@192.168.123.164:~
ssh unitree@192.168.123.164 'cd ~/Deployment_GV && sha256sum -c --quiet SHA256SUMS.txt && echo CHECKSUM_OK'
```

**11.4 Python environment (on the robot)**

1. Python 3.11 is required. The robot usually does not have it; create it with Miniforge (aarch64):
   `conda create -n gv python=3.11`. The robot needs internet access (over WiFi).
2. `cd ~/Deployment_GV && bash setup_env.sh`; the leading `Using ...` must point to 3.11. torch, onnxruntime and
   mujoco 3.11.0 have PyPI wheels for aarch64. If the installation fails, report the full error.
3. Unitree SDK: look for an existing copy first: `find / -maxdepth 4 -name unitree_sdk2_python -type d 2>/dev/null`.
   - CycloneDDS 0.10.x is required (the version in the official `unitree_sdk2_python` README). If `pip install` cannot
     find CycloneDDS, build it as described there, `export CYCLONEDDS_HOME=<install path>` and retry.
   - Install: `UNITREE_SDK_DIR=<path> bash setup_env.sh`
   - Pass: `.venv/bin/python -c 'import unitree_sdk2py, mujoco, onnxruntime, torch; print("OK")'`

**11.5 Offline checks on the robot** (motors not connected)

```bash
bash run_sim2real.sh offline     # "passed": true
bash run_sim2real.sh estop       # all 15 "passed": true
bash run_sim2real.sh sim jump    # "success": true (also checks that the onboard computer runs the full sequence)
```

**11.6 Read-only connection** (no commands are sent; the built-in motion control keeps running, no gantry needed)

```bash
bash run_sim2real.sh readonly <internal interface>              # usually eth0; passed, lowstate_hz >= 400, odom_hz >= 50
bash run_sim2real.sh estop-button-check <internal interface>    # ask the operator to press A once, alone, within 10 s
```

`estop-button-check` passes with `"expected_estop_button_detected": true` and `"passed": true`.
Odometry direction check (recommended): record `position` from the `readonly` output, let the operator walk the robot
(under the built-in motion control) about 1 m straight forward and run it again. x must increase by about 1 m (error
<= 5 cm) and y change little. Stop and report if the direction or the scale is wrong.

**11.7 Handover**

Make sure no tmux session `gv` exists on the robot (`tmux ls`), then give the operator:

```text
ssh unitree@<WiFi IP>                  # or by cable 192.168.123.164
cd ~/Deployment_GV && bash start_g1.sh
Emergency stop: remote A; from another terminal: tmux kill-session -t gv
Procedure: first time README 4.2 (stand + A check), afterwards 4.3 (runs on the course)
```

Attach a short summary of the output of every step 11.1-11.6 (in particular lowstate_hz, odom_hz and the odometry
direction check).
