# wuji-sim

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/wuji-technology/wuji-sim)](https://github.com/wuji-technology/wuji-sim/releases)

[Chinese version](README_zh.md)

<p><img src="docs/images/hand2_2-hero-four-sim-demo-20261215.gif" width="880" alt="Right hand moving open, fist, pinch, open in MuJoCo, MuJoCo Warp, Isaac Lab and MotrixSim"></p>

**wuji-sim is the official simulation setup for the WUJI Hand 2.**

Making a simulated hand behave like the real one takes careful configuration. wuji-sim provides a minimal, checked configuration for MuJoCo, MuJoCo Warp, Isaac Lab and MotrixSim. The support matrix below shows what is checked on each simulator. Build your own tasks on top of it; more simulators will follow. The WUJI Hand 2 is a five-fingered dexterous hand with 20 actuated joints; its PD gains and joint parameters in this repository are set up to match the real hand (see [Control Mode](#control-mode)).

## Table of Contents

- [Support Matrix](#support-matrix)
- [Quick Start](#quick-start)
- [Examples](#examples)
- [Control Mode](#control-mode)
- [Requirements](#requirements)
- [Known Limitations](#known-limitations)
- [Release Notes](#release-notes)
- [Related](#related)
- [Contact](#contact)

## Support Matrix

| | MuJoCo | MuJoCo Warp | Isaac Lab | MotrixSim |
| :--- | :--- | :--- | :--- | :--- |
| Tested with | mujoco 3.11.0 | mujoco-warp 3.11.0, warp-lang 1.17.0 | Isaac Lab 3.0.0, Isaac Sim 6.2.0.0 | motrixsim 1.0.0 |
| Asset | MJCF | MJCF | USD | MJCF |
| Control mode | Position targets and MIT commands | Position targets and MIT commands | Position targets and MIT commands | Position targets and MIT commands |
| Kinematics (fingertip position) | Sim-checked | Sim-checked | Sim-checked | Sim-checked |
| Inertia | Sim-checked | Sim-checked | Sim-checked | Sim-checked |
| Self-collision (test motions) | Sim-checked | Sim-checked | Sim-checked | Not validated |
| Joint tracking (free space) | Real-to-sim compared | Real-to-sim compared | Real-to-sim compared | Real-to-sim compared |
| Joint tracking (under load) | Not validated | Not validated | Not validated | Not validated |
| Fingertip force | Not validated | Not validated | Not validated | Not validated |
| Joint torque limits | Not validated | Not validated | Not validated | Not validated |

- **Sim-checked** — checked in simulation only, not on the real hand.
- **Real-to-sim compared** — real-hand recordings are replayed in simulation and the error is reported; there is no pass threshold.
- **Not validated** — not checked yet.

<p><img src="docs/images/sim-vs-real-fingerdance-20261119.gif" width="480" alt="Right-hand real and simulated finger-dance replay"></p>

The real right hand (amber) and wuji-sim (blue), both translucent, replay the same commands; where they overlap the colours blend, where they differ they separate.

## Quick Start

### 1. Install

wuji-sim uses [Pixi](https://pixi.sh) 0.84.1 or newer and runs on Linux x86-64 with glibc 2.35 or newer (for
example Ubuntu 22.04 or later). Install the environment of each simulator you need:

```bash
git clone https://github.com/wuji-technology/wuji-sim.git
cd wuji-sim

pixi install --locked -e mujoco        # MuJoCo (CPU)
pixi install --locked -e mujoco-warp   # MuJoCo Warp (NVIDIA GPU)
pixi install --locked -e isaaclab      # Isaac Lab on Isaac Sim (NVIDIA RTX GPU)
pixi install --locked -e motrixsim     # MotrixSim (CPU physics; images need a Vulkan driver)
```

Each environment also installs the hand model (`wuji-hand2-2-description`).

### 2. Run one example per simulator

#### MuJoCo

```bash
pixi run -e mujoco python examples/mujoco/01_load_and_view.py --hand right
```

#### MuJoCo Warp

Needs an NVIDIA GPU with CUDA.

```bash
pixi run -e mujoco-warp python examples/mujoco_warp/01_load_and_step.py --hand right
```

#### Isaac Lab

Needs an NVIDIA RTX GPU, and Isaac Sim asks you to accept the NVIDIA Omniverse EULA on first launch (see
[Requirements](#requirements)).

```bash
pixi run -e isaaclab python examples/isaaclab/01_load_and_view.py --hand right
```

#### MotrixSim

Physics runs on the CPU; the viewer window and the images use MotrixSim's own renderer, which needs a Vulkan
driver (GPU, or Mesa lavapipe on CPU; see [Requirements](#requirements)).

```bash
pixi run -e motrixsim python examples/motrixsim/01_load_and_step.py --hand right
```

The examples open a viewer window by default and write a small JSON record of the run; add `--headless` to run
without a window, for automation or on machines without a display, and to also write images, videos and CSV
files. Each run prints `record: <path>.json`. Every run writes a new record named after its start time, so runs never
overwrite each other and nothing needs cleaning up between them. Without `--output-dir`, outputs go to
`artifacts/runs-<YYYYMMDD>/` at the repository root, or in the current directory when the code is not in a git
checkout. See [examples/README.md](examples/README.md) for every command, flag and output.

## Examples

| # | Example | MuJoCo | MuJoCo Warp | Isaac Lab | MotrixSim |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 01 | Load and view | [<img src="docs/images/examples/example-01-load-view-mujoco-demo-20261119.png" height="160" alt="Right hand at qpos = 0, MuJoCo">](examples/mujoco/01_load_and_view.py) | [<img src="docs/images/examples/example-01-load-view-mujoco-warp-demo-20261119.png" height="160" alt="Right hand at qpos = 0, MuJoCo Warp">](examples/mujoco_warp/01_load_and_step.py) | [<img src="docs/images/examples/example-01-load-view-isaaclab-demo-20261119.png" height="160" alt="Right hand at qpos = 0, Isaac Lab">](examples/isaaclab/01_load_and_view.py) | [<img src="docs/images/examples/example-01-load-view-motrixsim-demo-20261215.png" height="160" alt="Right hand at qpos = 0, MotrixSim">](examples/motrixsim/01_load_and_step.py) |
| 02 | Preset poses | [<img src="docs/images/examples/example-02-preset-poses-mujoco-demo-20261119.png" height="160" alt="Left hand in the pinch pose, MuJoCo">](examples/mujoco/02_preset_poses.py) | [<img src="docs/images/examples/example-02-preset-poses-mujoco-warp-demo-20261119.png" height="160" alt="Left hand in the pinch pose, MuJoCo Warp">](examples/mujoco_warp/02_preset_poses.py) | [<img src="docs/images/examples/example-02-preset-poses-isaaclab-demo-20261119.png" height="160" alt="Left hand in the pinch pose, Isaac Lab">](examples/isaaclab/02_preset_poses.py) | [<img src="docs/images/examples/example-02-preset-poses-motrixsim-demo-20261215.png" height="160" alt="Left hand in the pinch pose, MotrixSim">](examples/motrixsim/02_preset_poses.py) |
| 03 | MIT tracking | [<img src="docs/images/examples/example-03-mit-tracking-mujoco-demo-20261119.gif" height="160" alt="Right hand MIT tracking through open, half-grip, fist, open, pinch, and open poses, MuJoCo">](examples/mujoco/03_mit_tracking.py) | [<img src="docs/images/examples/example-03-mit-tracking-mujoco-warp-demo-20261119.gif" height="160" alt="Right hand MIT tracking, MuJoCo Warp">](examples/mujoco_warp/03_mit_tracking.py) | [<img src="docs/images/examples/example-03-mit-tracking-isaaclab-demo-20261119.gif" height="160" alt="Right hand MIT tracking, Isaac Lab">](examples/isaaclab/03_mit_tracking.py) | [<img src="docs/images/examples/example-03-mit-tracking-motrixsim-demo-20261215.gif" height="160" alt="Right hand MIT tracking, MotrixSim">](examples/motrixsim/03_mit_tracking.py) |
| 04 | Joint sweep | [<img src="docs/images/examples/example-04-joint-sweep-mujoco-demo-20261119.gif" height="160" alt="Left hand during a joint sweep, MuJoCo">](examples/mujoco/04_sweep_joints.py) | [<img src="docs/images/examples/example-04-joint-sweep-mujoco-warp-demo-20261119.gif" height="160" alt="Left hand during a joint sweep, MuJoCo Warp">](examples/mujoco_warp/04_sweep_joints.py) | [<img src="docs/images/examples/example-04-joint-sweep-isaaclab-demo-20261119.gif" height="160" alt="Left hand during a joint sweep, Isaac Lab">](examples/isaaclab/04_sweep_joints.py) | [<img src="docs/images/examples/example-04-joint-sweep-motrixsim-demo-20261215.gif" height="160" alt="Left hand during a joint sweep, MotrixSim">](examples/motrixsim/04_sweep_joints.py) |
| 05 | Parallel environments | — | [<img src="docs/images/examples/example-05-parallel-environments-mujoco-warp-demo-20261119.gif" height="160" alt="Four right-hand Warp worlds in a 2x2 grid with different poses">](examples/mujoco_warp/05_multi_world.py) | [<img src="docs/images/examples/example-05-parallel-environments-isaaclab-demo-20261119.gif" height="160" alt="Four right-hand Isaac Lab environments with different poses">](examples/isaaclab/05_parallel_envs.py) | [<img src="docs/images/examples/example-05-parallel-environments-motrixsim-demo-20261215.gif" height="160" alt="Four right-hand MotrixSim worlds in a 2x2 grid with different poses">](examples/motrixsim/05_multi_world.py) |
| 06 | Pen spin | [<img src="docs/images/examples/example-06-pen-spin-mujoco-demo-20261215.gif" height="160" alt="Right hand spinning a pen under a published policy, MuJoCo, played in real time">](examples/mujoco/06_pen_spin.py) | [<img src="docs/images/examples/example-06-pen-spin-mujoco-warp-demo-20261215.gif" height="160" alt="Right hand spinning a pen under a published policy, MuJoCo Warp, played in real time">](examples/mujoco_warp/06_pen_spin.py) | [<img src="docs/images/examples/example-06-pen-spin-isaaclab-demo-20261215.gif" height="160" alt="Right hand spinning a pen under a published policy, Isaac Lab, played in real time">](examples/isaaclab/06_pen_spin.py) | [<img src="docs/images/examples/example-06-pen-spin-motrixsim-demo-20261215.gif" height="160" alt="Right hand spinning a pen under a published policy, MotrixSim, played in real time">](examples/motrixsim/06_pen_spin.py) |

— : no example for this simulator.

Every example takes `--hand left` or `--hand right`, except 06, which replays a right-hand policy and takes only
`--hand right`. Long descriptions, per-simulator commands, flags and the run record format are in
[examples/README.md](examples/README.md).

## Control Mode

wuji-sim drives the joints with one PD law (`kp`, `kd`), sent either as position targets or as MIT commands matching the `mit_v2` control mode of the WUJI Hand 2 SDK. Gains and torques use the same physical units as the SDK, so no unit conversion is needed between the real hand and simulation.

|Quantity|Meaning|Unit|
|---|---|---|
|`kp`|stiffness|N·m/rad|
|`kd`|damping|N·m·s/rad|
|`tau_limit`|joint torque limit|N·m|
|`qd_des`|reference velocity|rad/s|
|`tau_ff`|feed-forward torque|N·m|

Each simulator applies them directly, with no unit conversion:

```
tau = clip(kp * (clip(q_des, q_min, q_max) - q) + kd * (qd_des - qd) + tau_ff, -tau_limit, tau_limit)
```

Set `kp`, `kd` and `tau_limit` once, at load or before stepping. Each step then sends a command in one of two
ways:

- `set_mit_command(loaded, q_des, qd_des, tau_ff)` sends all three terms, like `JointCommand(position, velocity,
  effort)` in the SDK's `mit_v2` mode.
- `set_position_target(loaded, q_des)` applies the same law with `qd_des = 0` and `tau_ff = 0`.

Both clamp `q_des` to the joint range `[q_min, q_max]` first, as in
[wuji-mjlab](https://github.com/wuji-technology/wuji-mjlab) training, and the torque limit applies to the sum of the
three terms. Isaac Lab folds `tau_ff` into the joint drive's velocity target, so a joint with nonzero `tau_ff`
needs `kd > 0`.

Examples 03–05 send `q_des` with a reference velocity `qd_des` and `tau_ff = 0`; 01, 02 and 06 send only the joint
target. Isaac Lab example 01 and examples 03–05 use `kp = 1.0` N·m/rad and `kd = 0.03` N·m·s/rad on every joint; 06
uses the pen-spinning policy's per-joint gains.

SDK names: Python `ControlMode.MitV2`, C `WUJI_CONTROL_MODE_MIT_V2`, mode string `"mit_v2"`.

## Requirements

| Simulator | Version | Pixi environment | Timestep | GPU |
| :--- | :--- | :--- | :--- | :--- |
| MuJoCo | mujoco 3.11.0 | `mujoco` | 0.005 s | Not needed |
| MuJoCo Warp | mujoco-warp 3.11.0, warp-lang 1.17.0 | `mujoco-warp` | 0.005 s | NVIDIA GPU with CUDA |
| Isaac Lab | Isaac Lab 3.0.0 on Isaac Sim 6.2.0.0 | `isaaclab` | 0.005 s | NVIDIA RTX GPU |
| MotrixSim | motrixsim 1.0.0 | `motrixsim` | 0.005 s | Vulkan driver for images and the viewer (GPU, or Mesa lavapipe on CPU) |

- The `mujoco`, `mujoco-warp` and `motrixsim` environments resolve Python 3.11; `isaaclab` resolves Python 3.12
  (Isaac Lab 3.0's requirement).
- Every environment builds for one platform: Linux x86-64 (`linux-64`) with glibc 2.35 or newer, for example
  Ubuntu 22.04 or later. Installing needs Pixi 0.84.1 or newer; older Pixi versions stop with an error asking
  you to update Pixi (`pixi self-update`).
- The hand model is the `wuji-hand2-2-description` 2026.12.21 package (the glove version of `hand2_2`, released
  from wuji-description `v2026.12.21`), pinned in `pixi.lock`; its digest is pinned in `assets-expected.toml`.
- MuJoCo Warp compiles and runs its `warp-lang` kernels on a CUDA device.
- The `mujoco` and `mujoco-warp` environments render offscreen through EGL (`MUJOCO_GL=egl` by default). On a
  machine without an NVIDIA GPU driver they need Mesa's software EGL; on Ubuntu:
  `sudo apt-get install libegl1 libopengl0`.
- The `isaaclab` environment installs Isaac Lab 3.0.0, Isaac Sim 6.2.0.0 and PyTorch 2.11.0 (CUDA 13.0
  wheels) from the public NVIDIA and PyTorch package indexes. It needs an NVIDIA RTX GPU that meets the
  [Isaac Sim 6.2.0 requirements](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/requirements.html),
  and an NVIDIA Linux driver of 595.58.03 or newer; GPUs without RT cores, such as A100 and H100, are not
  supported.
- **NVIDIA EULA:** Isaac Sim asks you to accept the
  [NVIDIA Omniverse License Agreement](https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html)
  the first time it starts. Read it before you accept. To accept it without the prompt, set
  `OMNI_KIT_ACCEPT_EULA=YES` in the shell that runs Isaac Sim; this repository never sets it for you.
- MotrixSim computes its physics on the CPU and draws its images and viewer window with its own renderer, which
  uses Vulkan rather than EGL and needs a Vulkan driver (a GPU driver, or Mesa lavapipe on CPU). `--headless` needs no
  display; the viewer window does. The `motrixsim` environment bundles `libvulkan-loader` 1.4.363.

## Known Limitations
- **Not identified:** joint friction and passive damping are set to zero.
- **Not modeled:** the thumb's angle-dependent static torque, tactile sensing, and motor and firmware dynamics.

Simulator details: [docs/platforms.md](docs/platforms.md).

## Release Notes

The changes in each release are listed on the [release notes page](https://docs.wuji.tech/docs/en/release-notes) of the WUJI Docs Center.

## Related
- [wuji-description](https://github.com/wuji-technology/wuji-description): the hand models, also on PyPI as [`wuji-hand2-2-description`](https://pypi.org/project/wuji-hand2-2-description/).
- [WUJI Docs Center](https://docs.wuji.tech): product documentation.
- [examples/README.md](examples/README.md) and [docs/platforms.md](docs/platforms.md): commands and platform notes.

## Acknowledgements

Thanks to [Motphys](https://github.com/Motphys) for contributing the MotrixSim backend in [wuji-sim#2](https://github.com/wuji-technology/wuji-sim/pull/2).

## Contact

For any questions, please contact [support@wuji.tech](mailto:support@wuji.tech).
