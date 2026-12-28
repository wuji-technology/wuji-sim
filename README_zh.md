# wuji-sim

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/wuji-technology/wuji-sim)](https://github.com/wuji-technology/wuji-sim/releases)

[English](README.md)

<p><img src="docs/images/hand2_2-hero-four-sim-demo-20261215.gif" width="880" alt="右手在 MuJoCo、MuJoCo Warp、Isaac Lab 和 MotrixSim 中依次张开、握拳、捏合、张开"></p>

**wuji-sim 是 WUJI Hand 2 的官方仿真配置。**

要让仿真手表现得像真机，需要仔细配置。wuji-sim 为 MuJoCo、MuJoCo Warp、Isaac Lab 和 MotrixSim 提供一套经过检查的最小配置，下方的支持矩阵列出了每个仿真器检查了哪些内容。你可以在此基础上构建自己的任务；后续将支持更多仿真器。WUJI Hand 2 是一只五指、20 个驱动关节的灵巧手；本仓库中的 PD 增益和关节参数按真机的行为设置（见[控制模式](#控制模式)）。

## 目录

- [支持矩阵](#支持矩阵)
- [快速开始](#快速开始)
- [示例](#示例)
- [控制模式](#控制模式)
- [环境要求](#环境要求)
- [已知局限](#已知局限)
- [发布记录](#发布记录)
- [相关链接](#相关链接)
- [联系我们](#联系我们)

## 支持矩阵

| | MuJoCo | MuJoCo Warp | Isaac Lab | MotrixSim |
| :--- | :--- | :--- | :--- | :--- |
| 测试版本 | mujoco 3.11.0 | mujoco-warp 3.11.0, warp-lang 1.17.0 | Isaac Lab 3.0.0, Isaac Sim 6.2.0.0 | motrixsim 1.0.0 |
| 资产 | MJCF | MJCF | USD | MJCF |
| 控制模式 | 位置目标与 MIT 指令 | 位置目标与 MIT 指令 | 位置目标与 MIT 指令 | 位置目标与 MIT 指令 |
| 运动学（指尖位置） | Sim-checked | Sim-checked | Sim-checked | Sim-checked |
| 惯量 | Sim-checked | Sim-checked | Sim-checked | Sim-checked |
| 自碰撞（测试动作） | Sim-checked | Sim-checked | Sim-checked | Not validated |
| 关节跟踪（空载） | Real-to-sim compared | Real-to-sim compared | Real-to-sim compared | Real-to-sim compared |
| 关节跟踪（负载） | Not validated | Not validated | Not validated | Not validated |
| 指尖力 | Not validated | Not validated | Not validated | Not validated |
| 关节力矩限制 | Not validated | Not validated | Not validated | Not validated |

- **Sim-checked** — 仅在仿真中检查，未在真机上检查。
- **Real-to-sim compared** — 把真机采集的指令在仿真中重放，并报告误差；未设验收阈值。
- **Not validated** — 尚未检查。

<p><img src="docs/images/sim-vs-real-fingerdance-20261119.gif" width="480" alt="真机与仿真右手指舞回放对比"></p>

真机右手（琥珀色）与 wuji-sim（蓝色）均为半透明，执行同一指令序列；重合处颜色混合，偏差处颜色分开。

## 快速开始

### 1. 安装

wuji-sim 使用 [Pixi](https://pixi.sh) 0.84.1 或更新版本，运行于 glibc 2.35 或更新版本的 Linux x86-64（如 Ubuntu 22.04
或更新版本）。按需安装各仿真器的环境：

```bash
git clone https://github.com/wuji-technology/wuji-sim.git
cd wuji-sim

pixi install --locked -e mujoco        # MuJoCo (CPU)
pixi install --locked -e mujoco-warp   # MuJoCo Warp (NVIDIA GPU)
pixi install --locked -e isaaclab      # Isaac Lab on Isaac Sim (NVIDIA RTX GPU)
pixi install --locked -e motrixsim     # MotrixSim (CPU physics; images need a Vulkan driver)
```

每个环境都会同时安装手部模型（`wuji-hand2-2-description`）。

### 2. 每个仿真器运行一个示例

#### MuJoCo

```bash
pixi run -e mujoco python examples/mujoco/01_load_and_view.py --hand right
```

#### MuJoCo Warp

需要带 CUDA 的 NVIDIA GPU。

```bash
pixi run -e mujoco-warp python examples/mujoco_warp/01_load_and_step.py --hand right
```

#### Isaac Lab

需要 NVIDIA RTX GPU；Isaac Sim 首次启动时会要求接受 NVIDIA Omniverse EULA（见[环境要求](#环境要求)）。

```bash
pixi run -e isaaclab python examples/isaaclab/01_load_and_view.py --hand right
```

#### MotrixSim

物理在 CPU 上计算；查看器窗口和图片由 MotrixSim 自带的渲染器绘制，需要 Vulkan 驱动（GPU，或 CPU 上的 Mesa lavapipe；见[环境要求](#环境要求)）。

```bash
pixi run -e motrixsim python examples/motrixsim/01_load_and_step.py --hand right
```

示例默认打开查看器窗口，并写一份小的 JSON 运行记录；在自动化或没有显示器的机器上，加 `--headless`
即可不开窗口运行，同时还会写出图片、视频和 CSV 文件。每次运行都会打印 `record: <path>.json`，并按启动时间写一份新记录，运行之间互不覆盖，也无需清理。不指定 `--output-dir`
时，输出写入仓库根目录下的 `artifacts/runs-<YYYYMMDD>/`；代码不在 git 仓库中时，写入当前目录下的 `artifacts/runs-<YYYYMMDD>/`。全部命令、参数和输出见
[examples/README.md](examples/README.md)。

## 示例

| # | 示例 | MuJoCo | MuJoCo Warp | Isaac Lab | MotrixSim |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 01 | 加载与查看 | [<img src="docs/images/examples/example-01-load-view-mujoco-demo-20261119.png" height="160" alt="右手在 qpos = 0,MuJoCo">](examples/mujoco/01_load_and_view.py) | [<img src="docs/images/examples/example-01-load-view-mujoco-warp-demo-20261119.png" height="160" alt="右手在 qpos = 0,MuJoCo Warp">](examples/mujoco_warp/01_load_and_step.py) | [<img src="docs/images/examples/example-01-load-view-isaaclab-demo-20261119.png" height="160" alt="右手在 qpos = 0,Isaac Lab">](examples/isaaclab/01_load_and_view.py) | [<img src="docs/images/examples/example-01-load-view-motrixsim-demo-20261215.png" height="160" alt="右手在 qpos = 0,MotrixSim">](examples/motrixsim/01_load_and_step.py) |
| 02 | 预设姿态 | [<img src="docs/images/examples/example-02-preset-poses-mujoco-demo-20261119.png" height="160" alt="左手捏合姿态,MuJoCo">](examples/mujoco/02_preset_poses.py) | [<img src="docs/images/examples/example-02-preset-poses-mujoco-warp-demo-20261119.png" height="160" alt="左手捏合姿态,MuJoCo Warp">](examples/mujoco_warp/02_preset_poses.py) | [<img src="docs/images/examples/example-02-preset-poses-isaaclab-demo-20261119.png" height="160" alt="左手捏合姿态,Isaac Lab">](examples/isaaclab/02_preset_poses.py) | [<img src="docs/images/examples/example-02-preset-poses-motrixsim-demo-20261215.png" height="160" alt="左手捏合姿态,MotrixSim">](examples/motrixsim/02_preset_poses.py) |
| 03 | MIT 跟踪 | [<img src="docs/images/examples/example-03-mit-tracking-mujoco-demo-20261119.gif" height="160" alt="右手 MIT 跟踪：张开、半握、握拳、张开、捏合、张开,MuJoCo">](examples/mujoco/03_mit_tracking.py) | [<img src="docs/images/examples/example-03-mit-tracking-mujoco-warp-demo-20261119.gif" height="160" alt="右手 MIT 跟踪,MuJoCo Warp">](examples/mujoco_warp/03_mit_tracking.py) | [<img src="docs/images/examples/example-03-mit-tracking-isaaclab-demo-20261119.gif" height="160" alt="右手 MIT 跟踪,Isaac Lab">](examples/isaaclab/03_mit_tracking.py) | [<img src="docs/images/examples/example-03-mit-tracking-motrixsim-demo-20261215.gif" height="160" alt="右手 MIT 跟踪,MotrixSim">](examples/motrixsim/03_mit_tracking.py) |
| 04 | 关节扫动 | [<img src="docs/images/examples/example-04-joint-sweep-mujoco-demo-20261119.gif" height="160" alt="左手关节扫动,MuJoCo">](examples/mujoco/04_sweep_joints.py) | [<img src="docs/images/examples/example-04-joint-sweep-mujoco-warp-demo-20261119.gif" height="160" alt="左手关节扫动,MuJoCo Warp">](examples/mujoco_warp/04_sweep_joints.py) | [<img src="docs/images/examples/example-04-joint-sweep-isaaclab-demo-20261119.gif" height="160" alt="左手关节扫动,Isaac Lab">](examples/isaaclab/04_sweep_joints.py) | [<img src="docs/images/examples/example-04-joint-sweep-motrixsim-demo-20261215.gif" height="160" alt="左手关节扫动,MotrixSim">](examples/motrixsim/04_sweep_joints.py) |
| 05 | 并行环境 | — | [<img src="docs/images/examples/example-05-parallel-environments-mujoco-warp-demo-20261119.gif" height="160" alt="Warp 四个不同姿态的右手环境，2×2 网格">](examples/mujoco_warp/05_multi_world.py) | [<img src="docs/images/examples/example-05-parallel-environments-isaaclab-demo-20261119.gif" height="160" alt="Isaac Lab 四个不同姿态的右手环境">](examples/isaaclab/05_parallel_envs.py) | [<img src="docs/images/examples/example-05-parallel-environments-motrixsim-demo-20261215.gif" height="160" alt="MotrixSim 四个不同姿态的右手环境，2×2 网格">](examples/motrixsim/05_multi_world.py) |
| 06 | 转笔 | [<img src="docs/images/examples/example-06-pen-spin-mujoco-demo-20261215.gif" height="160" alt="右手按已发布策略转笔,MuJoCo,实时速度播放">](examples/mujoco/06_pen_spin.py) | [<img src="docs/images/examples/example-06-pen-spin-mujoco-warp-demo-20261215.gif" height="160" alt="右手按已发布策略转笔,MuJoCo Warp,实时速度播放">](examples/mujoco_warp/06_pen_spin.py) | [<img src="docs/images/examples/example-06-pen-spin-isaaclab-demo-20261215.gif" height="160" alt="右手按已发布策略转笔,Isaac Lab,实时速度播放">](examples/isaaclab/06_pen_spin.py) | [<img src="docs/images/examples/example-06-pen-spin-motrixsim-demo-20261215.gif" height="160" alt="右手按已发布策略转笔,MotrixSim,实时速度播放">](examples/motrixsim/06_pen_spin.py) |

—：该仿真器没有此示例。

每个示例都接受 `--hand left` 或 `--hand right`；06 回放的是右手策略，只接受 `--hand right`。完整说明、各仿真器的命令、参数和运行记录格式见
[examples/README.md](examples/README.md)。

## 控制模式

wuji-sim 用一条 PD 控制律（参数 `kp`、`kd`）驱动关节，指令可以按位置目标发，也可以按与 WUJI Hand 2 SDK `mit_v2` 控制模式一致的 MIT 指令发。增益和力矩使用与 SDK 相同的物理单位，真机和仿真之间不需要做单位换算。

|量|含义|单位|
|---|---|---|
|`kp`|刚度|N·m/rad|
|`kd`|阻尼|N·m·s/rad|
|`tau_limit`|关节力矩上限|N·m|
|`qd_des`|参考速度|rad/s|
|`tau_ff`|前馈力矩|N·m|

各仿真器直接应用这些值，不做单位换算：

```
tau = clip(kp * (clip(q_des, q_min, q_max) - q) + kd * (qd_des - qd) + tau_ff, -tau_limit, tau_limit)
```

`kp`、`kd` 和 `tau_limit` 在加载时或开始步进前设置一次。之后每步用以下两种方式之一发指令：

- `set_mit_command(loaded, q_des, qd_des, tau_ff)` 发全部三项，对应 SDK `mit_v2` 模式下的 `JointCommand(position, velocity, effort)`。
- `set_position_target(loaded, q_des)` 是同一条控制律，取 `qd_des = 0`、`tau_ff = 0`。

两者都先把 `q_des` 钳到关节范围 `[q_min, q_max]`，与 [wuji-mjlab](https://github.com/wuji-technology/wuji-mjlab) 训练一致；力矩上限作用于三项之和。Isaac Lab 把 `tau_ff` 折进关节驱动的速度目标，所以 `tau_ff` 非零的关节需要 `kd > 0`。

示例 03–05 发 `q_des` 加参考速度 `qd_des`，`tau_ff = 0`；示例 01、02 和 06 仅发关节目标。Isaac Lab 示例 01 和示例 03–05 对所有关节取 `kp = 1.0` N·m/rad、`kd = 0.03` N·m·s/rad；06 使用转笔策略的逐关节增益。

SDK 中的名称：Python `ControlMode.MitV2`，C `WUJI_CONTROL_MODE_MIT_V2`，模式字符串 `"mit_v2"`。

## 环境要求

| 仿真器 | 版本 | Pixi 环境 | 时间步 | GPU |
| :--- | :--- | :--- | :--- | :--- |
| MuJoCo | mujoco 3.11.0 | `mujoco` | 0.005 s | 不需要 |
| MuJoCo Warp | mujoco-warp 3.11.0、warp-lang 1.17.0 | `mujoco-warp` | 0.005 s | 带 CUDA 的 NVIDIA GPU |
| Isaac Lab | Isaac Lab 3.0.0，运行于 Isaac Sim 6.2.0.0 | `isaaclab` | 0.005 s | NVIDIA RTX GPU |
| MotrixSim | motrixsim 1.0.0 | `motrixsim` | 0.005 s | 出图和查看器需要 Vulkan 驱动（GPU，或 CPU 上的 Mesa lavapipe） |

- `mujoco`、`mujoco-warp` 和 `motrixsim` 环境解析到 Python 3.11；`isaaclab` 环境解析到 Python 3.12（Isaac Lab 3.0
  的要求）。
- 所有环境只为一个平台构建：glibc 2.35 或更新版本的 Linux x86-64（`linux-64`），如 Ubuntu 22.04 或更新版本。
  安装需要 Pixi 0.84.1 或更新版本；更旧的 Pixi 会报错退出，提示更新 Pixi（`pixi self-update`）。
- 手部模型是 `wuji-hand2-2-description` 2026.12.21 包（`hand2_2` 的手套版本，发布自 wuji-description
  `v2026.12.21`），锁定在 `pixi.lock` 中；其摘要固定在 `assets-expected.toml` 中。
- MuJoCo Warp 在 CUDA 设备上编译并运行 `warp-lang` 内核。
- `mujoco` 与 `mujoco-warp` 环境通过 EGL 离屏渲染（默认 `MUJOCO_GL=egl`）。在没有 NVIDIA GPU 驱动的机器上，需要安装
  Mesa 软件 EGL；Ubuntu 上为 `sudo apt-get install libegl1 libopengl0`。
- `isaaclab` 环境从公开的 NVIDIA 与 PyTorch 软件包索引安装 Isaac Lab 3.0.0、Isaac Sim 6.2.0.0 和 PyTorch 2.11.0
  （CUDA 13.0 wheel）。它需要驱动版本不低于 595.58.03 的 NVIDIA Linux 驱动，以及满足
  [Isaac Sim 6.2.0 要求](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/requirements.html)的 NVIDIA RTX
  GPU；不支持没有 RT Core 的 GPU（如 A100、H100）。
- **NVIDIA EULA：** Isaac Sim 首次启动时会要求接受
  [NVIDIA Omniverse License Agreement](https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html)。
  接受前请先阅读。若要跳过提示直接接受，在运行 Isaac Sim 的 shell 中设置 `OMNI_KIT_ACCEPT_EULA=YES`；本仓库不会替你设置。
- MotrixSim 的物理在 CPU 上计算，图片和查看器窗口由它自带的渲染器绘制。该渲染器使用 Vulkan 而不是 EGL，需要 Vulkan
  驱动（GPU 驱动，或 CPU 上的 Mesa lavapipe）。`--headless` 不需要显示器，查看器窗口需要。`motrixsim` 环境内置
  `libvulkan-loader` 1.4.363。

## 已知局限
- **未识别：** 关节摩擦和被动阻尼设为零。
- **未建模：** 拇指随关节角度变化的静态力矩、触觉，以及电机与固件动力学。

仿真器细节见 [docs/platforms.md](docs/platforms.md)。

## 发布记录

各版本的变更见 WUJI Docs Center 的[发布记录](https://docs.wuji.tech/docs/en/release-notes)页面。

## 相关链接
- [wuji-description](https://github.com/wuji-technology/wuji-description)：手部模型，也以 [`wuji-hand2-2-description`](https://pypi.org/project/wuji-hand2-2-description/) 发布在 PyPI 上。
- [WUJI Docs Center](https://docs.wuji.tech)：产品文档。
- [examples/README.md](examples/README.md) 和 [docs/platforms.md](docs/platforms.md)：命令与平台说明。

## 致谢

感谢 [Motphys](https://github.com/Motphys) 在 [wuji-sim#2](https://github.com/wuji-technology/wuji-sim/pull/2) 中贡献 MotrixSim 后端。

## 联系我们

如有任何问题，请联系 [support@wuji.tech](mailto:support@wuji.tech)。
