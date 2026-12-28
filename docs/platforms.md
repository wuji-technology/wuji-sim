# Platform Profiles

Simulator settings live in `wuji_sim/profiles/mujoco.toml`, `mujoco_warp.toml`, `isaaclab.toml` and
`motrixsim.toml`; hand model values (geometry, inertia, joint ranges) are not stored there. Every parameter has a
`value` and `unit`. A `source` says where a value comes from, in one of four forms: `default: <project> <version>`
(an upstream default), `choice` (a value wuji-sim selected), `estimate` or `estimate: <basis>`, and
`measured: <reference>`. A group-level `source` applies to the parameters that set none of their own.

| Group | Parameter | MuJoCo | MuJoCo Warp | MotrixSim |
| :--- | :--- | :--- | :--- | :--- |
| `option` | timestep | 0.005 s | 0.005 s | 0.005 s |
| `option` | integrator | implicitfast | implicitfast | not settable |
| `option` | solver | Newton | Newton | Newton |
| `option` | iterations | 100 | 100 | 100 |
| `option` | tolerance | 1e-8 | 1e-6 | 1e-5 |
| `option` | ls_iterations | 50 | 50 | not supported |
| `option` | cone | pyramidal | pyramidal | pyramidal |
| `option` | impratio | 1.0 | 1.0 | not supported |
| `contact` | geom_friction | [0.7, 0.005 m, 0.0001 m] | [0.7, 0.005 m, 0.0001 m] | [0.7, 0.005 m, 0.0001 m] |
| `contact` | geom_condim | 4 | 4 | 4 |
| `joint_coulomb_friction` | every hinge joint | 0.0 N·m | 0.0 N·m | 0.0 N·m |
| `joint_damping` | every hinge joint | 0.0 N·m·s/rad | 0.0 N·m·s/rad | 0.0 N·m·s/rad |
| `capacity` | nconmax | n/a | 256 contacts/world | not settable |
| `capacity` | njmax | n/a | 1024 constraint rows/world | not settable |

MotrixSim's MJCF importer ignores the `integrator`, `ls_iterations`, `cone` and `impratio` options and `<size>`,
with a warning: its integrator is fixed (implicit damping, explicit stiffness) and its friction cone is always
`pyramidal`.

All backends use the joint armature and body mass from the `v2026.12.21` hand asset. The joint torque limits in
`wuji_sim/model_overrides.toml` follow `wuji-sdk 2026.12.21`. A `tau_limits` mapping passed to
the adapter's `load()` takes precedence over `joint_torque_limit`.

`[overrides.<group>.<name>]` with a `value` and a non-empty `reason` overrides a parameter for a single run;
applied overrides are reported as `with override: ...`.

## Joint Control

```
tau = clip(kp * (clip(q_des, q_min, q_max) - q) + kd * (qd_des - qd) + tau_ff, -tau_limit, tau_limit)
```

`set_mit_command` exposes the full MIT law (`q_des`, `qd_des`, `tau_ff`); `set_position_target` is the
`qd_des = 0, tau_ff = 0` special case.

`wuji_sim.sensors.JointVelocityFilter(dt)` applies a first-order ZOH filter to joint velocity (zero-initialized by
default, in-place for Torch tensors and NumPy arrays, with `reset(initial=0.0, env_ids=...)`). For simulations running
at `dt <= 0.002 s`, `wuji_sim.gains.mit_filtered_velocity_target` (or `gains.VelocityFeedback.target`) computes
`qd_des + (qd - vf)` for `set_mit_command` while preserving implicit actuator damping; the default `dt = 0.005 s`
examples and validation scripts use unfiltered actuator damping directly.

MuJoCo and MuJoCo Warp evaluate this law with the hand model's position actuators. `set_position_target` writes
`ctrl = q_des`, clamped to the actuator `ctrlrange`, which equals the joint range. `set_mit_command` writes
`ctrl = q_des` and also writes `kd*qd_des + tau_ff` into the constant term of the actuators' affine bias
(`biasprm[0]`); the actuator `forcerange` caps the total torque. MuJoCo Warp keeps this term per world.
`check_gain_stability()` rejects integrators other than `implicit` and `implicitfast`, and gains with
`kp*dt^2/I >= 4`. `set_gains()` does not run this check, so call `check_gain_stability()` before installing gains.

## Isaac Lab

| Group | Parameter | Isaac Lab |
| :--- | :--- | :--- |
| `option` | timestep | 0.005 s |
| `contact` | default_material_static_friction | 0.7 |
| `contact` | default_material_dynamic_friction | 0.7 |
| `joint_velocity_limit` | every hinge joint | 100.0 rad/s |
| `joint_friction` | every hinge joint | 0.0 N·m (static friction torque) |
| `joint_dynamic_friction` | every hinge joint | 0.0 N·m (dynamic friction torque) |
| `joint_viscous_friction` | every hinge joint | 0.0 N·m·s/rad (viscous friction coefficient) |

The Isaac Lab loader registers the floor as global (`collision_group=-1`) and calls the `v2026.12.21` description
package's `configure_isaac_env_collision_groups` after scene cloning and before the first physics reset, preserving
the USD hardware/cover collision filtering and inter-environment isolation (`import_options.collision_groups`).

Isaac Lab drives the PD law with PhysX implicit joint drives. `set_mit_command` sets the drive velocity target to
`qd_des + tau_ff/kd` and the effort target to 0, so the drive's maxForce caps the total torque; it raises
`ValueError` for nonzero `tau_ff` on a joint with `kd = 0`. Load one scene per Isaac Lab process, and call
`step()` once after `set_joint_state()` before rendering the new pose.

## MotrixSim

The hand MJCF is loaded through `MjSpec` with the MotrixSim profile applied and imported into MotrixSim. Physics
runs on the CPU in float32.

**Settings.** The profile sets the timestep, the solver (`PGS` or `Newton`), the iteration count and the solver
tolerance. Example 06 applies the training contact `solref` in MotrixSim.

**Control.** wuji-sim writes the joint torque limit into actuator `forcerange`. `load()` raises `ValueError` if a hand
actuator has zero damping in the MJCF; `set_gains()` may still set `kd = 0` after loading.
`check_gain_stability()` checks only `kp*dt^2/I < 4`.

**Saturation.** MotrixSim decides whether an actuator saturates on its end-of-step force, MuJoCo `implicitfast` on
its start-of-step force, so the two can differ when the commanded torque is close to the limit.

**Rendering.** Images and the viewer window are drawn by MotrixSim's own renderer through Vulkan and need a Vulkan
driver (a GPU driver, or Mesa lavapipe on CPU); `--headless` needs no display, the viewer window does. Without a Vulkan
device, rendering stops with an error; physics alone needs no Vulkan driver. The `motrixsim` environment bundles
`libvulkan-loader` 1.4.363. Cube textures on boxes, such as the markers on the pen in example 06, are converted on
first use into images cached in `$XDG_CACHE_HOME/wuji-sim/motrixsim-textures` (else
`~/.cache/wuji-sim/motrixsim-textures`).

**Validation.** `check_sim_agreement` compares the 03 and 04 tracking with a MuJoCo reference run and applies the
MuJoCo Warp threshold: every joint's RMS error must stay within 1e-6 rad over the steps more than 0.2 s from a
MuJoCo contact; the whole-run error is reported only. From the repository root, run the MuJoCo reference first,
then pass the record path it prints after `record:`:

```bash
pixi run -e mujoco python -m validation.check_sim_agreement --hand right --simulator mujoco
pixi run -e motrixsim python -m validation.check_sim_agreement --hand right --simulator motrixsim --reference <record>.json
```

`check_kinematics` passes on MotrixSim. Self-collision validation on MotrixSim is currently marked `Not validated` in
the support matrix.

## Scope

- Deformable bodies, cloth, SDF collision and muscle models are out of scope.
- Validation levels are those listed in the README Support Matrix.
- Custom parameter overrides and locally modified assets are not validated.
