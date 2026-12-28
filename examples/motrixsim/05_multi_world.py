# SPDX-License-Identifier: Apache-2.0
import argparse
import math
import sys

import mujoco
import numpy as np

from wuji_sim import assets, conventions, framing, gains, profiles, records, scene, scene_motrixsim
from wuji_sim.platforms import motrixsim as platform
from wuji_sim.platforms import mujoco as mujoco_platform

DEMO = "05_multi_world"
VIDEO_FPS = 25
VIDEO_CAMERA = scene.PREVIEW_CAMERA
COMPARISON_CAMERA = "front"
RENDERING = "MotrixSim physics / MotrixSim rendering"
CONTROL_LAW = "tau = clip(kp*(clip(q_des, q_min, q_max) - q) + kd*(qd_des - qd) + tau_ff, -tau_limit, tau_limit)"
REFERENCE = (
    f"wuji_sim.scene.parallel_reference: world w starts on POSES[w mod {len(scene.POSES)}] and from there cycles "
    f"through TRACKING_SEQUENCE {list(scene.TRACKING_SEQUENCE)} closed on itself, min-jerk to the next pose in "
    "move_s, then holding it for hold_s; one cycle lasts len(TRACKING_SEQUENCE) * (move_s + hold_s) and ends on the "
    "pose it started from"
)


def steps_per_frame(timestep: float) -> int:
    ratio = 1.0 / (VIDEO_FPS * timestep)
    steps = round(ratio)
    if steps < 1 or not math.isclose(ratio, steps, rel_tol=1e-9):
        raise ValueError(f"video frame period 1/{VIDEO_FPS} s is not a whole number of {timestep} s physics steps")
    return steps


def held_pose(world: int, segment: int) -> str:
    # Keep in step with scene.parallel_reference: world w starts at POSES[w mod 4]'s first slot in TRACKING_SEQUENCE.
    sequence = scene.TRACKING_SEQUENCE
    start = sequence.index(scene.POSES[world % len(scene.POSES)])
    return sequence[(start + segment + 1) % len(sequence)]


def write_targets(loaded: platform.Loaded, tau_ff: np.ndarray, t: float) -> None:
    references = [scene.parallel_reference(loaded.joint_names, world, t) for world in range(loaded.nworld)]
    platform.set_mit_command(loaded, np.stack([q for q, _ in references]), np.stack([qd for _, qd in references]),
                             tau_ff)


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(
        description="Parallel MotrixSim worlds cycle through the preset poses, each starting from a different "
        "one; every world is replayed on CPU MuJoCo with the MuJoCo profile and the same controller for comparison."
    )
    assets.add_cli_args(parser)
    records.add_cli_args(parser)
    scene.add_cli_args(parser)
    parser.add_argument(
        "--nworld", type=int, default=4,
        help=f"number of MotrixSim worlds (>= 1); world i starts on {scene.POSES}[i %% 4]"
    )
    args = parser.parse_args(argv)
    if args.nworld < 1:
        parser.error(f"--nworld must be >= 1, got {args.nworld}")

    asset = assets.resolve(args.hand, args.asset_root, strict=args.strict)
    print(asset.describe())
    run = records.RunRecord(
        platform=platform.PLATFORM, demo=DEMO, hand=args.hand, output_dir=args.output_dir, argv=sys.argv
    )
    view = framing.view(asset.mjcf, args.hand, platform.PLATFORM, "grid", worlds=args.nworld)

    def build(spec: mujoco.MjSpec) -> None:
        scene.add_scene(spec, args.hand, view)

    # Offscreen image targets serve the headless captures; the viewer window keeps MotrixSim's window targets.
    render = {"camera_resolutions": scene_motrixsim.camera_resolutions(view, (COMPARISON_CAMERA,)),
              "system_camera_resolution": view.render_size} if args.headless else {}
    loaded = platform.load(asset.mjcf, nworld=args.nworld, scene=build, description_version=asset.expected_version,
                           **render)

    model = loaded.model
    joint_names = loaded.joint_names
    timestep = float(model.opt.timestep)
    steps = scene.whole_steps(scene.parallel_duration(), timestep)
    segment_steps = scene.whole_steps(scene.MOVE_S + scene.HOLD_S, timestep)
    frame_steps = steps_per_frame(timestep)
    poses = [scene.POSES[w % len(scene.POSES)] for w in range(args.nworld)]
    n = len(joint_names)
    demo_gains = {"kp": np.full(n, scene.DEMO_KP), "kd": np.full(n, scene.DEMO_KD)}
    tau_ff = np.zeros(n)
    stability = platform.check_gain_stability(loaded, demo_gains["kp"], demo_gains["kd"])
    platform.set_gains(loaded, demo_gains["kp"], demo_gains["kd"])
    print(
        f"gain stability: max kp*dt^2/I {stability['max_ratio']:.3f} "
        f"at {stability['max_joint']} (dt {timestep:g} s, limit {stability['limit']:g})"
    )
    qpos_adr, act_ids = list(loaded.qpos_adr), list(loaded.actuator_ids)

    qpos = np.tile(model.qpos0, (args.nworld, 1))
    qpos[:, qpos_adr] = np.stack([scene.parallel_reference(joint_names, w, 0.0)[0] for w in range(args.nworld)])
    platform.set_state(loaded, qpos)

    # add_scene put world 0 at view.hand_roots[0]; the other worlds are drawn shifted relative to it.
    offsets = np.array(view.hand_roots) - view.hand_roots[0]

    if args.headless:
        cpu = mujoco_platform.load(asset.mjcf, scene=build, description_version=asset.expected_version)
        cpu_timestep = float(cpu.model.opt.timestep)
        if cpu_timestep != timestep:
            raise profiles.ProfileError(
                f"the MuJoCo reference replays step for step, so its profile timestep {cpu_timestep:g} s must equal "
                f"the MotrixSim one, {timestep:g} s"
            )
        mujoco_platform.set_gains(cpu, demo_gains["kp"], demo_gains["kd"])
        motrixsim_q = np.empty((steps + 1, args.nworld, n))
        motrixsim_q[0] = platform.joint_state(loaded)[0]
        worlds = []
        with scene_motrixsim.Renderer(loaded, view, render_offsets=offsets) as renderer:
            with run.open_video(VIDEO_CAMERA, VIDEO_FPS) as video:
                video.append(renderer.render_view())
                for k in range(steps):
                    write_targets(loaded, tau_ff, k * timestep)
                    platform.step(loaded)
                    motrixsim_q[k + 1] = platform.joint_state(loaded)[0]
                    if (k + 1) % frame_steps == 0:
                        video.append(renderer.render_view())
            motrixsim_images = [renderer.render(COMPARISON_CAMERA, world=w) for w in range(args.nworld)]

        with scene.SceneRenderer(cpu.model) as comparison:
            for w, pose in enumerate(poses):
                cpu_data = mujoco.MjData(cpu.model)
                cpu_data.qpos[qpos_adr] = motrixsim_q[0, w]
                mujoco.mj_forward(cpu.model, cpu_data)
                cpu_q = np.empty((steps + 1, n))
                cpu_q[0] = cpu_data.qpos[qpos_adr]
                for k in range(steps):
                    q, qd = scene.parallel_reference(joint_names, w, k * timestep)
                    mujoco_platform.set_mit_command(cpu, q, qd, tau_ff, data=cpu_data)
                    mujoco.mj_step(cpu.model, cpu_data)
                    cpu_q[k + 1] = cpu_data.qpos[qpos_adr]
                mujoco.mj_forward(cpu.model, cpu_data)
                cpu_image = comparison.render(cpu_data, COMPARISON_CAMERA)
                path = run.write_png(f"world{w}_{pose}", np.concatenate([motrixsim_images[w], cpu_image], axis=1))
                goal = scene.pose_vector(joint_names, pose)
                hold_end = []
                for segment in range(len(scene.TRACKING_SEQUENCE)):
                    step = (segment + 1) * segment_steps
                    held = held_pose(w, segment)
                    target = scene.pose_vector(joint_names, held)
                    hold_end.append(
                        {
                            "t_s": step * timestep,
                            "pose": held,
                            "motrixsim_error_max_rad": float(np.abs(motrixsim_q[step, w] - target).max()),
                            "mujoco_error_max_rad": float(np.abs(cpu_q[step] - target).max()),
                        }
                    )
                worlds.append(
                    {
                        "world": w,
                        "pose": pose,
                        "motrixsim_final_error_max_rad": float(np.abs(motrixsim_q[-1, w] - goal).max()),
                        "mujoco_final_error_max_rad": float(np.abs(cpu_q[-1] - goal).max()),
                        "max_abs_qpos_diff_rad": float(np.abs(motrixsim_q[:, w] - cpu_q).max()),
                        "final_max_abs_qpos_diff_rad": float(np.abs(motrixsim_q[-1, w] - cpu_q[-1]).max()),
                        "motrixsim_final_q_rad": motrixsim_q[-1, w].tolist(),
                        "hold_end": hold_end,
                        "image": str(path),
                    }
                )
                print(
                    f"world {w} ({pose}): final max |q - pose| MotrixSim "
                    f"{worlds[-1]['motrixsim_final_error_max_rad']:.4f} rad, MuJoCo "
                    f"{worlds[-1]['mujoco_final_error_max_rad']:.4f} rad; hold-end max |q - pose| MotrixSim "
                    f"{max(entry['motrixsim_error_max_rad'] for entry in hold_end):.4f} rad; "
                    f"max |q_motrixsim - q_mujoco| {worlds[-1]['max_abs_qpos_diff_rad']:.2e} rad"
                )
        results = {
            "scene": scene.scene_record(args.hand, view),
            "nworld": args.nworld,
            "reference": REFERENCE,
            "move_s": scene.MOVE_S,
            "hold_s": scene.HOLD_S,
            "steps": steps,
            "control": {
                "law": CONTROL_LAW,
                "command": "set_mit_command",
                "motrixsim": "the hand model's actuators imported into MotrixSim as GeneralActuators, on the CPU "
                             "(float32), all worlds in one step; set_gains writes kp into each actuator's gain and "
                             "stiffness overrides and kd into its damping override, and before each physics step the "
                             "host calls set_mit_command once with every world's q_des and qd_des, which writes "
                             "ctrl = q_des and kd*qd_des + tau_ff into each actuator's bias override",
                "mujoco": "the hand model's position actuators in MuJoCo (float64) with the MuJoCo profile, one world "
                          "at a time; wuji_sim.platforms.mujoco.set_mit_command(..., data=...) writes ctrl = q_des "
                          "and kd*qd_des + tau_ff into the actuators' bias constant term",
                "kp": scene.DEMO_KP,
                "kd": scene.DEMO_KD,
                "tau_ff": 0.0,
                "units": {"kp": "N*m/rad", "kd": "N*m*s/rad", "tau_ff": "N*m", "qd_des": "rad/s", "tau_limit": "N*m",
                          "period": "s"},
                "period_s": timestep,
                "updates_per_physics_step": 1,
                "joint_order": list(joint_names),
                "actuator_ids": act_ids,
                "tau_limit": list(loaded.tau_limit),
                "stability": stability,
            },
            "comparison": {
                "mujoco_reference": "MuJoCo with the MuJoCo profile: wuji_sim.platforms.mujoco.load of the same hand "
                                    "MJCF and scene, a new MjData per world started from that world's initial joint "
                                    f"positions, mujoco.mj_step; both profiles step {timestep:g} s, {steps} steps",
                "final_error": "max over the joints of |q(t_end) - pose|, rad; pose is the preset the world starts "
                               "and ends on",
                "hold_end_error": "max over the joints of |q(t) - pose| at the end of every hold, "
                                  "t = (k + 1) * (move_s + hold_s), rad; pose is the preset held there",
                "max_abs_qpos_diff_rad": "max over all steps and joints of |q_motrixsim - q_mujoco|, rad",
                "final_max_abs_qpos_diff_rad": "max over the joints of |q_motrixsim - q_mujoco| at t_end, rad",
                "motrixsim_final_q_rad": "q_motrixsim(t_end) in control.joint_order, rad",
            },
            "images": (
                f"per world {COMPARISON_CAMERA} camera, {scene_motrixsim.FIXED_CAMERA_SIZE[0]}x"
                f"{scene_motrixsim.FIXED_CAMERA_SIZE[1]} halves: left MotrixSim final frame (MotrixSim physics / "
                "MotrixSim rendering, the scene camera on that world), right MuJoCo CPU reference final frame "
                "(MuJoCo physics / MuJoCo rendering)"
            ),
            "worlds": worlds,
            "video": {
                "path": str(video.path),
                "camera": VIDEO_CAMERA,
                "camera_source": "MotrixSim system camera placed at the view's preview camera pose, every world in "
                                 "one image",
                "fps": VIDEO_FPS,
                "frames": video.frames,
                "steps_per_frame": frame_steps,
                "worlds": args.nworld,
            },
        }
        record = run.write(asset=asset.to_record(), load_report=loaded.report, results=results, rendering=RENDERING)
        print(f"{steps} steps, {video.frames} preview frames of every world")
        print(f"record: {record.resolve()}")
        print(f"artifacts: {len(worlds) + 1}")
    else:
        results = {"scene": scene.scene_record(args.hand, view), "nworld": args.nworld, "reference": REFERENCE}
        record = run.write(asset=asset.to_record(), load_report=loaded.report, results=results, rendering=RENDERING)
        print(f"record: {record.resolve()}")
        print("artifacts: 0")

        def frame(t: float) -> None:
            write_targets(loaded, tau_ff, t)
            platform.step(loaded)

        with scene_motrixsim.Display(loaded, view, render_offsets=offsets) as display:
            scene_motrixsim.run_live(display, timestep, frame)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (
        assets.AssetError,
        profiles.ProfileError,
        gains.GainStabilityError,
        records.RecordError,
        conventions.ViewerError,
        FileExistsError,
    ) as exc:
        sys.exit(f"error: {exc}")
