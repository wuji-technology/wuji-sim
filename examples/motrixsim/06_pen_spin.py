# SPDX-License-Identifier: Apache-2.0
import argparse
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

from wuji_sim import assets, conventions, framing, gains, profiles, records, scene, scene_motrixsim
from wuji_sim.platforms import motrixsim as platform

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_shared"))

import pen_spin  # noqa: E402

DEMO = "06_pen_spin"
NWORLD = 1
WORLD = 0
CAMERA = scene.PREVIEW_CAMERA
VIDEO_FPS = 25
RENDERING = "MotrixSim physics / MotrixSim rendering"
CONTROL_LAW = "tau = clip(kp*(clip(q_des, q_min, q_max) - q) - kd*qd, -tau_limit, tau_limit)"
COMPUTED_BY = (
    "the hand model's actuators imported into MotrixSim as GeneralActuators, on the CPU (float32), with kp in their "
    "gain and stiffness overrides and kd in their damping override; the host writes ctrl = q_des once per control step"
)


def steps_per_frame(period: float) -> int:
    ratio = 1.0 / (VIDEO_FPS * period)
    steps = round(ratio)
    if steps < 1 or not math.isclose(ratio, steps, rel_tol=1e-9):
        raise ValueError(f"video frame period 1/{VIDEO_FPS} s is not a whole number of {period} s control steps")
    return steps


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(
        description="Replay a published pen-spinning policy on the right hand in one MotrixSim world."
    )
    assets.add_cli_args(parser)
    records.add_cli_args(parser)
    scene.add_cli_args(parser)
    pen_spin.add_cli_args(parser)
    args = parser.parse_args(argv)
    if args.hand != pen_spin.HAND:
        parser.error(f"the published policy drives the {pen_spin.HAND} hand; rerun with --hand {pen_spin.HAND}")

    asset = assets.resolve(args.hand, args.asset_root, strict=args.strict)
    print(asset.describe())
    task = pen_spin.load(args.clip, args.cache_dir)
    print(task.describe())
    reference = task.reference
    policy = pen_spin.Policy(task.model)
    run = records.RunRecord(
        platform=platform.PLATFORM, demo=DEMO, hand=args.hand, output_dir=args.output_dir, argv=sys.argv
    )
    view = framing.view(asset.mjcf, args.hand, platform.PLATFORM, "pen_spin")
    wrist = pen_spin.wrist_pose(view.hand_roots[0])

    def build(model_source: mujoco.MjSpec) -> None:
        scene.add_scene(model_source, args.hand, view)
        pen_spin.add_pen_scene(model_source, args.hand, wrist, pen_spin.to_world(reference.pen_pose(0), wrist))

    # Offscreen image targets serve the headless captures; the viewer window keeps MotrixSim's window targets.
    render = {"camera_resolutions": scene_motrixsim.camera_resolutions(view, (CAMERA,)),
              "system_camera_resolution": view.render_size} if args.headless else {}
    loaded = platform.load(asset.mjcf, nworld=NWORLD, scene=build, overrides=pen_spin.motrixsim_overrides(),
                           description_version=asset.expected_version, **render)
    joint_names = loaded.joint_names
    pen_spin.check_joint_order(joint_names, args.hand)
    pen_spin.check_torque_limits(task, loaded.tau_limit)
    timestep = float(loaded.model.opt.timestep)
    substeps = scene.whole_steps(pen_spin.CONTROL_DT, timestep)
    qpos_adr, act_ids = list(loaded.qpos_adr), list(loaded.actuator_ids)
    pen_adr = pen_spin.pen_qpos_adr(loaded.model)
    kp, kd = task.kp, task.kd
    stability = platform.check_gain_stability(loaded, kp, kd)
    platform.set_gains(loaded, kp, kd)
    print(
        f"gain stability: max kp*dt^2/I {stability['max_ratio']:.3f} "
        f"at {stability['max_joint']} (dt {timestep:g} s, limit {stability['limit']:g})"
    )
    residual = pen_spin.ResidualAction(task.config)
    last_action = np.zeros(pen_spin.ACTION_DIM, dtype=np.float32)
    joint_vel = pen_spin.JointVelocity(timestep)

    control = {
        "law": CONTROL_LAW,
        "computed_by": COMPUTED_BY,
        "targets_computed_by": "the policy on the CPU, from the joint state and pen pose read back every control step",
        "kp": kp.tolist(),
        "kd": kd.tolist(),
        "gains_source": pen_spin.GAINS_SOURCE,
        "joint_velocity_observation": joint_vel.record(),
        "units": {"kp": "N*m/rad", "kd": "N*m*s/rad", "tau_limit": "N*m",
                  "control_period": "s", "physics_timestep": "s", "q": "rad", "qd": "rad/s"},
        "control_period": pen_spin.CONTROL_DT,
        "physics_timestep": timestep,
        "physics_steps_per_control_step": substeps,
        "joint_order": list(joint_names),
        "actuator_ids": act_ids,
        "tau_limit": list(loaded.tau_limit),
        "stability": stability,
    }
    contact = {"solref": loaded.report["effective_values"]["contact"]["geom_solref"]["values"]}

    def pen_pose() -> np.ndarray:
        return platform.host_data(loaded, WORLD).qpos[pen_adr:pen_adr + 7].copy()

    def reset(step: int) -> None:
        nonlocal last_action
        qpos = loaded.model.qpos0.copy()
        qpos[qpos_adr] = reference.joint_pos(step)
        qpos[pen_adr:pen_adr + 7] = pen_spin.to_world(reference.pen_pose(step), wrist)
        platform.set_state(loaded, qpos)
        residual.reset()
        joint_vel.reset()
        last_action = np.zeros(pen_spin.ACTION_DIM, dtype=np.float32)

    def advance(step: int) -> None:
        nonlocal last_action
        if step > 0 and reference.restart(step):
            reset(step)
        joint_pos = np.asarray(platform.joint_state(loaded)[0][WORLD], dtype=np.float64)
        pen_local = pen_spin.to_wrist_local(pen_pose(), wrist)
        obs = pen_spin.observation(reference.command(step), joint_pos, joint_vel.value, pen_local, last_action)
        last_action = policy(obs)
        # The policy outputs a raw action; ResidualAction.step turns it into the position target written to ctrl.
        platform.set_position_target(loaded, residual.step(last_action, reference.joint_pos(step)))
        for _ in range(substeps):
            platform.step(loaded)
            joint_vel.update(platform.joint_state(loaded)[1][WORLD])

    reset(0)
    scene_results = pen_spin.scene_record(args.hand, view, wrist)
    if args.headless:
        frame_steps = steps_per_frame(pen_spin.CONTROL_DT)
        log = pen_spin.PenLog(reference, wrist)
        log.start(pen_pose())
        label = f"{CAMERA}_world{WORLD}"
        with (
            scene_motrixsim.Renderer(loaded, view) as renderer,
            run.open_video(label, VIDEO_FPS) as video,
        ):
            video.append(renderer.render(CAMERA))
            for step in range(reference.num_steps):
                advance(step)
                log.update(step, pen_pose())
                if (step + 1) % frame_steps == 0:
                    video.append(renderer.render(CAMERA))

        replay = {"steps": reference.num_steps, "duration_s": reference.num_steps * pen_spin.CONTROL_DT, **log.record()}
        results = {
            "scene": scene_results,
            "nworld": NWORLD,
            "policy": {**task.record(), "inference": policy.record()},
            "control": control,
            "contact": contact,
            "pen": pen_spin.pen_record(),
            "replay": replay,
            "video": {"path": str(video.path), "camera": CAMERA, "fps": VIDEO_FPS, "frames": video.frames,
                      "control_steps_per_frame": frame_steps, "world": WORLD, "label": label},
        }
        record = run.write(asset=asset.to_record(), load_report=loaded.report, results=results, rendering=RENDERING)
        print(f"replay: {pen_spin.describe_replay(replay)}")
        print(f"record: {record.resolve()}")
        print("artifacts: 1")
    else:
        results = {"scene": scene_results, "nworld": NWORLD,
                   "policy": {**task.record(), "inference": policy.record()}, "control": control,
                   "contact": contact, "pen": pen_spin.pen_record()}
        record = run.write(asset=asset.to_record(), load_report=loaded.report, results=results, rendering=RENDERING)
        print(f"record: {record.resolve()}")
        print("artifacts: 0")

        def frame(t: float) -> None:
            advance(round(t / pen_spin.CONTROL_DT))

        with scene_motrixsim.Display(loaded, view) as display:
            scene_motrixsim.run_live(display, pen_spin.CONTROL_DT, frame)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (
        assets.AssetError,
        pen_spin.PenSpinError,
        profiles.ProfileError,
        gains.GainStabilityError,
        records.RecordError,
        conventions.ViewerError,
        FileExistsError,
    ) as exc:
        sys.exit(f"error: {exc}")
