# SPDX-License-Identifier: Apache-2.0
import argparse
import math
import sys

import numpy as np

from wuji_sim import assets, conventions, framing, gains, profiles, records, scene, scene_motrixsim
from wuji_sim.platforms import motrixsim as platform

DEMO = "04_sweep_joints"
NWORLD = 1
WORLD = 0
CAMERA = scene.PREVIEW_CAMERA
VIDEO_FPS = 25
RENDERING = "MotrixSim physics / MotrixSim rendering"
CONTROL_LAW = "tau = clip(kp*(clip(q_des, q_min, q_max) - q) + kd*(qd_des - qd) + tau_ff, -tau_limit, tau_limit)"
COMPUTED_BY = (
    "the hand model's actuators in MotrixSim on the CPU (float32), imported from the MJCF as GeneralActuators with kp "
    "in their gain and stiffness overrides and kd in their damping override; before every physics step the host "
    "calls set_mit_command, which writes ctrl = q_des and kd*qd_des + tau_ff into the actuators' bias override"
)
ACTUATOR_FORCE = (
    "the <actuatorfrc> sensor of world 0 for each joint's actuator, read after platform.step: the torque that step "
    "applied, clip(kp*(clip(q_des, q_min, q_max) - q0) + kd*(qd_des - qd1) + tau_ff, -tau_limit, tau_limit) with q0 "
    "the joint position before the step and qd1 the joint velocity after it; kd*qd_des + tau_ff is what "
    "set_mit_command writes into the actuator's bias override. MuJoCo's actuator_force takes the damping term at the "
    "velocity before the step instead (see import_options.actuator_force_readout)"
)


def steps_per_frame(timestep: float) -> int:
    ratio = 1.0 / (VIDEO_FPS * timestep)
    steps = round(ratio)
    if steps < 1 or not math.isclose(ratio, steps, rel_tol=1e-9):
        raise ValueError(f"video frame period 1/{VIDEO_FPS} s is not a whole number of {timestep} s physics steps")
    return steps


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(
        description="Sweep each joint between its inner limits with joint position targets on MotrixSim, one joint "
        "group at a time (each thumb joint alone, then the same joint of the other four fingers together); records "
        "a video of world 0."
    )
    assets.add_cli_args(parser)
    records.add_cli_args(parser)
    scene.add_cli_args(parser)
    args = parser.parse_args(argv)

    asset = assets.resolve(args.hand, args.asset_root, strict=args.strict)
    print(asset.describe())
    run = records.RunRecord(
        platform=platform.PLATFORM, demo=DEMO, hand=args.hand, output_dir=args.output_dir, argv=sys.argv
    )
    view = framing.view(asset.mjcf, args.hand, platform.PLATFORM, "sweep")
    render = {"camera_resolutions": scene_motrixsim.camera_resolutions(view, (CAMERA,)),
              "system_camera_resolution": view.render_size} if args.headless else {}
    loaded = platform.load(asset.mjcf, nworld=NWORLD, scene=lambda spec: scene.add_scene(spec, args.hand, view),
                           description_version=asset.expected_version, **render)
    platform.set_state(loaded, loaded.model.qpos0)
    joint_names = loaded.joint_names
    description = scene.description_joint_ranges(asset.mjcf)
    # The load audit matched these ranges against the joint ranges MotrixSim reads back; with backend_imposed empty
    # they are the limits MotrixSim enforces.
    effective = {name: loaded.report["effective_values"]["joints"][name]["range"] for name in joint_names}
    scene.check_joint_table(args.hand, description, effective)
    print(f"joint table: {len(joint_names)} joints; names and effective ranges match {asset.mjcf}")
    ranges = np.array([effective[name] for name in joint_names])

    timestep = float(loaded.model.opt.timestep)
    frame_steps = steps_per_frame(timestep)
    n = len(joint_names)
    steps = scene.whole_steps(scene.sweep_duration(joint_names), timestep)
    demo_gains = {"kp": np.full(n, scene.DEMO_KP), "kd": np.full(n, scene.DEMO_KD)}
    tau_ff = np.zeros(n)
    stability = platform.check_gain_stability(loaded, demo_gains["kp"], demo_gains["kd"])
    platform.set_gains(loaded, demo_gains["kp"], demo_gains["kd"])
    print(f"gain stability: max kp*dt^2/I {stability['max_ratio']:.3f} "
          f"at {stability['max_joint']} (dt {timestep:g} s, limit {stability['limit']:g})")
    act_ids = list(loaded.actuator_ids)
    tau_limit = np.array(loaded.tau_limit, dtype=np.float32)

    control = {
        "law": CONTROL_LAW,
        "command": "set_mit_command",
        "computed_by": COMPUTED_BY,
        "kp": scene.DEMO_KP,
        "kd": scene.DEMO_KD,
        "tau_ff": 0.0,
        "units": {
            "kp": "N*m/rad",
            "kd": "N*m*s/rad",
            "tau_ff": "N*m",
            "tau_limit": "N*m",
            "control_period": "s",
            "q": "rad",
            "qd": "rad/s",
            "qd_des": "rad/s",
        },
        "control_period": timestep,
        "updates_per_physics_step": 1,
        "joint_order": list(joint_names),
        "actuator_ids": act_ids,
        "tau_limit": list(loaded.tau_limit),
        "stability": stability,
    }
    joint_table_check = {
        "description_mjcf": str(asset.mjcf),
        "joints": n,
        "compared": "hinge joint count, names and order; description MJCF range vs the load report's effective range",
        "range_atol_rad": scene.JOINT_RANGE_ATOL,
        "passed": True,
    }

    if args.headless:
        t = np.arange(steps) * timestep
        active = np.empty(steps, dtype=np.int64)
        series = {field: np.empty((steps, n)) for field in scene.SWEEP_SERIES}
        label = f"{CAMERA}_world{WORLD}"
        with (
            scene_motrixsim.Renderer(loaded, view) as renderer,
            run.open_video(label, VIDEO_FPS) as video,
        ):
            video.append(renderer.render(CAMERA, WORLD))
            for k in range(steps):
                q_des, qd_des, active[k] = scene.sweep_reference(joint_names, ranges, t[k])
                platform.set_mit_command(loaded, q_des, qd_des, tau_ff)
                series["q_des"][k] = q_des
                q, qd = platform.joint_state(loaded)
                series["q"][k] = q[WORLD]
                series["qd"][k] = qd[WORLD]
                platform.step(loaded)
                series["actuator_force"][k] = platform.actuator_force(loaded)[WORLD]
                if (k + 1) % frame_steps == 0:
                    video.append(renderer.render(CAMERA, WORLD))

        error = series["q_des"] - series["q"]
        saturated = np.abs(series["actuator_force"]) >= tau_limit
        rows = scene.sweep_joint_table(joint_names, description, effective, active, series["q"], error, saturated)
        flagged = scene.sweep_flags(rows)
        csv_path = run.artifact_path("timeseries", ".csv")
        scene.write_sweep_csv(csv_path, joint_names, t, active, series)
        title = (f"{asset.product} {args.hand} {DEMO} ({RENDERING}, world {WORLD} of {NWORLD}; "
                 f"kp {scene.DEMO_KP}, kd {scene.DEMO_KD})")
        figure_path = run.save_figure("joint_curves", scene.sweep_figure(rows, t, series, title))

        results = {
            "scene": scene.scene_record(args.hand, view),
            "nworld": NWORLD,
            "control": control,
            "joint_table_check": joint_table_check,
            "sweep": {
                "reference": scene.sweep_reference_record(joint_names),
                "duration_s": steps * timestep,
                "steps": steps,
                "error_definition": f"q_des(t) - q(t) of world {WORLD}, sampled before each physics step",
                "saturation_definition": "|actuator_force| >= float32 tau_limit",
                "active_window": "the sweep window of the joint's group (see reference.windows); run = the whole "
                                 "sweep, including holding open while other windows move",
                "error_flag_rad": scene.SWEEP_ERROR_FLAG_RAD,
                "flagged_joints": flagged,
                "joints": rows,
            },
            "proprioception": {
                "csv": str(csv_path),
                "columns": ["t_s", "active_window", *(f"{field}:<joint>" for field in scene.SWEEP_SERIES)],
                "units": {"t_s": "s", **scene.SWEEP_SERIES_UNITS},
                "sample_period_s": timestep,
                "q_qd": f"platform.joint_state of world {WORLD} at the joint, sampled before each physics step",
                "actuator_force": ACTUATOR_FORCE,
            },
            "figure": str(figure_path),
            "video": {
                "path": str(video.path),
                "camera": CAMERA,
                "fps": VIDEO_FPS,
                "frames": video.frames,
                "steps_per_frame": frame_steps,
                "world": WORLD,
                "label": label,
            },
        }
        record = run.write(asset=asset.to_record(), load_report=loaded.report, results=results, rendering=RENDERING)
        for row in rows:
            print(f"{row['joint']}: target {row['sweep_target_rad'][0]:+.3f}..{row['sweep_target_rad'][1]:+.3f} "
                  f"reached {row['reached_min_rad']:+.3f}..{row['reached_max_rad']:+.3f} rad, "
                  f"max |error| {row['max_abs_error_run_rad']:.4f} rad, "
                  f"saturation {row['saturation_fraction_run']:.4f}")
        print(f"flagged (saturation > 0 or max |error| > {scene.SWEEP_ERROR_FLAG_RAD} rad): {flagged}")
        print(f"{steps} steps, {video.frames} video frames")
        print(f"record: {record.resolve()}")
    else:
        results = {"scene": scene.scene_record(args.hand, view), "nworld": NWORLD, "control": control,
                   "joint_table_check": joint_table_check}
        record = run.write(asset=asset.to_record(), load_report=loaded.report, results=results, rendering=RENDERING)
        print(f"record: {record.resolve()}")
        print("artifacts: 0")

        def frame(t: float) -> None:
            q_des, qd_des, _ = scene.sweep_reference(joint_names, ranges, t)
            platform.set_mit_command(loaded, q_des, qd_des, tau_ff)
            platform.step(loaded)

        with scene_motrixsim.Display(loaded, view) as display:
            scene_motrixsim.run_live(display, timestep, frame)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (assets.AssetError, profiles.ProfileError, gains.GainStabilityError, records.RecordError,
            scene.JointTableError, conventions.ViewerError, FileExistsError) as exc:
        sys.exit(f"error: {exc}")
