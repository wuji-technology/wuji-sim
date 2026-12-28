# SPDX-License-Identifier: Apache-2.0
import argparse
import sys
import time

import numpy as np

from wuji_sim import assets, conventions, framing, profiles, records, scene, scene_motrixsim
from wuji_sim.platforms import motrixsim as platform

DEMO = "01_load_and_step"
NWORLD = 1
DURATION_S = 1.0
CAMERA = "front"
RENDERING = "MotrixSim physics / MotrixSim rendering"
FINITE_FIELDS = ("q", "qd", "actuator_force")


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(
        description="Load a hand model into MotrixSim, step it with ctrl = 0 so the model's own actuator gains hold "
        "every joint at q = 0, and render the first and last frame."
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
    # Framed like 03: its tracking motion passes through the q = 0 pose this demo starts from.
    view = framing.view(asset.mjcf, args.hand, platform.PLATFORM, "tracking")
    render = (
        {"camera_resolutions": scene_motrixsim.camera_resolutions(view, (CAMERA, scene.PREVIEW_CAMERA))}
        if args.headless
        else {}
    )
    loaded = platform.load(asset.mjcf, nworld=NWORLD, scene=lambda spec: scene.add_scene(spec, args.hand, view),
                           description_version=asset.expected_version, **render)
    platform.set_state(loaded, loaded.model.qpos0)

    timestep = float(loaded.model.opt.timestep)

    if args.headless:
        steps = scene.whole_steps(DURATION_S, timestep)
        q0 = platform.joint_state(loaded)[0][0].copy()
        step_s = []
        frames = {}
        with scene_motrixsim.Renderer(loaded, view) as renderer:
            for camera in (CAMERA, scene.PREVIEW_CAMERA):
                label = f"{camera}_step{0:04d}"
                path = run.write_png(label, renderer.render(camera))
                frames[label] = {"path": str(path), "step": 0, "t_s": 0.0, "world": 0, "camera": camera}
            for _ in range(steps):
                start = time.perf_counter()
                platform.step(loaded)
                step_s.append(time.perf_counter() - start)
            label = f"{CAMERA}_step{steps:04d}"
            path = run.write_png(label, renderer.render(CAMERA))
            frames[label] = {"path": str(path), "step": steps, "t_s": steps * timestep, "world": 0, "camera": CAMERA}

        q, qd = platform.joint_state(loaded)
        finite = {
            name: bool(np.isfinite(value).all())
            for name, value in zip(FINITE_FIELDS, (q, qd, platform.actuator_force(loaded)))
        }
        results = {
            "scene": scene.scene_record(args.hand, view),
            "nworld": NWORLD,
            "duration_s": steps * timestep,
            "steps": steps,
            "timestep_s": timestep,
            "control": "position target 0 on every joint (ctrl = 0) with the hand model's kp/kd",
            "finite": finite,
            "max_abs_qpos_change_rad": float(np.abs(q[0] - q0).max()),
            "first_step_s": step_s[0],
            "step_time_ms": 1000.0 * float(np.mean(step_s[1:])),
            "step_time_note": (
                "mean wall time of steps 2..N, each platform.step (motrixsim.step on the CPU); the first step is "
                "reported separately as first_step_s"
            ),
            "frames": frames,
        }
        record = run.write(asset=asset.to_record(), load_report=loaded.report, results=results, rendering=RENDERING)
        print(
            f"{steps} steps at ctrl = 0, held at q = 0 by the model's own actuator gains "
            f"({steps * timestep:g} s at dt {timestep:g} s): finite {finite}, "
            f"max |dq| {results['max_abs_qpos_change_rad']:.4f} rad, "
            f"{results['step_time_ms']:.3f} ms/step"
        )
        print(f"record: {record.resolve()}")
        print(f"artifacts: {len(frames)}")
    else:
        results = {"scene": scene.scene_record(args.hand, view), "nworld": NWORLD,
                   "control": "position target 0 on every joint (ctrl = 0) with the hand model's kp/kd"}
        record = run.write(asset=asset.to_record(), load_report=loaded.report, results=results, rendering=RENDERING)
        print(f"record: {record.resolve()}")
        print("artifacts: 0")

        def frame(t: float) -> None:
            platform.step(loaded)

        with scene_motrixsim.Display(loaded, view) as display:
            scene_motrixsim.run_live(display, timestep, frame)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (assets.AssetError, profiles.ProfileError, records.RecordError, conventions.ViewerError,
            FileExistsError) as exc:
        sys.exit(f"error: {exc}")
