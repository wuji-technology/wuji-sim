# SPDX-License-Identifier: Apache-2.0
import argparse
import sys

from wuji_sim import assets, conventions, framing, profiles, records, scene, scene_motrixsim
from wuji_sim.platforms import motrixsim as platform

DEMO = "02_preset_poses"
NWORLD = 1
WORLD = 0
RENDERING = "MotrixSim physics / MotrixSim rendering"
LIVE_HOLD_S = 1.5
CAMERAS = (*scene.CAMERAS, scene.PREVIEW_CAMERA)


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(
        description="Render the preset hand poses from every scene camera on MotrixSim."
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
    # Framed like 03: its tracking motion passes through every preset pose.
    view = framing.view(asset.mjcf, args.hand, platform.PLATFORM, "tracking")
    render = {"camera_resolutions": scene_motrixsim.camera_resolutions(view, CAMERAS)} if args.headless else {}
    loaded = platform.load(asset.mjcf, nworld=NWORLD, scene=lambda spec: scene.add_scene(spec, args.hand, view),
                           description_version=asset.expected_version, **render)
    qpos_adr = list(loaded.qpos_adr)

    def pose_q(pose: str):
        q = scene.pose_vector(loaded.joint_names, pose)
        for name, value in zip(loaded.joint_names, q):
            lo, hi = loaded.model.jnt_range[loaded.model.joint(name).id]
            if not lo <= value <= hi:
                raise ValueError(f"pose {pose!r}: {name} = {value} rad is outside jnt_range [{lo}, {hi}]")
        return q

    def set_pose(q) -> None:
        qpos = loaded.model.qpos0.copy()
        qpos[qpos_adr] = q
        platform.set_state(loaded, qpos)

    poses = {}
    views = {}
    if args.headless:
        with scene_motrixsim.Renderer(loaded, view) as renderer:
            for pose in scene.POSES:
                q = pose_q(pose)
                set_pose(q)
                poses[pose] = {name: float(value) for name, value in zip(loaded.joint_names, q)}
                views[pose] = {camera: str(run.write_png(f"{pose}_{camera}", renderer.render(camera, WORLD)))
                               for camera in CAMERAS}
        results = {"scene": scene.scene_record(args.hand, view), "nworld": NWORLD, "poses": poses, "views": views}
    else:
        for pose in scene.POSES:
            pose_q(pose)
        results = {"scene": scene.scene_record(args.hand, view), "nworld": NWORLD}

    record = run.write(asset=asset.to_record(), load_report=loaded.report, results=results, rendering=RENDERING)
    print(f"record: {record.resolve()}")
    print(f"artifacts: {sum(len(v) for v in views.values())}")

    if not args.headless:
        def frame(t: float) -> None:
            pose = scene.POSES[round(t / LIVE_HOLD_S) % len(scene.POSES)]
            set_pose(pose_q(pose))

        with scene_motrixsim.Display(loaded, view) as display:
            scene_motrixsim.run_live(display, LIVE_HOLD_S, frame)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (assets.AssetError, profiles.ProfileError, records.RecordError, conventions.ViewerError,
            FileExistsError) as exc:
        sys.exit(f"error: {exc}")
