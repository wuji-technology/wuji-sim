# Asset Lookup and Digest Check

`wuji_sim.assets.resolve(hand, asset_root=None, strict=False)` finds the hand model in this order:

1. `--asset-root` (the `asset_root` argument);
2. `$WUJI_DESCRIPTION_ROOT`;
3. the installed `wuji-hand2-2-description` package (every Pixi environment locks version `2026.12.21`).

The first two point at the `hand2/hand2_2/body` directory of a wuji-description checkout. If none of the three is
available, `assets.AssetError` is raised.

It then hashes every regular file under the root into a SHA-256 manifest digest and compares it against
`assets-expected.toml` for `hand2_2` (currently `v2026.12.21`). The two kinds of root use different file sets:

- A wuji-description checkout is hashed without the root-level `package.xml` and `CMakeLists.txt`, and compared
  against `digest`.
- The installed package (any root containing `manifest.json`) ships only `mjcf/`, `urdf/`, `meshes/` and `usd/`.
  It is hashed without its generated `__init__.py`, `_version.py` and `manifest.json` (and `__pycache__/`), and
  compared against `package_digest`. The recomputed digest must also equal the `digest` declared in the package's
  own `manifest.json`; otherwise `assets.AssetError` is raised.

- Digest matches: `asset.status == "matches-expected"`.
- Digest differs: a `AssetsModifiedWarning` is raised and `asset.status == "assets-modified"`, unless
  `--strict` is given, in which case `assets.AssetError` is raised instead.

The `v2026.12.21` MJCF and USD supply each hand body's mass and each joint's armature.
`wuji_sim/model_overrides.toml` accepts joint torque limits only (`joint_torque_limit`, `N*m`), carrying the `wuji-sdk 2026.12.21` per-joint defaults; mass and armature tables are rejected.

The `product` and `description_version` headers must match the resolved asset. Every effective value is recorded in the run record alongside its original hand-model value.
