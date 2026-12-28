# SPDX-License-Identifier: Apache-2.0
import hashlib
import math
import os
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import imageio.v3 as iio
import motrixsim
import mujoco
import numpy as np
from motrixsim import msd

from wuji_sim import gains, profiles
from wuji_sim.platforms import _mjcf


PLATFORM = "motrixsim"
PROFILE_PATH = Path(__file__).resolve().parent.parent / "profiles" / "motrixsim.toml"
OPTION_FIELDS = ("timestep", "solver", "iterations", "tolerance")
SOLVERS = {"PGS": msd.SolverType.PGS, "Newton": msd.SolverType.Newton}
# MotrixSim stores float32; a relative difference below this is representation, not a backend change.
AUDIT_REL_TOL = 1e-6
GAIN_STABILITY_CRITERION = (
    "kp_j*dt^2/I_j < 4 for every actuated joint: MotrixSim integrates actuator and joint damping implicitly and "
    "actuator stiffness explicitly, so only the stiffness term bounds the timestep; I_j is the diagonal of the "
    "joint-space inertia matrix (mj_fullM of the MuJoCo model compiled from the same MjSpec, armature included) at "
    "qpos0"
)
FORCE_SENSOR_PREFIX = "wuji_actuatorfrc_"
ACTUATOR_FORCE_READOUT = (
    "<actuatorfrc> sensor: the actuator torque applied over the step, clip(kp*(clip(q_des) - q0) + kd*(qd_des - qd1) "
    "+ tau_ff, +-tau_limit) with the end-of-step joint velocity qd1. Backend difference: MotrixSim decides saturation "
    "on the end-of-step force, MuJoCo implicitfast on the start-of-step force (qd0, which its actuator_force also "
    "uses), so the two differ within a band of width kd*|qd1 - qd0| around the cap"
)
SCHEMA = profiles.Schema(
    platform=PLATFORM,
    groups={**_mjcf.PROFILE_GROUPS, "option": OPTION_FIELDS},
    rules={
        **{key: rule for key, rule in _mjcf.VALUE_RULES.items() if key[0] != "option"},
        ("option", "timestep"): _mjcf.VALUE_RULES[("option", "timestep")],
        ("option", "solver"): (f"one of {list(SOLVERS)}", lambda v: isinstance(v, str) and v in SOLVERS),
        ("option", "iterations"): _mjcf.VALUE_RULES[("option", "iterations")],
        ("option", "tolerance"): ("a positive number", lambda v: profiles.is_number(v) and v > 0),
    },
)


def load_profile(path: Path = PROFILE_PATH) -> dict:
    return profiles.load_profile(path, SCHEMA)


def _floats_text(values) -> str:
    return " ".join(repr(float(value)) for value in values)


# The six files of an MJCF cube texture in its face order, with the box face each one covers as (axis, sign).
CUBE_FACES = (("fileright", 0, 1), ("fileleft", 0, -1), ("fileup", 1, 1), ("filedown", 1, -1),
              ("filefront", 2, 1), ("fileback", 2, -1))
# A converted cube texture is a 2D atlas of its faces in CUBE_FACES order, ATLAS_COLUMNS per row.
ATLAS_COLUMNS = 3
ATLAS_ROWS = 2
GEOM_FRAME_ATTRIBUTES = ("pos", "quat", "euler", "axisangle", "xyaxes", "zaxis", "group")


def texture_cache_dir() -> Path:
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "wuji-sim" / "motrixsim-textures"


def _cube_atlas(files: Sequence[Path], cache_dir: Path) -> Path:
    """The 2D atlas of a cube texture's six face images, written once to `cache_dir` under a name from their
    content."""
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.read_bytes())
    atlas_path = cache_dir / f"cube-atlas-{digest.hexdigest()[:24]}.png"
    if atlas_path.is_file():
        return atlas_path
    faces = [iio.imread(path, mode="RGB") for path in files]
    if any(face.shape != faces[0].shape for face in faces):
        raise ValueError(f"cube texture faces {[str(p) for p in files]} differ in size: {[f.shape for f in faces]}")
    atlas = np.concatenate([np.concatenate(faces[row * ATLAS_COLUMNS:(row + 1) * ATLAS_COLUMNS], axis=1)
                            for row in range(ATLAS_ROWS)], axis=0)
    cache_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=cache_dir, prefix=f"{atlas_path.stem}.", suffix=".partial.png",
                                     delete=False) as tmp:
        partial = Path(tmp.name)
    try:
        iio.imwrite(partial, atlas)
        os.replace(partial, atlas_path)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    return atlas_path


def _cube_face_st(axis: int, sign: int, point: Sequence[float]) -> tuple[float, float]:
    """Image coordinates (s right, t down, in [0, 1]) that MuJoCo's cube-map lookup gives the point of the unit cube
    on face (axis, sign)."""
    x, y, z = point
    if axis == 0:
        return (1 - sign * z) / 2, (1 - y) / 2
    if axis == 1:
        return (1 + x) / 2, (1 + sign * z) / 2
    return (1 + sign * x) / 2, (1 - y) / 2


def _box_atlas_mesh(half: Sequence[float]) -> dict[str, str]:
    """MJCF <mesh> attributes of a box with half-sizes `half`: four vertices per face, wound outward, with
    texcoords that place each face's tile of the atlas the way MuJoCo maps the cube texture onto the box."""
    vertices, texcoords, faces = [], [], []
    for index, (_, axis, sign) in enumerate(CUBE_FACES):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        if sign < 0:
            u, v = v, u
        column, row = index % ATLAS_COLUMNS, index // ATLAS_COLUMNS
        base = len(vertices)
        for corner_u, corner_v in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            point = [0.0, 0.0, 0.0]
            point[axis], point[u], point[v] = float(sign), float(corner_u), float(corner_v)
            s, t = _cube_face_st(axis, sign, point)
            vertices.append([c * h for c, h in zip(point, half)])
            texcoords.append([(column + s) / ATLAS_COLUMNS, (row + t) / ATLAS_ROWS])
        faces += [base, base + 1, base + 2, base, base + 2, base + 3]
    return {"vertex": _floats_text(c for vertex in vertices for c in vertex),
            "texcoord": _floats_text(c for texcoord in texcoords for c in texcoord),
            "face": " ".join(map(str, faces))}


def _mjcf_for_motrixsim(xml: str, model: mujoco.MjModel, mjcf_dir: Path,
                        cache_dir: Path | None = None) -> tuple[str, list[dict]]:
    """Rewrite the MJCF exported by MjSpec.to_xml for `model` into the form loaded by MotrixSim: restore full-precision
    joint and actuator parameters (to_xml writes 6 significant digits); drop colorspace="auto"; and make plane geoms
    infinite (size 0 0) so both engines treat them as infinite planes and the batched renderer draws them once rather
    than once per world.

    A six-file cube texture used only by box geoms is converted into a 2D atlas of its faces (written to `cache_dir`,
    default texture_cache_dir(); relative face files resolve against `mjcf_dir` and the compiler's texturedir or
    assetdir); each box keeps colliding while hidden (rgba alpha 0, no material), and a visual-only box mesh
    (contype 0, conaffinity 0, mass 0) with atlas texcoords renders it as in MuJoCo. Any other file-based cube texture
    is dropped, leaving its materials in their own rgba."""
    root = ET.fromstring(xml)
    rewrites = []
    for element in root.iter("joint"):
        name = element.get("name")
        if name is None or mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) < 0:
            continue
        joint = model.joint(name)
        if joint.type[0] not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
            continue
        dof = int(joint.dofadr[0])
        element.set("armature", _floats_text([model.dof_armature[dof]]))
        element.set("frictionloss", _floats_text([model.dof_frictionloss[dof]]))
        element.set("damping", _floats_text([model.dof_damping[dof]]))
        if joint.limited[0]:
            element.set("range", _floats_text(joint.range))
        rewrites.append({"element": "joint", "name": name,
                         "rewrite": "full-precision armature, frictionloss, damping, range"})
    for element in root.iter("general"):
        name = element.get("name")
        if name is None or mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) < 0:
            continue
        actuator = model.actuator(name)
        element.set("gainprm", _floats_text(actuator.gainprm))
        element.set("biasprm", _floats_text(actuator.biasprm))
        if actuator.ctrllimited[0]:
            element.set("ctrlrange", _floats_text(actuator.ctrlrange))
        if actuator.forcelimited[0]:
            element.set("forcerange", _floats_text(actuator.forcerange))
        rewrites.append({"element": "general", "name": name,
                         "rewrite": "full-precision gainprm, biasprm, ctrlrange, forcerange"})
    for element in root.iter():
        if element.get("colorspace") == "auto":
            del element.attrib["colorspace"]
            rewrites.append(
                {"element": element.tag, "name": element.get("name"), "rewrite": 'dropped colorspace="auto"'}
            )
    materials = {material.get("name"): material for material in root.iter("material")}
    users: dict[str, list[ET.Element]] = {}
    for geom in root.iter("geom"):
        material = materials.get(geom.get("material"))
        if material is None:
            continue
        for name in {material.get("texture"), *(layer.get("texture") for layer in material.findall("layer"))}:
            if name is not None:
                users.setdefault(name, []).append(geom)
    compiler = root.find("compiler")
    texture_dir = mjcf_dir / ("" if compiler is None else compiler.get("texturedir") or compiler.get("assetdir") or "")
    parents = {child: parent for parent in root.iter() for child in parent}
    cache_dir = texture_cache_dir() if cache_dir is None else cache_dir
    cube = set()
    meshed = set()
    for asset in root.iter("asset"):
        for texture in asset.findall("texture"):
            if texture.get("type") != "cube" or texture.get("builtin", "none") != "none":
                continue
            name = texture.get("name")
            geoms = users.get(name, [])
            if all(texture.get(attribute) for attribute, _, _ in CUBE_FACES) and geoms and all(
                    geom.get("type") == "box" for geom in geoms):
                atlas = _cube_atlas([texture_dir / texture.attrib.pop(attribute) for attribute, _, _ in CUBE_FACES],
                                    cache_dir)
                texture.set("type", "2d")
                texture.set("file", str(atlas))
                rewrites.append({"element": "texture", "name": name, "rewrite": "six-file cube texture -> 2D atlas",
                                 "atlas": str(atlas)})
                for geom in geoms:
                    if geom in meshed:
                        continue
                    meshed.add(geom)
                    geom_name = geom.get("name")
                    visual_name = f"{geom_name}_visual"
                    half = [float(value) for value in geom.get("size").split()]
                    ET.SubElement(asset, "mesh", name=visual_name, **_box_atlas_mesh(half))
                    visual = ET.Element("geom", name=visual_name, type="mesh", mesh=visual_name,
                                        material=geom.attrib.pop("material"), contype="0", conaffinity="0",
                                        mass="0")
                    for attribute in GEOM_FRAME_ATTRIBUTES:
                        if attribute in geom.attrib:
                            visual.set(attribute, geom.get(attribute))
                    parent = parents[geom]
                    parent.insert(list(parent).index(geom) + 1, visual)
                    geom.set("rgba", "0 0 0 0")
                    rewrites.append({"element": "geom", "name": geom_name,
                                     "rewrite": f"hidden (rgba alpha 0, no material); drawn by geom {visual_name}"})
                    rewrites.append({"element": "geom", "name": visual_name,
                                     "rewrite": f"added visual-only box mesh with atlas texcoords for {geom_name}"})
                continue
            cube.add(name)
            asset.remove(texture)
            rewrites.append({"element": "texture", "name": name, "rewrite": "dropped file cube texture"})
        for material in asset.findall("material"):
            name = material.get("name")
            if material.get("texture") in cube:
                del material.attrib["texture"]
                rewrites.append({"element": "material", "name": name, "rewrite": "dropped texture"})
            for layer in material.findall("layer"):
                if layer.get("texture") in cube:
                    material.remove(layer)
                    rewrites.append({"element": "material", "name": name, "rewrite": "dropped texture layer"})
    for geom in root.iter("geom"):
        if geom.get("type") == "plane":
            size = geom.get("size", "0 0 0").split()
            infinite = ["0", "0", *size[2:]]
            geom.set("size", " ".join(infinite))
            rewrites.append({"element": "geom", "name": geom.get("name"),
                             "rewrite": f"size [{', '.join(size)}] -> [{', '.join(infinite)}] (infinite plane)"})
    return ET.tostring(root, encoding="unicode"), rewrites


def _differs(requested, effective) -> bool:
    if isinstance(requested, (list, tuple)):
        return len(requested) != len(effective) or any(map(_differs, requested, effective))
    return not math.isclose(requested, effective, rel_tol=AUDIT_REL_TOL)


def audit_backend(
    build: _mjcf.Build, scene_model: motrixsim.SceneModel, scene_data: motrixsim.SceneData, option: Mapping
) -> tuple[list[dict], list[str]]:
    """Compare the parameters reported by MotrixSim with the MuJoCo model compiled from the same MjSpec."""
    model = build.model
    imposed, checked = [], []

    def compare(parameter: str, pairs) -> None:
        checked.append(parameter)
        for index, requested, effective in pairs:
            if _differs(requested, effective):
                imposed.append({
                    "parameter": parameter if index is None else f"{parameter}[{index}]",
                    "requested": requested,
                    "effective": effective,
                    "note": "backend-imposed",
                })

    options = scene_model.options
    for name, effective in (
        ("timestep", float(options.timestep)),
        ("iterations", int(options.max_iterations)),
        ("tolerance", float(options.solver_tolerance)),
    ):
        compare(f"option.{name}", [(None, option[name], effective)])

    joints = [scene_model.get_joint(name) for name in build.joint_names]
    joint_ids = [model.joint(name).id for name in build.joint_names]
    dofs = [int(model.jnt_dofadr[j]) for j in joint_ids]
    compare("dof_armature", [(d, float(model.dof_armature[d]), float(j.armature)) for d, j in zip(dofs, joints)])
    compare("dof_frictionloss",
            [(d, float(model.dof_frictionloss[d]), float(j.frictionloss)) for d, j in zip(dofs, joints)])
    compare("jnt_range",
            [(i, model.jnt_range[i].tolist(), j.range.ravel().tolist()) for i, j in zip(joint_ids, joints)])

    actuators = [scene_model.get_actuator(model.actuator(a).name) for a in build.actuator_ids]
    pairs = list(zip(build.actuator_ids, actuators))
    compare("actuator_ctrlrange", [(a, model.actuator_ctrlrange[a].tolist(), list(act.ctrl_range)) for a, act in pairs])
    compare("actuator_forcerange",
            [(a, model.actuator_forcerange[a].tolist(), list(act.force_range)) for a, act in pairs])
    # Right after load every world's override reads back the model value (gainprm[0], -biasprm[1], -biasprm[2],
    # biasprm[0]); the checks below compare each world against the reference model.
    for name, reference in (
        ("gain", lambda a: float(model.actuator_gainprm[a, 0])),
        ("stiffness", lambda a: -float(model.actuator_biasprm[a, 1])),
        ("damping", lambda a: -float(model.actuator_biasprm[a, 2])),
        ("bias", lambda a: float(model.actuator_biasprm[a, 0])),
    ):
        compare(f"actuator_{name}_override", [
            (a, [reference(a)] * scene_data.shape[0], getattr(act, f"get_{name}_override")(scene_data).tolist())
            for a, act in pairs
        ])

    backend_geoms = {geom.name: geom for geom in scene_model.geoms if geom.name}
    compare("geom_friction", [
        (g, model.geom_friction[g].tolist(), backend_geoms[model.geom(g).name].friction.tolist())
        for g in range(model.ngeom)
        if (model.geom_contype[g] or model.geom_conaffinity[g]) and model.geom(g).name in backend_geoms
    ])
    return imposed, checked


def _resolution(name: str, value) -> list[int]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if not (isinstance(value, (list, tuple)) and len(value) == 2 and all(map(profiles.is_count, value))):
        raise ValueError(f"{name} must be two positive integers (width, height), got {value!r}")
    return [int(value[0]), int(value[1])]


def _qpos_map(model: mujoco.MjModel, scene_model: motrixsim.SceneModel) -> tuple[int, ...]:
    """MotrixSim dof_pos index of each MuJoCo qpos entry. MuJoCo stores quaternions wxyz, MotrixSim xyzw; an
    unnamed free joint (MotrixSim floating base without a name) is found through its body name."""
    qpos_map = [None] * model.nq
    for j in range(model.njnt):
        adr, kind, name = int(model.jnt_qposadr[j]), model.jnt_type[j], model.joint(j).name
        if kind == mujoco.mjtJoint.mjJNT_FREE:
            body = model.body(int(model.jnt_bodyid[j])).name
            backend = scene_model.get_body(body)
            if backend is None:
                raise profiles.ProfileError(f"MotrixSim has no body {body!r} for the free joint of that MuJoCo body")
            dof = backend.get_dof_pos_indices().tolist()
            order = (0, 1, 2, 6, 3, 4, 5)
        else:
            backend = scene_model.get_joint(name)
            if backend is None:
                raise profiles.ProfileError(f"MotrixSim has no joint {name!r}")
            start = int(backend.dof_pos_index)
            if kind == mujoco.mjtJoint.mjJNT_BALL:
                dof, order = list(range(start, start + 4)), (3, 0, 1, 2)
            else:
                dof, order = [start], (0,)
        for offset, position in enumerate(order):
            qpos_map[adr + offset] = int(dof[position])
    if sorted(qpos_map) != list(range(scene_model.num_dof_pos)):
        raise profiles.ProfileError(
            f"MuJoCo qpos ({model.nq}) does not map one-to-one onto MotrixSim dof_pos ({scene_model.num_dof_pos})"
        )
    return tuple(qpos_map)


@dataclass(kw_only=True)
class Loaded(_mjcf.Loaded):
    scene_model: motrixsim.SceneModel
    scene_data: motrixsim.SceneData
    nworld: int
    # GeneralActuators driving joint_names, in that order.
    actuators: tuple
    joint_dof_pos: tuple[int, ...]
    joint_dof_vel: tuple[int, ...]
    qpos_map: tuple[int, ...]
    force_sensors: tuple[str, ...]
    # True while the actuators' bias overrides carry a MIT feedforward; separate from host_mit_active.
    backend_mit_active: bool = False


def load(
    mjcf: Path,
    *,
    nworld: int,
    scene: Callable[[mujoco.MjSpec], None] | None = None,
    overrides: Mapping | None = None,
    profile_path: Path = PROFILE_PATH,
    model_overrides_path: Path = profiles.MODEL_OVERRIDES_PATH,
    description_version: str | None = None,
    tau_limits: Mapping | None = None,
    camera_resolutions: Mapping[str, Sequence[int]] | None = None,
    system_camera_resolution: Sequence[int] | None = None,
) -> Loaded:
    """`camera_resolutions` maps MJCF camera names to (width, height) and makes those cameras render offscreen
    images; `system_camera_resolution` sizes the system camera. Physics-only callers pass neither."""
    if isinstance(nworld, bool) or not isinstance(nworld, int) or nworld < 1:
        raise ValueError(f"nworld must be a positive integer, got {nworld!r}")

    def scene_with_sensors(spec: mujoco.MjSpec) -> None:
        if scene is not None:
            scene(spec)
        for joint, actuator in _mjcf.position_actuators(spec).items():
            spec.add_sensor(name=FORCE_SENSOR_PREFIX + joint, type=mujoco.mjtSensor.mjSENS_ACTUATORFRC,
                            objtype=mujoco.mjtObj.mjOBJ_ACTUATOR, objname=actuator.name)

    build = _mjcf.build(
        mjcf,
        SCHEMA,
        scene=scene_with_sensors,
        overrides=overrides,
        profile_path=profile_path,
        tau_limits=tau_limits,
        model_overrides_path=model_overrides_path,
        description_version=description_version,
    )
    model = build.model
    # Require positive actuator damping in the imported MJCF; set_gains may still lower it to 0 after loading.
    undamped = [name for name, kd in zip(build.joint_names, build.kd) if not kd > 0]
    if undamped:
        raise ValueError(
            f"MotrixSim needs a positive actuator damping (-biasprm[2]) in the MJCF for every hand actuator; "
            f"joints {undamped} have none"
        )
    option = {name: build.profile["params"]["option"][name]["value"] for name in OPTION_FIELDS}
    for entry in build.applied:
        group, name = entry["parameter"].split(".", 1)
        if group == "option":
            option[name] = entry["value"]

    xml, rewrites = _mjcf_for_motrixsim(build.spec.to_xml(), model, build.mjcf.parent)
    world = msd.from_str(xml, format="mjcf", file_path=str(build.mjcf))
    simulate = world.simulate_option
    simulate.timestep = option["timestep"]
    simulate.solver_type = SOLVERS[option["solver"]]
    simulate.constraint_solver_iterations = option["iterations"]
    simulate.constraint_solver_tolerance = option["tolerance"]
    cameras = {}
    if camera_resolutions is not None:
        available = {camera.name: camera for camera in world.hierarchy.cameras}
        for name, value in camera_resolutions.items():
            if name not in available:
                raise ValueError(f"camera {name!r} is not in the model; cameras: {sorted(filter(None, available))}")
            cameras[name] = _resolution(f"camera_resolutions[{name!r}]", value)
            available[name].resolution = cameras[name]
            available[name].render_target = msd.RenderTarget.Image
    if system_camera_resolution is not None:
        system_camera_resolution = _resolution("system_camera_resolution", system_camera_resolution)
        world.system_camera.resolution = system_camera_resolution
        world.system_camera.render_target = msd.RenderTarget.Image
    scene_model = world.build()
    scene_data = motrixsim.SceneData(scene_model, batch=(nworld,))
    # A new SceneData has no link or camera poses until a step or forward kinematics.
    motrixsim.forward_kinematic(scene_model, scene_data)

    hinge_names = list(scene_model.joint_names)
    model_joints = [model.joint(j).name for j in range(model.njnt) if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE]
    if sorted(hinge_names) != sorted(model_joints) or scene_model.num_actuators != model.nu:
        raise profiles.ProfileError(
            f"MotrixSim imported joints {hinge_names} and {scene_model.num_actuators} actuators; the MuJoCo model "
            f"has joints {model_joints} and {model.nu} actuators"
        )
    actuators = tuple(scene_model.get_actuator(model.actuator(a).name) for a in build.actuator_ids)
    not_general = [(act.name, act.typ) for act in actuators if act.typ != "general"]
    if not_general:
        raise profiles.ProfileError(
            f"MotrixSim imported hand actuators {not_general}; wuji-sim drives them through GeneralActuator overrides"
        )
    joints = [scene_model.get_joint(name) for name in build.joint_names]

    imposed, checked = audit_backend(build, scene_model, scene_data, option)
    report = _mjcf.report(build, PLATFORM, _mjcf.host_arrays(model), jacobian=False)
    # Use the configured solver type from the import options ("SolverType.Newton").
    solver_type = str(simulate.solver_type).rpartition(".")[2]
    backend_option = {
        "timestep": float(scene_model.options.timestep),
        "solver": solver_type,
        "iterations": int(scene_model.options.max_iterations),
        "tolerance": float(scene_model.options.solver_tolerance),
    }
    for entry in build.applied:
        group, name = entry["parameter"].split(".", 1)
        if group == "option":
            entry["backend"] = backend_option[name]
    for name, entry in report["option"].items():
        entry["backend"] = backend_option[name]
    report["backend_imposed"] = imposed
    report["backend_checked"] = checked
    report["import_options"] = {
        "nworld": nworld,
        "mjcf_rewrites": rewrites,
        "solver_type": solver_type,
        "friction_model": int(simulate.friction_model),
        "safty_damping_clamp": bool(simulate.safty_damping_clamp),
        "actuator_implicit_stiffness": {
            name: bool(scene_model.low.actuators[act.index].implicit_stiffness)
            for name, act in zip(build.joint_names, actuators)
        },
        "actuator_force_readout": ACTUATOR_FORCE_READOUT,
        "render": {
            "camera_resolutions": cameras or None,
            "system_camera_resolution": system_camera_resolution,
            "system_camera_fovy": float(world.system_camera.fovy),
            "system_camera_render_target": str(world.system_camera.render_target).rpartition(".")[2],
        },
    }
    return Loaded(
        **build.loaded_fields(),
        report=report,
        scene_model=scene_model,
        scene_data=scene_data,
        nworld=nworld,
        actuators=actuators,
        joint_dof_pos=tuple(int(joint.dof_pos_index) for joint in joints),
        joint_dof_vel=tuple(int(joint.dof_vel_index) for joint in joints),
        qpos_map=_qpos_map(model, scene_model),
        force_sensors=tuple(FORCE_SENSOR_PREFIX + name for name in build.joint_names),
    )


def check_gain_stability(loaded: Loaded, kp: Sequence[float], kd: Sequence[float]) -> dict:
    return gains.stability(
        loaded.joint_names,
        loaded.joint_inertia,
        float(loaded.model.opt.timestep),
        kp,
        kd,
        criterion=GAIN_STABILITY_CRITERION,
    )


def set_gains(loaded: Loaded, kp: Sequence[float], kd: Sequence[float]) -> None:
    # The host model gets the same gains, so CPU MuJoCo replays on loaded.model use the same controller.
    kp, kd = _mjcf.set_host_gains(loaded, kp, kd)
    for actuator, gain_kp, gain_kd in zip(loaded.actuators, kp, kd):
        actuator.set_gain_override(loaded.scene_data, gain_kp)
        actuator.set_stiffness_override(loaded.scene_data, gain_kp)
        actuator.set_damping_override(loaded.scene_data, gain_kd)


def _world_rows(loaded: Loaded, name: str, values, width: int, what: str) -> tuple[list, bool]:
    """`values` of shape (width,) for every world or (nworld, width), as Python lists: (rows, per_world)."""
    if hasattr(values, "tolist"):
        values = values.tolist()
    values = list(values)
    if len(values) == width and not any(isinstance(v, (list, tuple)) for v in values):
        return [[float(v) for v in values]], False
    if len(values) == loaded.nworld and all(isinstance(row, (list, tuple)) and len(row) == width for row in values):
        return [[float(v) for v in row] for row in values], True
    shape = (len(values), *({len(row) for row in values if isinstance(row, (list, tuple))} or ()))
    raise ValueError(f"{name} must have shape ({width},) or ({loaded.nworld}, {width}) for {what}, got {shape}")


def _commands(loaded: Loaded, **named) -> tuple[dict[str, list], bool]:
    """Each command as rows over worlds: one row for every world, or nworld rows when any command is per world."""
    n = len(loaded.joint_names)
    parsed = {
        name: _world_rows(loaded, name, values, n, f"joints {loaded.joint_names}") for name, values in named.items()
    }
    for name, (rows, _) in parsed.items():
        for row in rows:
            for joint, value in zip(loaded.joint_names, row, strict=True):
                if not math.isfinite(value):
                    raise ValueError(f"{name} for joint {joint!r} must be finite, got {value}")
    per_world = any(flag for _, flag in parsed.values())
    commands = {
        name: rows * loaded.nworld if per_world and not flag else rows for name, (rows, flag) in parsed.items()
    }
    return commands, per_world


def _column(rows: list, j: int, per_world: bool):
    """Joint j's value: a float for every world, or a list over worlds."""
    return [row[j] for row in rows] if per_world else rows[0][j]


def set_position_target(loaded: Loaded, q_des) -> None:
    """Joint targets of shape (n,) for every world or (nworld, n); clears a MIT feedforward left by set_mit_command."""
    commands, per_world = _commands(loaded, q_des=q_des)
    if loaded.backend_mit_active:
        for actuator in loaded.actuators:
            actuator.set_bias_override(loaded.scene_data, 0.0)
        loaded.backend_mit_active = False
    for j, actuator in enumerate(loaded.actuators):
        actuator.set_ctrl(loaded.scene_data, _column(commands["q_des"], j, per_world))


def set_mit_command(loaded: Loaded, q_des, qd_des, tau_ff) -> None:
    """Drive tau = clip(kp*(clip(q_des) - q) + kd*(qd_des - qd) + tau_ff, +-tau_limit) in every world; each argument
    has shape (n,) for every world or (nworld, n). kd*qd_des + tau_ff goes into each actuator's bias override."""
    commands, per_world = _commands(loaded, q_des=q_des, qd_des=qd_des, tau_ff=tau_ff)
    bias_rows = [
        [gain_kd * velocity + torque for gain_kd, velocity, torque in zip(loaded.kd, qd_row, tau_row)]
        for qd_row, tau_row in zip(commands["qd_des"], commands["tau_ff"])
    ]
    loaded.backend_mit_active = True
    for j, actuator in enumerate(loaded.actuators):
        actuator.set_ctrl(loaded.scene_data, _column(commands["q_des"], j, per_world))
        actuator.set_bias_override(loaded.scene_data, _column(bias_rows, j, per_world))


def step(loaded: Loaded) -> None:
    motrixsim.step(loaded.scene_model, loaded.scene_data)


def joint_state(loaded: Loaded):
    """(q, qd), each of shape (nworld, n) in joint_names order."""
    return (
        loaded.scene_data.dof_pos[:, list(loaded.joint_dof_pos)],
        loaded.scene_data.dof_vel[:, list(loaded.joint_dof_vel)],
    )


def actuator_force(loaded: Loaded):
    """Shape (nworld, n) in joint_names order; what the value is: ACTUATOR_FORCE_READOUT."""
    return loaded.scene_model.get_sensor_values(list(loaded.force_sensors), loaded.scene_data)


def set_state(loaded: Loaded, qpos) -> None:
    """Set every world to `qpos` in the MuJoCo layout, shape (model.nq,) or (nworld, model.nq), at rest. Like any
    SceneData.reset this returns ctrl to the model defaults; gain and bias overrides are kept."""
    rows, per_world = _world_rows(loaded, "qpos", qpos, loaded.model.nq, "the MuJoCo qpos layout")
    dof_pos = []
    for row in rows:
        dof = [0.0] * len(row)
        for index, value in zip(loaded.qpos_map, row):
            dof[index] = value
        dof_pos.append(dof)
    loaded.scene_data.reset(
        loaded.scene_model,
        dof_pos=dof_pos if per_world else dof_pos[0],
        dof_vel=[0.0] * loaded.scene_model.num_dof_vel,
        forward_kinematic=True,
    )


def host_data(loaded: Loaded, world_id: int = 0) -> mujoco.MjData:
    """loaded.data posed at `world_id`'s MotrixSim state (velocities zero), kinematics and cameras updated."""
    if not 0 <= world_id < loaded.nworld:
        raise ValueError(f"world_id {world_id} is outside the batch of {loaded.nworld} world(s)")
    dof_pos = loaded.scene_data.dof_pos[world_id].tolist()
    for qpos_index, index in enumerate(loaded.qpos_map):
        loaded.data.qpos[qpos_index] = dof_pos[index]
    loaded.data.qvel[:] = 0.0
    mujoco.mj_kinematics(loaded.model, loaded.data)
    mujoco.mj_comPos(loaded.model, loaded.data)
    mujoco.mj_camlight(loaded.model, loaded.data)
    return loaded.data
