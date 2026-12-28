# SPDX-License-Identifier: Apache-2.0
import ctypes
import functools
import os
import time
from collections.abc import Callable, Sequence

import numpy as np
from motrixsim.render import RenderApp

from wuji_sim import conventions, framing, scene
from wuji_sim.platforms import motrixsim as platform

FIXED_CAMERA_SIZE = (640, 480)  # same as scene.SceneRenderer's default
# As in scene.SceneRenderer: the hand model keeps its collision meshes in geom group 2 and add_scene moves the wrist
# mount there.
HIDDEN_GEOM_GROUP = 2
# Right after launch a camera returns frames of a partly loaded scene, 60-95 grey levels (mean abs) from the loaded
# one; once loaded, consecutive frames of one state differ by < 1.5.
SETTLE_DIFF = 2.0
# A partly loaded frame repeated unchanged for up to 0.08 s in measurement, so one agreeing pair proves nothing.
SETTLE_S = 0.25
SETTLE_MAX_CAPTURES = 60
# Every measured capture completed on its first sync(wait=True).
CAPTURE_SYNCS = 1
# A MotrixSim window draws a frame only when the client syncs, and a sync blocks until the display refresh (60 Hz).
LIVE_SYNC_HZ = 60.0
VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO = 1
VK_SUCCESS = 0


class _VkInstanceCreateInfo(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_uint32), ("pNext", ctypes.c_void_p), ("flags", ctypes.c_uint32),
                ("pApplicationInfo", ctypes.c_void_p), ("enabledLayerCount", ctypes.c_uint32),
                ("ppEnabledLayerNames", ctypes.c_void_p), ("enabledExtensionCount", ctypes.c_uint32),
                ("ppEnabledExtensionNames", ctypes.c_void_p)]


@functools.cache
def _vulkan_devices() -> tuple[int, str]:
    """(number of Vulkan physical devices, how they were counted), through the Vulkan loader the renderer loads."""
    try:
        vulkan = ctypes.CDLL("libvulkan.so.1")
    except OSError as exc:
        return 0, f"the Vulkan loader libvulkan.so.1 did not load: {exc}"
    vulkan.vkCreateInstance.restype = ctypes.c_int32
    vulkan.vkCreateInstance.argtypes = [ctypes.POINTER(_VkInstanceCreateInfo), ctypes.c_void_p,
                                        ctypes.POINTER(ctypes.c_void_p)]
    vulkan.vkEnumeratePhysicalDevices.restype = ctypes.c_int32
    vulkan.vkEnumeratePhysicalDevices.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p]
    vulkan.vkDestroyInstance.restype = None
    vulkan.vkDestroyInstance.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    instance = ctypes.c_void_p()
    info = _VkInstanceCreateInfo(sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO)
    result = vulkan.vkCreateInstance(ctypes.byref(info), None, ctypes.byref(instance))
    if result != VK_SUCCESS:
        # VK_ERROR_INCOMPATIBLE_DRIVER (-9) when the loader finds no driver.
        return 0, f"vkCreateInstance returned VkResult {result}"
    try:
        count = ctypes.c_uint32()
        result = vulkan.vkEnumeratePhysicalDevices(instance, ctypes.byref(count), None)
        if result != VK_SUCCESS:
            return 0, f"vkEnumeratePhysicalDevices returned VkResult {result}"
        return count.value, f"vkEnumeratePhysicalDevices found {count.value}"
    finally:
        vulkan.vkDestroyInstance(instance, None)


def _require_vulkan_device() -> None:
    """Raise conventions.ViewerError unless Vulkan sees a physical device before starting the renderer."""
    count, how = _vulkan_devices()
    if count == 0:
        raise conventions.ViewerError(
            f"the MotrixSim renderer needs a Vulkan driver, and Vulkan sees no device ({how}); install a Vulkan driver "
            "(NVIDIA: the proprietary driver; Mesa GPU or CPU lavapipe: mesa-vulkan-drivers). `vulkaninfo --summary` "
            "(package vulkan-tools) lists the devices Vulkan sees; VK_ICD_FILENAMES or VK_DRIVER_FILES, when set, limit "
            "the drivers it loads. Physics alone needs no Vulkan driver."
        )


def camera_resolutions(view: framing.View, cameras: Sequence[str]) -> dict[str, tuple[int, int]]:
    """The `camera_resolutions` argument of motrixsim.load for the named scene cameras: scene.PREVIEW_CAMERA at
    view.render_size, every other camera at FIXED_CAMERA_SIZE, the sizes the MuJoCo examples render them at."""
    return {
        camera: tuple(view.render_size) if camera == scene.PREVIEW_CAMERA else FIXED_CAMERA_SIZE
        for camera in cameras
    }


def _render_offsets(loaded: platform.Loaded, render_offsets) -> list[list[float]] | None:
    if render_offsets is None:
        return None
    offsets = np.asarray(render_offsets, dtype=np.float64)
    if offsets.shape != (loaded.nworld, 3):
        raise ValueError(f"render_offsets must have shape ({loaded.nworld}, 3), got {offsets.shape}")
    return offsets.tolist()


def _launch(app: RenderApp, loaded: platform.Loaded, offsets: list[list[float]] | None, view: framing.View) -> None:
    app.launch(loaded.scene_model, batch=loaded.nworld, render_offset=offsets)
    app.opt.set_group_vis(HIDDEN_GEOM_GROUP, False)
    # MotrixSim's set_view angles follow the mjvCamera convention of framing.View.
    app.system_camera.set_view(lookat=list(view.camera_target), distance=view.distance_m,
                               elevation=view.elevation_deg, azimuth=view.azimuth_deg)


class Renderer:
    """Headless MotrixSim renderer bound to one loaded model (scene.SceneRenderer's role); the named cameras are the
    model's MJCF scene cameras, so they sit and aim exactly as in MuJoCo. Use it as a context manager."""

    def __init__(self, loaded: platform.Loaded, view: framing.View, *, render_offsets=None):
        render = loaded.report["import_options"]["render"]
        self._sizes = dict(render["camera_resolutions"] or {})
        self._system_size = render["system_camera_resolution"]
        if not self._sizes and self._system_size is None:
            raise ValueError("load the model with camera_resolutions or system_camera_resolution to render it")
        self._loaded = loaded
        self._view = view
        self._offsets = _render_offsets(loaded, render_offsets)
        self._app: RenderApp | None = None
        self._link_poses = None
        self._solo = False

    def __enter__(self) -> "Renderer":
        _require_vulkan_device()
        self._app = RenderApp(headless=True)
        try:
            _launch(self._app, self._loaded, self._offsets, self._view)
            if self._system_size is not None:
                self._settle("system", self.render_view)
            for camera in self._sizes:
                self._settle(camera, functools.partial(self.render, camera))
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def _settle(self, camera: str, capture: Callable[[], np.ndarray]) -> None:
        """Capture `camera` until its frames stop changing for SETTLE_S."""
        previous = capture().astype(np.int16)
        stable_since = time.perf_counter()
        changed = 0
        while True:
            image = capture().astype(np.int16)
            now = time.perf_counter()
            if np.abs(image - previous).mean() >= SETTLE_DIFF:
                changed += 1
                if changed >= SETTLE_MAX_CAPTURES:
                    raise RuntimeError(
                        f"camera {camera!r} still changed after {SETTLE_MAX_CAPTURES} captures of one state; "
                        "the scene did not finish loading"
                    )
                stable_since = now
            elif now - stable_since >= SETTLE_S:
                return
            previous = image

    def _require_app(self) -> RenderApp:
        if self._app is None:
            raise RuntimeError("Renderer renders only inside its `with` block")
        return self._app

    def _capture(self, task, source, camera: str) -> np.ndarray:
        for _ in range(CAPTURE_SYNCS):
            self._app.sync(source, wait=True)
            image = task.take_image()
            if image is not None:
                return np.ascontiguousarray(np.asarray(image.pixels)[..., :3])
        raise RuntimeError(f"MotrixSim returned no image of camera {camera!r} after {CAPTURE_SYNCS} sync(s)")

    def render(self, camera: str, world: int = 0) -> np.ndarray:
        """HxWx3 uint8 of a named scene camera in one world, at its camera_resolutions size."""
        if camera not in self._sizes:
            raise ValueError(f"camera {camera!r} was not given a size in motrixsim.load(camera_resolutions=...); "
                             f"sized cameras: {sorted(self._sizes)}")
        if not 0 <= world < self._loaded.nworld:
            raise ValueError(f"world {world} is outside the batch of {self._loaded.nworld} world(s)")
        app = self._require_app()
        loaded = self._loaded
        source = loaded.scene_data
        if loaded.nworld > 1:
            # Scene cameras draw only render instance 0: pose it as `world` and hide the rest, whose shadows show.
            if not self._solo:
                app.set_all_scene_vis(False)
                app.set_scene_vis([0], True)
                self._solo = True
            source = self._link_poses = loaded.scene_model.get_link_poses(loaded.scene_data, out=self._link_poses)
            source[0] = source[world]
        task = app.get_camera(loaded.scene_model.cameras.get_index(camera)).capture()
        return self._capture(task, source, camera)

    def render_view(self) -> np.ndarray:
        """The system camera placed at the view's preview camera pose; with render_offsets, every world in one image."""
        if self._system_size is None:
            raise ValueError("render_view needs motrixsim.load(system_camera_resolution=...)")
        app = self._require_app()
        if self._solo:
            app.set_all_scene_vis(True)
            self._solo = False
        return self._capture(app.system_camera.capture(), self._loaded.scene_data, "system")

    def close(self) -> None:
        if self._app is not None:
            self._app.close()
            self._app = None
        self._solo = False


class Display:
    """Windowed MotrixSim viewer (scene.Display(headless=False)'s role), opened on the view's preview camera pose."""

    def __init__(self, loaded: platform.Loaded, view: framing.View, *, render_offsets=None):
        if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            raise conventions.ViewerError(
                "no DISPLAY or WAYLAND_DISPLAY is set, so a MotrixSim viewer window cannot open; "
                f"{conventions.headless_rerun_hint()}"
            )
        # --headless renders through Vulkan too, so this error carries no headless rerun hint.
        _require_vulkan_device()
        offsets = _render_offsets(loaded, render_offsets)
        self._data = loaded.scene_data
        self._app: RenderApp | None = None
        try:
            self._app = RenderApp(headless=False)
            _launch(self._app, loaded, offsets, view)
        except Exception as exc:
            self.close()
            raise conventions.ViewerError(
                f"could not open a MotrixSim viewer window: {exc}; {conventions.headless_rerun_hint()}"
            ) from exc

    def sync(self) -> None:
        if self._app is not None:
            self._app.sync(self._data)

    def is_running(self) -> bool:
        return self._app is not None and not self._app.is_closed

    def close(self) -> None:
        if self._app is not None:
            self._app.close()
            self._app = None
        self._solo = False

    def __enter__(self) -> "Display":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()


def run_live(display: Display, dt: float, frame: Callable[[float], None]) -> None:
    """Run a live demo in real time like scene.run_live: call `frame(t)` once per `dt` seconds of demo time, paced to
    wall-clock time, until the user closes the window; sync the window LIVE_SYNC_HZ times a second whatever `dt` is.
    When frames cost more than `dt`, demo time falls behind wall-clock time instead of catching up in a burst."""
    period = 1.0 / LIVE_SYNC_HZ
    origin = time.perf_counter()
    t = 0.0
    while display.is_running():
        started = time.perf_counter()
        elapsed = started - origin
        if elapsed - t > period:
            origin += elapsed - t - period
            elapsed = t + period
        while t <= elapsed:
            frame(t)
            t += dt
        display.sync()
        time.sleep(max(0.0, period - (time.perf_counter() - started)))
