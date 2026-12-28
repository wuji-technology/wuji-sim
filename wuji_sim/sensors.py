# SPDX-License-Identifier: Apache-2.0
import math

VELOCITY_FILTER_CUTOFF_HZ = 30.0


def _is_torch_tensor(value) -> bool:
    return hasattr(value, "mul_") and hasattr(value, "add_") and hasattr(value, "fill_")


def _is_numpy_array(value) -> bool:
    return (
        not _is_torch_tensor(value)
        and hasattr(value, "__array__")
        and hasattr(value, "fill")
        and hasattr(value, "copy")
        and hasattr(value, "__setitem__")
    )


def _is_bool_value(value) -> bool:
    if isinstance(value, bool):
        return True
    dtype = getattr(value, "dtype", None)
    if dtype is None or getattr(dtype, "is_floating_point", False):
        return False
    kind = getattr(dtype, "kind", None)
    if kind is not None:
        return kind == "b"
    return str(dtype) == "torch.bool"


def _is_real_number(value) -> bool:
    if _is_bool_value(value):
        return False
    if isinstance(value, (int, float)):
        return True
    if not _is_numpy_array(value) and not _is_torch_tensor(value):
        kind = getattr(getattr(value, "dtype", None), "kind", None)
        if kind in ("f", "i", "u") and getattr(value, "shape", None) == ():
            return True
    return False


def _is_supported_velocity(value) -> bool:
    if _is_bool_value(value):
        return False
    return (
        isinstance(value, (list, tuple))
        or _is_real_number(value)
        or _is_torch_tensor(value)
        or _is_numpy_array(value)
    )


def lowpass_alpha(dt: float, cutoff: float = VELOCITY_FILTER_CUTOFF_HZ) -> float:
    """First-order ZOH smoothing factor `1 - exp(-2 * pi * cutoff * dt)`."""
    if not (_is_real_number(dt) and _is_real_number(cutoff)):
        raise TypeError("dt and cutoff must be real numbers")
    dt = float(dt)
    cutoff = float(cutoff)
    if not (math.isfinite(dt) and math.isfinite(cutoff) and dt > 0.0 and cutoff > 0.0):
        raise ValueError("dt and cutoff must be finite and positive")
    return 1.0 - math.exp(-2.0 * math.pi * cutoff * dt)


def _to_float_list(values) -> list[float]:
    if isinstance(values, (str, bytes)):
        raise TypeError("velocity sequence cannot be str or bytes")
    out = []
    for v in values:
        if _is_bool_value(v):
            raise TypeError("sequence elements must be real numbers, not bool")
        out.append(float(v))
    return out


def _copy_state(value):
    if value is None:
        return None
    if _is_bool_value(value):
        raise TypeError("filter state cannot be bool")
    if isinstance(value, (list, tuple)):
        return _to_float_list(value)
    if _is_real_number(value):
        return float(value)
    if _is_torch_tensor(value):
        if value.is_floating_point():
            return value.clone()
        state = value * 0.0
        state.copy_(value)
        return state
    if _is_numpy_array(value):
        if getattr(value.dtype, "kind", None) == "f":
            return value.copy()
        return value.astype(float, copy=True)
    raise TypeError(
        f"unsupported filter state type {type(value).__name__}; "
        "expected real scalar, 1-D list/tuple, NumPy ndarray, or Torch Tensor"
    )


def _is_empty_env_ids(env_ids) -> bool:
    if isinstance(env_ids, (slice, int)) and not isinstance(env_ids, bool):
        return False
    if _is_torch_tensor(env_ids):
        if _is_bool_value(env_ids):
            return not bool(env_ids.any())
        return int(env_ids.numel()) == 0
    if _is_numpy_array(env_ids):
        if _is_bool_value(env_ids):
            return not bool(env_ids.any())
        return int(env_ids.size) == 0
    if hasattr(env_ids, "__len__"):
        return len(env_ids) == 0
    return False


class JointVelocityFilter:
    """First-order ZOH filter on joint velocity.

    Defaults to zero-initialized state (`initial=0.0`; pass `initial=None` to initialize from the first sample).
    Updates Torch tensors and NumPy arrays in place and returns `self.value` directly, so callers keeping history
    across steps must copy/clone the returned buffer. Supports partial resets via `reset(initial=0.0, env_ids=...)`.
    """

    def __init__(self, dt: float, cutoff: float = VELOCITY_FILTER_CUTOFF_HZ, *, initial=0.0):
        self.alpha = lowpass_alpha(dt, cutoff)
        self.dt = float(dt)
        self.cutoff = float(cutoff)
        self.value = None
        self._pending_initial = None
        self._scratch = None
        self.reset(initial)

    def reset(self, initial=0.0, env_ids=None) -> None:
        if _is_bool_value(initial):
            raise TypeError("initial state cannot be bool")
        if env_ids is not None:
            fill = 0.0 if initial is None else initial
            if self.value is None:
                if _is_empty_env_ids(env_ids):
                    return
                if (
                    _is_real_number(fill)
                    and self._pending_initial is not None
                    and float(fill) == self._pending_initial
                ):
                    return
                raise RuntimeError(
                    "cannot partially reset env_ids to a distinct initial value before the first update() allocates state"
                )
            if isinstance(self.value, list):
                if _is_real_number(fill):
                    scalar = float(fill)
                    if isinstance(env_ids, slice):
                        self.value[env_ids] = [scalar] * len(range(len(self.value))[env_ids])
                    elif isinstance(env_ids, int) and not isinstance(env_ids, bool):
                        self.value[env_ids] = scalar
                    else:
                        for index in env_ids:
                            self.value[index] = scalar
                else:
                    values = _to_float_list(fill)
                    indices = list(range(len(self.value))[env_ids]) if isinstance(env_ids, slice) else list(env_ids)
                    for index, val in zip(indices, values, strict=True):
                        self.value[index] = val
            else:
                if not _is_supported_velocity(fill):
                    raise TypeError(
                        f"unsupported reset fill type {type(fill).__name__}; "
                        "expected real scalar, 1-D list/tuple, NumPy ndarray, or Torch Tensor"
                    )
                self.value[env_ids] = fill
            return
        if _is_real_number(initial):
            scalar = float(initial)
            if _is_torch_tensor(self.value):
                self.value.fill_(scalar)
                self._pending_initial = None
                return
            if _is_numpy_array(self.value):
                self.value.fill(scalar)
                self._pending_initial = None
                return
            if isinstance(self.value, list):
                self.value = [scalar] * len(self.value)
                self._pending_initial = None
                return
            self.value = None
            self._pending_initial = scalar
            return
        self._pending_initial = None
        self.value = _copy_state(initial)
        self._scratch = None

    def _allocate_from(self, velocity, scalar: float):
        if _is_bool_value(velocity):
            raise TypeError("velocity cannot be bool")
        if isinstance(velocity, (list, tuple)):
            values = _to_float_list(velocity)
            return [scalar] * len(values)
        if _is_torch_tensor(velocity):
            state = velocity.clone() if velocity.is_floating_point() else velocity * 0.0
            state.fill_(scalar)
            return state
        if _is_numpy_array(velocity):
            state = velocity.copy() if getattr(velocity.dtype, "kind", None) == "f" else velocity.astype(float, copy=True)
            state.fill(scalar)
            return state
        if _is_real_number(velocity):
            return float(scalar)
        raise TypeError(
            f"unsupported velocity type {type(velocity).__name__}; "
            "expected real scalar, 1-D list/tuple, NumPy ndarray, or Torch Tensor"
        )

    def _check_shape(self, velocity) -> None:
        if _is_bool_value(velocity):
            raise TypeError("velocity cannot be bool")
        if not _is_supported_velocity(velocity):
            raise TypeError(
                f"unsupported velocity type {type(velocity).__name__}; "
                "expected real scalar, 1-D list/tuple, NumPy ndarray, or Torch Tensor"
            )
        if self.value is None:
            return
        if isinstance(self.value, list):
            if not isinstance(velocity, (list, tuple)):
                raise TypeError("filter state was initialized from a sequence; expected list or tuple velocity")
            if len(velocity) != len(self.value):
                raise ValueError(f"velocity length {len(velocity)} does not match filter state length {len(self.value)}")
            return
        if isinstance(velocity, (list, tuple)):
            raise TypeError("filter state was initialized from an array/scalar; unexpected sequence velocity")
        if _is_torch_tensor(self.value):
            if not _is_torch_tensor(velocity):
                raise TypeError(f"filter state is a Torch Tensor; got {type(velocity).__name__}")
            if velocity.shape != self.value.shape:
                raise ValueError(f"velocity shape {velocity.shape} does not match filter state shape {self.value.shape}")
            state_device = getattr(self.value, "device", None)
            vel_device = getattr(velocity, "device", None)
            if vel_device != state_device:
                raise ValueError(f"velocity device {vel_device} does not match filter state device {state_device}")
            return
        if _is_numpy_array(self.value):
            if not _is_numpy_array(velocity):
                raise TypeError(f"filter state is a NumPy ndarray; got {type(velocity).__name__}")
            if velocity.shape != self.value.shape:
                raise ValueError(f"velocity shape {velocity.shape} does not match filter state shape {self.value.shape}")
            return
        if not _is_real_number(velocity):
            raise TypeError("filter state was initialized from a scalar; expected real scalar velocity")

    def peek(self, velocity):
        if _is_bool_value(velocity):
            raise TypeError("velocity cannot be bool")
        self._check_shape(velocity)
        if isinstance(velocity, (list, tuple)):
            values = _to_float_list(velocity)
            if self.value is None:
                if self._pending_initial is None:
                    return values
                init = self._pending_initial
                return [init + self.alpha * (v - init) for v in values]
            return [prev + self.alpha * (v - prev) for prev, v in zip(self.value, values, strict=True)]
        if self.value is None:
            if self._pending_initial is None:
                return _copy_state(velocity)
            init = self._pending_initial
            if _is_real_number(velocity):
                return init + self.alpha * (float(velocity) - init)
            return init + self.alpha * (velocity - init)
        if _is_real_number(velocity):
            return self.value + self.alpha * (float(velocity) - self.value)
        return self.value + self.alpha * (velocity - self.value)

    def update(self, velocity):
        """Advance filter state by one `dt` sample and return `self.value` (mutated in place for arrays/tensors)."""
        if _is_bool_value(velocity):
            raise TypeError("velocity cannot be bool")
        self._check_shape(velocity)
        if isinstance(velocity, (list, tuple)):
            self.value = self.peek(velocity)
            self._pending_initial = None
            self._scratch = None
            return self.value
        if self.value is None:
            if self._pending_initial is None:
                self.value = _copy_state(velocity)
                return self.value
            self.value = self._allocate_from(velocity, self._pending_initial)
            self._pending_initial = None
        if _is_torch_tensor(self.value):
            self.value.mul_(1.0 - self.alpha).add_(velocity, alpha=self.alpha)
            return self.value
        if _is_numpy_array(self.value):
            if (
                self._scratch is None
                or self._scratch.shape != self.value.shape
                or self._scratch.dtype != self.value.dtype
            ):
                self._scratch = self.value.copy()
            self._scratch[...] = velocity
            self._scratch *= self.alpha
            self.value *= 1.0 - self.alpha
            self.value += self._scratch
            return self.value
        self.value = self.value + self.alpha * (float(velocity) - self.value)
        return self.value
