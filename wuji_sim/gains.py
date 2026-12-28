# SPDX-License-Identifier: Apache-2.0
import math
from collections.abc import Sequence

from wuji_sim import sensors

# Stability upper bound for the integrated spring term kp*dt^2/I, not a precision guarantee.
GAIN_STABILITY_LIMIT = 4.0
GAIN_STABILITY_EVIDENCE = "kp*dt^2/I < 4"
VELOCITY_FEEDBACK_CUTOFF_HZ = sensors.VELOCITY_FILTER_CUTOFF_HZ
MAX_VELOCITY_COMPENSATION_DT_S = 0.002


class GainStabilityError(ValueError):
    pass


def validate_gains(
    joint_names: Sequence[str], kp: Sequence[float], kd: Sequence[float]
) -> tuple[list[float], list[float]]:
    expected = len(joint_names)
    kp = [float(value) for value in kp]
    kd = [float(value) for value in kd]
    if len(kp) != expected:
        raise ValueError(f"kp has {len(kp)} values; expected one per joint {joint_names}")
    if len(kd) != expected:
        raise ValueError(f"kd has {len(kd)} values; expected one per joint {joint_names}")
    if not all(math.isfinite(value) and value >= 0.0 for value in kp):
        raise ValueError("kp values must be finite and non-negative")
    if not all(math.isfinite(value) and value >= 0.0 for value in kd):
        raise ValueError("kd values must be finite and non-negative")
    return kp, kd


def stability(
    joint_names: Sequence[str],
    joint_inertia: Sequence[float],
    dt: float,
    kp: Sequence[float],
    kd: Sequence[float],
    *,
    criterion: str,
) -> dict:
    if not joint_names:
        raise ValueError("joint_names must be non-empty")
    kp, kd = validate_gains(joint_names, kp, kd)
    if not sensors._is_real_number(dt):
        raise TypeError("dt must be a real number")
    dt = float(dt)
    if not (math.isfinite(dt) and dt > 0.0):
        raise ValueError(f"dt must be finite and positive, got {dt}")
    joint_inertia = [float(value) for value in joint_inertia]
    if len(joint_inertia) != len(joint_names):
        raise ValueError(f"joint_inertia has {len(joint_inertia)} values; expected one per joint {joint_names}")
    if not all(math.isfinite(value) and value > 0.0 for value in joint_inertia):
        raise ValueError("joint_inertia values must be finite and positive")
    limit = GAIN_STABILITY_LIMIT
    ratios = [gain * dt * dt / inertia for gain, inertia in zip(kp, joint_inertia, strict=True)]
    unstable = [index for index, ratio in enumerate(ratios) if not (ratio < limit)]
    joints = {
        name: {"kp": gain_kp, "kd": gain_kd, "inertia": inertia, "ratio": ratio}
        for name, gain_kp, gain_kd, inertia, ratio in zip(joint_names, kp, kd, joint_inertia, ratios, strict=True)
    }
    worst_index = max(range(len(ratios)), key=ratios.__getitem__)
    if unstable:
        details = "; ".join(
            f"{joint_names[index]}: kp {kp[index]:g} N*m/rad, dt {dt:g} s, I {joint_inertia[index]:.4e} kg*m^2, "
            f"kp*dt^2/I {ratios[index]:.3f}"
            for index in unstable
        )
        raise GainStabilityError(
            f"gain stability bound violated: kp*dt^2/I >= {limit:g} for {details}; "
            "lower kp or the timestep"
        )
    return {
        "criterion": criterion,
        "evidence": GAIN_STABILITY_EVIDENCE,
        "limit": limit,
        "dt": dt,
        "units": {"kp": "N*m/rad", "kd": "N*m*s/rad", "inertia": "kg*m^2", "dt": "s", "ratio": "1"},
        "max_ratio": ratios[worst_index],
        "max_joint": joint_names[worst_index],
        "joints": joints,
    }


lowpass_alpha = sensors.lowpass_alpha


def _check_broadcast_to_velocity(desired, velocity) -> None:
    if sensors._is_real_number(desired):
        return
    if sensors._is_torch_tensor(desired):
        if not sensors._is_torch_tensor(velocity):
            raise TypeError(f"desired is a Torch Tensor, incompatible with velocity type {type(velocity).__name__}")
        des_device = getattr(desired, "device", None)
        vel_device = getattr(velocity, "device", None)
        if des_device != vel_device:
            raise ValueError(f"desired device {des_device} does not match velocity device {vel_device}")
    elif sensors._is_numpy_array(desired) and not (
        sensors._is_numpy_array(velocity) or sensors._is_real_number(velocity)
    ):
        raise TypeError(f"desired is a NumPy ndarray, incompatible with velocity type {type(velocity).__name__}")
    if hasattr(desired, "shape") and hasattr(velocity, "shape"):
        d_shape = tuple(desired.shape)
        v_shape = tuple(velocity.shape)
        if len(d_shape) > len(v_shape) or any(
            d not in (1, v) for d, v in zip(reversed(d_shape), reversed(v_shape))
        ):
            raise ValueError(f"desired shape {d_shape} is not broadcast-compatible with velocity shape {v_shape}")
        return
    if hasattr(desired, "shape") and sensors._is_real_number(velocity):
        if tuple(desired.shape) != ():
            raise ValueError(f"desired shape {tuple(desired.shape)} cannot broadcast to scalar velocity")


def mit_filtered_velocity_target(
    desired, velocity, vel_filter: sensors.JointVelocityFilter, *, dt: float
):
    """Compensated `qd_des` (`qd_des + (qd - vf)`) for `set_mit_command` so the actuator applies `kd * (qd_des - vf)`
    while keeping its implicit damping term. Requires `dt == vel_filter.dt` and `dt <= 0.002 s`.
    """
    if not isinstance(vel_filter, sensors.JointVelocityFilter):
        raise TypeError(f"vel_filter must be a JointVelocityFilter, got {type(vel_filter).__name__}")
    if not sensors._is_real_number(dt):
        raise TypeError("dt must be a real number")
    dt = float(dt)
    if not (math.isfinite(dt) and 0.0 < dt <= MAX_VELOCITY_COMPENSATION_DT_S):
        raise ValueError(
            f"filtered velocity target requires dt <= {MAX_VELOCITY_COMPENSATION_DT_S:g} s (got {dt:g} s)"
        )
    if not math.isclose(dt, vel_filter.dt, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError(f"dt ({dt:g} s) does not match vel_filter.dt ({vel_filter.dt:g} s)")
    if sensors._is_bool_value(desired):
        raise TypeError("desired velocity cannot be bool")
    if sensors._is_bool_value(velocity):
        raise TypeError("velocity cannot be bool")
    if not sensors._is_supported_velocity(desired):
        raise TypeError(
            f"unsupported desired velocity type {type(desired).__name__}; "
            "expected real scalar, 1-D list/tuple, NumPy ndarray, or Torch Tensor"
        )

    vel_filter._check_shape(velocity)

    if isinstance(velocity, (list, tuple)):
        vel_values = sensors._to_float_list(velocity)
        if isinstance(vel_filter.value, list) and len(vel_values) != len(vel_filter.value):
            raise ValueError(
                f"velocity length {len(vel_values)} does not match filter state length {len(vel_filter.value)}"
            )
        if sensors._is_real_number(desired):
            des_scalar = float(desired)
            filtered = vel_filter.update(vel_values)
            return [des_scalar + (v - float(f)) for v, f in zip(vel_values, filtered, strict=True)]
        if hasattr(desired, "shape") and tuple(desired.shape) == ():
            des_scalar = float(desired)
            filtered = vel_filter.update(vel_values)
            return [des_scalar + (v - float(f)) for v, f in zip(vel_values, filtered, strict=True)]
        des_values = sensors._to_float_list(desired)
        if len(des_values) != len(vel_values):
            raise ValueError(f"desired length {len(des_values)} does not match velocity length {len(vel_values)}")
        filtered = vel_filter.update(vel_values)
        return [d + (v - float(f)) for d, v, f in zip(des_values, vel_values, filtered, strict=True)]

    if isinstance(desired, (list, tuple)):
        des_values = sensors._to_float_list(desired)
        vel_shape = getattr(velocity, "shape", None)
        if vel_shape is None or len(vel_shape) != 1 or vel_shape[0] != len(des_values):
            raise ValueError(
                f"desired sequence length {len(des_values)} does not match 1-D velocity shape {vel_shape}"
            )
        filtered = vel_filter.update(velocity)
        return [d + (float(v) - float(f)) for d, v, f in zip(des_values, velocity, filtered, strict=True)]

    _check_broadcast_to_velocity(desired, velocity)
    filtered = vel_filter.update(velocity)
    return desired + (velocity - filtered)


class VelocityFeedback(sensors.JointVelocityFilter):
    """`JointVelocityFilter` with `target(desired, velocity)` for `dt <= 0.002 s` MIT velocity targets."""

    def target(self, desired, velocity):
        return mit_filtered_velocity_target(desired, velocity, self, dt=self.dt)
