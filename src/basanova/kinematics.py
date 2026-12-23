"""3D spacecraft attitude pointing, ground-target tracking, and smooth rest-to-rest SLERP.

Frame and attitude conventions (matching Basilisk ``RigidBodyKinematics``):
  - ``_B``: spacecraft body frame; ``_N``: Earth-centered inertial frame (Sun along ``+X``).
  - ``dcm_BN``: passive inertial-to-body direction cosine matrix (``v_B = dcm_BN @ v_N``).
  - Quaternions are scalar-first unit vectors ``[b0, b1, b2, b3]`` with ``b0 >= 0``.
  - ``sigma_BN``: short-rotation Modified Rodrigues Parameters ``q[1:4] / (1 + q[0])`` (``|sigma| <= 1``).
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

_AXIS_Z = np.array([0.0, 0.0, 1.0], dtype=float)
_AXIS_Y = np.array([0.0, 1.0, 0.0], dtype=float)
_AXIS_X = np.array([1.0, 0.0, 0.0], dtype=float)


def _cross3(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az = float(a[0]), float(a[1]), float(a[2])
    bx, by, bz = float(b[0]), float(b[1]), float(b[2])
    return np.array(
        (ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx),
        dtype=float,
    )


def normalize(vec: np.ndarray | list[float] | tuple[float, ...]) -> np.ndarray:
    """Return unit vector along ``vec``, raising ValueError on near-zero inputs."""
    arr = np.asarray(vec, dtype=float)
    if arr.ndim == 1 and arr.shape[0] == 3:
        x, y, z = float(arr[0]), float(arr[1]), float(arr[2])
        nrm = math.sqrt(x * x + y * y + z * z)
        if nrm < 1e-12:
            raise ValueError("Cannot normalize near-zero vector")
        inv = 1.0 / nrm
        return np.array((x * inv, y * inv, z * inv), dtype=float)
    nrm = float(np.linalg.norm(arr))
    if nrm < 1e-12:
        raise ValueError("Cannot normalize near-zero vector")
    return arr / nrm


def fallback_orthogonal(u: np.ndarray) -> np.ndarray:
    """Return a deterministic unit vector not collinear with unit vector u."""
    if abs(float(u[2])) < 0.9:
        return _AXIS_Z.copy()
    if abs(float(u[1])) < 0.9:
        return _AXIS_Y.copy()
    if abs(float(u[0])) < 0.9:
        return _AXIS_X.copy()
    return _AXIS_Y.copy()


def _frame_basis(e1: np.ndarray, cross_vec: np.ndarray) -> np.ndarray:
    e3 = normalize(cross_vec)
    e2 = normalize(_cross3(e3, e1))
    return np.array(
        (
            (float(e1[0]), float(e2[0]), float(e3[0])),
            (float(e1[1]), float(e2[1]), float(e3[1])),
            (float(e1[2]), float(e2[2]), float(e3[2])),
        ),
        dtype=float,
    )


def triad_dcm_BN(
    primary_B: np.ndarray,
    primary_N: np.ndarray,
    secondary_B: np.ndarray,
    secondary_N: np.ndarray,
) -> np.ndarray:
    """Compute proper orthogonal DCM [BN] aligning primary_B with primary_N,
    and rolling around primary so secondary_B is maximally aligned with secondary_N.

    Satisfies: primary_B = [BN] @ primary_N.
    """
    e1_B = normalize(primary_B)
    e1_N = normalize(primary_N)

    cross_B = _cross3(e1_B, normalize(secondary_B))
    cross_N = _cross3(e1_N, normalize(secondary_N))

    norm_B = math.sqrt(float(cross_B[0]) ** 2 + float(cross_B[1]) ** 2 + float(cross_B[2]) ** 2)
    norm_N = math.sqrt(float(cross_N[0]) ** 2 + float(cross_N[1]) ** 2 + float(cross_N[2]) ** 2)
    if norm_B < 1e-7 or norm_N < 1e-7:
        # Secondary vector is collinear with primary in either frame; use deterministic roll reference
        cross_B = _cross3(e1_B, fallback_orthogonal(e1_B))
        cross_N = _cross3(e1_N, fallback_orthogonal(e1_N))

    return _frame_basis(e1_B, cross_B) @ _frame_basis(e1_N, cross_N).T


@lru_cache(maxsize=64)
def _off_sun_dcm_cached(
    panel_key: tuple[float, float, float],
    sun_key: tuple[float, float, float],
    tilt_rad: float,
) -> np.ndarray:
    panel_B = np.array(panel_key, dtype=float)
    s_N = normalize(np.array(sun_key, dtype=float))
    raw_perp = _cross3(_AXIS_Z, s_N)
    raw_norm = math.sqrt(float(raw_perp[0]) ** 2 + float(raw_perp[1]) ** 2 + float(raw_perp[2]) ** 2)
    perp_N = fallback_orthogonal(s_N) if raw_norm < 1e-7 else normalize(raw_perp)
    target_panel_N = math.cos(tilt_rad) * s_N + math.sin(tilt_rad) * perp_N
    return triad_dcm_BN(
        primary_B=panel_B,
        primary_N=target_panel_N,
        secondary_B=fallback_orthogonal(normalize(panel_B)),
        secondary_N=_AXIS_Z,
    )


def off_sun_dcm_BN(
    panel_normal_B: np.ndarray,
    sun_hat_N: np.ndarray,
    tilt_rad: float,
) -> np.ndarray:
    """Compute DCM [BN] where panel_normal_B is tilted away from sun_hat_N by tilt_rad."""
    panel_key = (float(panel_normal_B[0]), float(panel_normal_B[1]), float(panel_normal_B[2]))
    sun_key = (float(sun_hat_N[0]), float(sun_hat_N[1]), float(sun_hat_N[2]))
    return _off_sun_dcm_cached(panel_key, sun_key, float(tilt_rad)).copy()


def slerp_quat(q0: np.ndarray, q1: np.ndarray, u: float) -> np.ndarray:
    """Spherical linear interpolation between scalar-first unit quaternions q0 and q1."""
    q_start = normalize(q0)
    q_end = normalize(q1)
    dot = float(np.dot(q_start, q_end))
    if dot < 0.0:
        q_end = -q_end
        dot = -dot

    u_clamped = max(0.0, min(1.0, float(u)))
    if dot > 0.9995:
        return normalize((1.0 - u_clamped) * q_start + u_clamped * q_end)

    theta_0 = math.acos(min(1.0, dot))
    sin_theta_0 = math.sin(theta_0)
    theta = theta_0 * u_clamped
    s0 = math.cos(theta) - dot * math.sin(theta) / sin_theta_0
    s1 = math.sin(theta) / sin_theta_0
    return normalize(s0 * q_start + s1 * q_end)


def smoothstep(u: float) -> float:
    """Rest-to-rest cubic S-curve interpolation parameter in [0, 1]."""
    x = max(0.0, min(1.0, float(u)))
    return x * x * (3.0 - 2.0 * x)


def dcm_to_quat(dcm_BN: np.ndarray) -> np.ndarray:
    """Convert passive DCM [BN] into a scalar-first unit quaternion ``[b0, b1, b2, b3]`` with ``b0 >= 0``."""
    # Sheppard's method: pick the largest squared component to avoid dividing by ~0 near 180° rotations.
    tr = float(dcm_BN[0, 0] + dcm_BN[1, 1] + dcm_BN[2, 2])
    b2_sq = (
        0.25 * (1.0 + tr),
        0.25 * (1.0 + 2.0 * float(dcm_BN[0, 0]) - tr),
        0.25 * (1.0 + 2.0 * float(dcm_BN[1, 1]) - tr),
        0.25 * (1.0 + 2.0 * float(dcm_BN[2, 2]) - tr),
    )
    k = max(range(4), key=lambda idx: b2_sq[idx])
    denom = 4.0 * math.sqrt(max(0.0, b2_sq[k]))
    if k == 0:
        b0 = denom * 0.25
        b1 = float(dcm_BN[1, 2] - dcm_BN[2, 1]) / denom
        b2 = float(dcm_BN[2, 0] - dcm_BN[0, 2]) / denom
        b3 = float(dcm_BN[0, 1] - dcm_BN[1, 0]) / denom
    elif k == 1:
        b1 = denom * 0.25
        b0 = float(dcm_BN[1, 2] - dcm_BN[2, 1]) / denom
        b2 = float(dcm_BN[0, 1] + dcm_BN[1, 0]) / denom
        b3 = float(dcm_BN[2, 0] + dcm_BN[0, 2]) / denom
    elif k == 2:
        b2 = denom * 0.25
        b0 = float(dcm_BN[2, 0] - dcm_BN[0, 2]) / denom
        b1 = float(dcm_BN[0, 1] + dcm_BN[1, 0]) / denom
        b3 = float(dcm_BN[1, 2] + dcm_BN[2, 1]) / denom
    else:
        b3 = denom * 0.25
        b0 = float(dcm_BN[0, 1] - dcm_BN[1, 0]) / denom
        b1 = float(dcm_BN[2, 0] + dcm_BN[0, 2]) / denom
        b2 = float(dcm_BN[1, 2] + dcm_BN[2, 1]) / denom

    quat = normalize(np.array([b0, b1, b2, b3], dtype=float))
    return -quat if quat[0] < 0.0 else quat


def quat_to_mrp(quat: np.ndarray) -> np.ndarray:
    """Convert scalar-first unit quaternion into the short-rotation MRP vector ``|sigma| <= 1``."""
    q = -quat if float(quat[0]) < 0.0 else quat
    return np.asarray(q[1:4] / (1.0 + float(q[0])), dtype=float)


def mrp_to_dcm(mrp: np.ndarray) -> np.ndarray:
    """Convert Modified Rodrigues Parameter vector into passive inertial-to-body DCM [BN]."""
    s1, s2, s3 = float(mrp[0]), float(mrp[1]), float(mrp[2])
    s_sq = s1 * s1 + s2 * s2 + s3 * s3
    skew = np.array(
        (
            (0.0, -s3, s2),
            (s3, 0.0, -s1),
            (-s2, s1, 0.0),
        ),
        dtype=float,
    )
    denom = (1.0 + s_sq) ** 2
    return np.eye(3, dtype=float) + (8.0 * (skew @ skew) - 4.0 * (1.0 - s_sq) * skew) / denom


def dcm_to_mrp(dcm_BN: np.ndarray) -> list[float]:
    """Convert inertial-to-body DCM [BN] into a 3-element Modified Rodrigues Parameter list."""
    mrp = quat_to_mrp(dcm_to_quat(dcm_BN))
    return [float(mrp[0]), float(mrp[1]), float(mrp[2])]


def slerp_quat_to_mrp(q_from: np.ndarray, q_to: np.ndarray, fraction: float) -> tuple[list[float], np.ndarray]:
    """Smoothstep SLERP between two unit quaternions, returning ``(mrp_list, dcm_interp)``."""
    mrp = quat_to_mrp(slerp_quat(q_from, q_to, smoothstep(fraction)))
    return [float(mrp[0]), float(mrp[1]), float(mrp[2])], mrp_to_dcm(mrp)


def slerp_dcm_to_mrp(dcm_from: np.ndarray, dcm_to: np.ndarray, fraction: float) -> tuple[list[float], np.ndarray]:
    """Smoothstep SLERP between two DCMs, returning ``(mrp_list, dcm_interp)``."""
    return slerp_quat_to_mrp(dcm_to_quat(dcm_from), dcm_to_quat(dcm_to), fraction)


def circular_position_N(
    r_orbit_m: float,
    inclination_rad: float,
    true_anomaly_rad: float,
    raan_rad: float = 0.0,
) -> np.ndarray:
    """Analytical circular orbit position vector in inertial frame N (argp=0)."""
    cos_f = math.cos(true_anomaly_rad)
    sin_f = math.sin(true_anomaly_rad)
    cos_i = math.cos(inclination_rad)
    sin_i = math.sin(inclination_rad)
    cos_raan = math.cos(raan_rad)
    sin_raan = math.sin(raan_rad)
    return np.array(
        [
            r_orbit_m * (cos_raan * cos_f - sin_raan * sin_f * cos_i),
            r_orbit_m * (sin_raan * cos_f + cos_raan * sin_f * cos_i),
            r_orbit_m * (sin_f * sin_i),
        ],
        dtype=float,
    )


def ground_point_N(earth_radius_m: float, lon_rad: float, lat_rad: float = 0.0) -> np.ndarray:
    """Return surface position vector on a spherical Earth in inertial frame N."""
    cos_lat = math.cos(lat_rad)
    return np.array(
        [
            earth_radius_m * cos_lat * math.cos(lon_rad),
            earth_radius_m * cos_lat * math.sin(lon_rad),
            earth_radius_m * math.sin(lat_rad),
        ],
        dtype=float,
    )
