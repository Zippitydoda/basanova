"""3D spacecraft attitude pointing, ground-target tracking, and smooth rest-to-rest SLERP."""

from __future__ import annotations

import math

import numpy as np
from Basilisk.utilities import RigidBodyKinematics as rbk


def normalize(vec: np.ndarray | list[float] | tuple[float, ...]) -> np.ndarray:
    """Return unit vector along ``vec``, raising ValueError on near-zero inputs."""
    arr = np.asarray(vec, dtype=float)
    nrm = float(np.linalg.norm(arr))
    if nrm < 1e-12:
        raise ValueError("Cannot normalize near-zero vector")
    return arr / nrm


def fallback_orthogonal(u: np.ndarray) -> np.ndarray:
    """Return a deterministic unit vector not collinear with unit vector u."""
    candidates = [
        np.array([0.0, 0.0, 1.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
    ]
    for cand in candidates:
        if abs(float(np.dot(u, cand))) < 0.9:
            return cand
    return np.array([0.0, 1.0, 0.0])


def _frame_basis(e1: np.ndarray, cross_vec: np.ndarray) -> np.ndarray:
    e3 = normalize(cross_vec)
    e2 = normalize(np.cross(e3, e1))
    return np.column_stack((e1, e2, e3))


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

    cross_B = np.cross(e1_B, normalize(secondary_B))
    cross_N = np.cross(e1_N, normalize(secondary_N))

    if np.linalg.norm(cross_B) < 1e-7 or np.linalg.norm(cross_N) < 1e-7:
        # Secondary vector is collinear with primary in either frame; use deterministic roll reference
        cross_B = np.cross(e1_B, fallback_orthogonal(e1_B))
        cross_N = np.cross(e1_N, fallback_orthogonal(e1_N))

    return _frame_basis(e1_B, cross_B) @ _frame_basis(e1_N, cross_N).T


def off_sun_dcm_BN(
    panel_normal_B: np.ndarray,
    sun_hat_N: np.ndarray,
    tilt_rad: float,
) -> np.ndarray:
    """Compute DCM [BN] where panel_normal_B is tilted away from sun_hat_N by tilt_rad."""
    s_N = normalize(sun_hat_N)
    raw_perp = np.cross(np.array([0.0, 0.0, 1.0]), s_N)
    perp_N = fallback_orthogonal(s_N) if np.linalg.norm(raw_perp) < 1e-7 else normalize(raw_perp)
    target_panel_N = math.cos(tilt_rad) * s_N + math.sin(tilt_rad) * perp_N
    return triad_dcm_BN(
        primary_B=panel_normal_B,
        primary_N=target_panel_N,
        secondary_B=fallback_orthogonal(normalize(panel_normal_B)),
        secondary_N=np.array([0.0, 0.0, 1.0]),
    )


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


def dcm_to_mrp(dcm_BN: np.ndarray) -> list[float]:
    """Convert inertial-to-body DCM [BN] into a 3-element Modified Rodrigues Parameter list."""
    mrp = rbk.C2MRP(dcm_BN)
    return [float(mrp[0]), float(mrp[1]), float(mrp[2])]


def slerp_dcm_to_mrp(dcm_from: np.ndarray, dcm_to: np.ndarray, fraction: float) -> tuple[list[float], np.ndarray]:
    """Smoothstep SLERP between two DCMs, returning ``(mrp_list, dcm_interp)``."""
    q_interp = slerp_quat(rbk.C2EP(dcm_from), rbk.C2EP(dcm_to), smoothstep(fraction))
    mrp = rbk.EP2MRP(q_interp)
    return [float(mrp[0]), float(mrp[1]), float(mrp[2])], rbk.MRP2C(mrp)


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
