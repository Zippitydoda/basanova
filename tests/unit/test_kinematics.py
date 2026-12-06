"""Unit tests for 3D attitude pointing, TRIAD optimal roll, and quaternion SLERP."""

from __future__ import annotations

import math

import numpy as np

from spacecraft_power.kinematics import (
    normalize,
    off_sun_dcm_BN,
    slerp_dcm_to_mrp,
    triad_dcm_BN,
)


def test_off_sun_dcm_collinear_z_sun_does_not_crash() -> None:
    """Verify off_sun_dcm_BN handles +/-Z Sun directions collinear with the default cross reference."""
    panel_B = np.array([0.0, 0.0, 1.0])
    for sz in (1.0, -1.0):
        sun_N = np.array([0.0, 0.0, sz])
        dcm = off_sun_dcm_BN(panel_B, sun_N, math.radians(30.0))
        # Returned DCM must remain orthonormal and preserve the exact requested 30 deg tilt
        assert np.allclose(dcm @ dcm.T, np.eye(3), atol=1e-9)
        panel_N = dcm.T @ panel_B
        assert abs(float(np.dot(panel_N, sun_N)) - math.cos(math.radians(30.0))) < 1e-6


def test_triad_boresight_alignment_and_optimal_sun_roll() -> None:
    """Verify TRIAD aligns the primary boresight to target_N while maximizing solar panel cosine."""
    camera_B = np.array([1.0, 0.0, 0.0])
    panel_B = np.array([0.0, 0.0, 1.0])
    target_N = normalize(np.array([-0.5, 0.7, 0.5]))
    sun_N = np.array([1.0, 0.0, 0.0])

    dcm = triad_dcm_BN(
        primary_B=camera_B,
        primary_N=target_N,
        secondary_B=panel_B,
        secondary_N=sun_N,
    )
    # Must be a proper rotation matrix (orthonormal with determinant +1)
    assert np.allclose(dcm @ dcm.T, np.eye(3), atol=1e-9)
    assert abs(float(np.linalg.det(dcm)) - 1.0) < 1e-9

    # Camera boresight in inertial frame must match the target line-of-sight
    camera_N = dcm.T @ camera_B
    assert np.allclose(camera_N, target_N, atol=1e-9)

    # Sweep all roll angles around target_N to confirm TRIAD picked the maximum sunward roll
    panel_N = dcm.T @ panel_B
    best_dot = float(np.dot(panel_N, sun_N))
    ortho_1 = normalize(np.cross(target_N, panel_N))
    ortho_2 = normalize(np.cross(target_N, ortho_1))
    for phi in np.linspace(0.0, 2.0 * math.pi, 72):
        cand_panel_N = math.cos(phi) * ortho_1 + math.sin(phi) * ortho_2
        assert float(np.dot(cand_panel_N, sun_N)) <= best_dot + 1e-9


def test_slerp_dcm_to_mrp_monotonic_and_boundary_exact() -> None:
    """Verify smoothstep SLERP interpolates monotonically between attitudes with exact endpoints."""
    panel_B = np.array([0.0, 0.0, 1.0])
    sun_N = np.array([1.0, 0.0, 0.0])
    dcm_start = off_sun_dcm_BN(panel_B, sun_N, 0.0)
    dcm_end = off_sun_dcm_BN(panel_B, sun_N, math.radians(120.0))

    angles_from_start: list[float] = []
    for u in (0.0, 0.25, 0.5, 0.75, 1.0):
        _, dcm_u = slerp_dcm_to_mrp(dcm_start, dcm_end, u)
        assert np.allclose(dcm_u @ dcm_u.T, np.eye(3), atol=1e-9)
        rel = dcm_u @ dcm_start.T
        cos_ang = max(-1.0, min(1.0, 0.5 * (float(np.trace(rel)) - 1.0)))
        angles_from_start.append(math.degrees(math.acos(cos_ang)))

    assert angles_from_start[0] < 1e-6
    assert abs(angles_from_start[-1] - 120.0) < 1e-4
    # Strictly increasing rotation angle guards against quaternion double-cover sign flips
    assert all(angles_from_start[i] < angles_from_start[i + 1] for i in range(len(angles_from_start) - 1))
