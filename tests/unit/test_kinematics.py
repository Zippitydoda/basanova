"""Unit tests for 3D attitude pointing, TRIAD optimal roll, SLERP, and ground geometry."""

from __future__ import annotations

import math

import numpy as np
import pytest
from Basilisk.utilities import RigidBodyKinematics as rbk

from basanova.kinematics import (
    dcm_to_mrp,
    dcm_to_quat,
    fallback_orthogonal,
    ground_point_N,
    mrp_to_dcm,
    normalize,
    off_sun_dcm_BN,
    quat_to_mrp,
    slerp_dcm_to_mrp,
    slerp_quat,
    smoothstep,
    triad_dcm_BN,
)


def test_off_sun_dcm_collinear_z_sun_proper_rotation_and_cache_isolation() -> None:
    """Verify off_sun_dcm_BN yields proper SO(3) rotations (det=+1), exact tilts, and defensive copies.

    Exercises +/-Z Sun vectors collinear with the internal Z cross reference, multiple tilt angles,
    a non-Z panel normal, and confirms mutating a returned array cannot corrupt the LRU cache.
    """
    panel_B = np.array([0.0, 0.0, 1.0])
    for sz in (1.0, -1.0):
        sun_N = np.array([0.0, 0.0, sz])
        for tilt_deg in (0.0, 30.0, 90.0, 150.0, 180.0):
            dcm = off_sun_dcm_BN(panel_B, sun_N, math.radians(tilt_deg))
            # Returned DCM must be a proper rotation matrix in SO(3): orthonormal AND det == +1 (no reflection)
            assert np.allclose(dcm @ dcm.T, np.eye(3), atol=1e-9)
            assert abs(float(np.linalg.det(dcm)) - 1.0) < 1e-9
            panel_N = dcm.T @ panel_B
            assert abs(float(np.dot(panel_N, sun_N)) - math.cos(math.radians(tilt_deg))) < 1e-6

    # Verify non-Z body panel normal and confirm caller mutation cannot poison the internal cache
    tilted_panel_B = normalize(np.array([1.0, 0.0, 1.0]))
    sun_x = np.array([1.0, 0.0, 0.0])
    first = off_sun_dcm_BN(tilted_panel_B, sun_x, math.radians(45.0))
    snapshot = first.copy()
    first[:] = 999.0  # Attempt to corrupt cached entry in place
    second = off_sun_dcm_BN(tilted_panel_B, sun_x, math.radians(45.0))
    assert np.allclose(second, snapshot, atol=1e-12)
    assert abs(float(np.linalg.det(second)) - 1.0) < 1e-9


def test_triad_boresight_alignment_optimal_sun_roll_and_collinear_fallback() -> None:
    """Verify TRIAD aligns primary boresight, maximizes sunward roll, and handles collinear singularities."""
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

    # Degenerate collinear case (e.g., subsolar noon/midnight where target_N == +/-sun_N):
    # TRIAD must fall back cleanly to a proper rotation still aligning primary_B to primary_N.
    for sign in (1.0, -1.0):
        dcm_col = triad_dcm_BN(
            primary_B=camera_B,
            primary_N=sign * sun_N,
            secondary_B=panel_B,
            secondary_N=sun_N,
        )
        assert np.allclose(dcm_col @ dcm_col.T, np.eye(3), atol=1e-9)
        assert abs(float(np.linalg.det(dcm_col)) - 1.0) < 1e-9
        assert np.allclose(dcm_col.T @ camera_B, sign * sun_N, atol=1e-9)


def test_slerp_dcm_to_mrp_smoothstep_and_mrp_consistency() -> None:
    """Verify smoothstep SLERP follows the cubic S-curve and returns MRPs consistent with each DCM."""
    panel_B = np.array([0.0, 0.0, 1.0])
    sun_N = np.array([1.0, 0.0, 0.0])
    dcm_start = off_sun_dcm_BN(panel_B, sun_N, 0.0)
    dcm_end = off_sun_dcm_BN(panel_B, sun_N, math.radians(120.0))

    # Sample smoothstep curve across [0, 1] and verify BOTH returned MRP and exact cubic S-curve angles
    angles_from_start: list[float] = []
    for u in (0.0, 0.25, 0.5, 0.75, 1.0):
        mrp_u, dcm_u = slerp_dcm_to_mrp(dcm_start, dcm_end, u)
        assert np.allclose(dcm_u @ dcm_u.T, np.eye(3), atol=1e-9)
        assert abs(float(np.linalg.det(dcm_u)) - 1.0) < 1e-9
        # Returned MRP must reconstruct the exact interpolated DCM (catches discarded/corrupted MRP bugs)
        assert np.allclose(rbk.MRP2C(mrp_u), dcm_u, atol=1e-9)
        rel = dcm_u @ dcm_start.T
        cos_ang = max(-1.0, min(1.0, 0.5 * (float(np.trace(rel)) - 1.0)))
        angle_deg = math.degrees(math.acos(cos_ang))
        angles_from_start.append(angle_deg)
        # Independent closed-form cubic smoothstep oracle: 120 * (3u^2 - 2u^3), NOT calling smoothstep(u)
        # so a broken smoothstep implementation (e.g. linear ramp) cannot hide behind a mirrored oracle.
        expected_cubic_deg = 120.0 * (u * u * (3.0 - 2.0 * u))
        assert abs(angle_deg - expected_cubic_deg) < 1e-4
        assert abs(smoothstep(u) - (u * u * (3.0 - 2.0 * u))) < 1e-12

    # Strictly increasing rotation angle guards against quaternion double-cover sign flips
    assert all(angles_from_start[i] < angles_from_start[i + 1] for i in range(len(angles_from_start) - 1))


def test_slerp_endpoint_clamping_and_quat_edge_branches() -> None:
    """Verify out-of-range u clamping, near-identity linear fallback (dot > 0.9995), and antipodal sign flip."""
    dcm_start = off_sun_dcm_BN(np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), 0.0)
    dcm_end = off_sun_dcm_BN(np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), math.radians(120.0))

    # Out-of-bounds u must clamp cleanly to endpoints
    mrp_under, dcm_under = slerp_dcm_to_mrp(dcm_start, dcm_end, -0.5)
    mrp_over, dcm_over = slerp_dcm_to_mrp(dcm_start, dcm_end, 1.5)
    assert np.allclose(dcm_under, dcm_start, atol=1e-9)
    assert np.allclose(dcm_over, dcm_end, atol=1e-9)
    assert np.allclose(rbk.MRP2C(mrp_under), dcm_start, atol=1e-9)
    assert np.allclose(rbk.MRP2C(mrp_over), dcm_end, atol=1e-9)

    # Near-identity slerp_quat (dot > 0.9995 linear fallback) and antipodal sign-flip (dot < 0)
    q_id = np.array([1.0, 0.0, 0.0, 0.0])
    q_tiny = normalize(np.array([1.0, 1e-4, 0.0, 0.0]))
    q_mid_tiny = slerp_quat(q_id, q_tiny, 0.5)
    assert abs(float(np.linalg.norm(q_mid_tiny)) - 1.0) < 1e-12
    assert q_mid_tiny[1] == pytest.approx(0.5 * q_tiny[1], rel=1e-3)

    # Shortest-path sign flip ensures antipodal -q_tiny yields the exact same midpoint as +q_tiny
    q_mid_neg = slerp_quat(q_id, -q_tiny, 0.5)
    assert np.allclose(q_mid_neg, q_mid_tiny, atol=1e-9)


def test_normalize_fallback_orthogonal_dcm_to_mrp_and_ground_point() -> None:
    """Verify normalize guards, orthogonal fallback selection, dcm_to_mrp, and spherical ground points."""
    # normalize handles both 3D fast path and arbitrary-length arrays, rejecting near-zero inputs
    assert np.allclose(normalize([3.0, 4.0, 0.0]), [0.6, 0.8, 0.0])
    assert np.allclose(normalize(np.array([3.0, 0.0, 0.0, 4.0])), [0.6, 0.0, 0.0, 0.8])
    with pytest.raises(ValueError, match="near-zero"):
        normalize([0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="near-zero"):
        normalize(np.zeros(4))

    # fallback_orthogonal must always return a unit vector not collinear with the input axis
    for axis in (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])):
        ortho = fallback_orthogonal(axis)
        assert abs(float(np.linalg.norm(ortho)) - 1.0) < 1e-12
        assert abs(float(np.dot(ortho, axis))) < 0.95

    # dcm_to_mrp round-trips through Basilisk MRP2C
    dcm = off_sun_dcm_BN(np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), math.radians(37.0))
    mrp = dcm_to_mrp(dcm)
    assert len(mrp) == 3
    assert np.allclose(rbk.MRP2C(mrp), dcm, atol=1e-9)

    # ground_point_N must place cardinal lat/lon coordinates accurately on the Earth sphere
    req_m = 6_378_136.6
    assert np.allclose(ground_point_N(req_m, 0.0, 0.0), [req_m, 0.0, 0.0], atol=1e-6)
    assert np.allclose(ground_point_N(req_m, 0.5 * math.pi, 0.0), [0.0, req_m, 0.0], atol=1e-6)
    assert np.allclose(ground_point_N(req_m, 0.0, 0.5 * math.pi), [0.0, 0.0, req_m], atol=1e-6)
    pt_mid = ground_point_N(req_m, math.radians(30.0), math.radians(-45.0))
    assert abs(float(np.linalg.norm(pt_mid)) - req_m) < 1e-6
    assert pt_mid[2] < 0.0


def test_pure_numpy_conversions_match_basilisk_rbk() -> None:
    """Cross-check pure-NumPy DCM/quaternion/MRP conversions against Basilisk RigidBodyKinematics (<1e-12)."""
    rng = np.random.default_rng(42)
    test_dcms: list[np.ndarray] = [
        np.eye(3, dtype=float),
        off_sun_dcm_BN(np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), math.radians(90.0)),
        off_sun_dcm_BN(np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), math.radians(180.0)),
        off_sun_dcm_BN(np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]), math.radians(180.0)),
    ]
    for _ in range(25):
        axis = normalize(rng.normal(size=3))
        angle = float(rng.uniform(0.0, math.pi))
        q = np.array([math.cos(0.5 * angle), *(math.sin(0.5 * angle) * axis)], dtype=float)
        test_dcms.append(rbk.EP2C(q))

    for dcm in test_dcms:
        q_np = dcm_to_quat(dcm)
        mrp_np = quat_to_mrp(q_np)
        assert np.allclose(mrp_to_dcm(mrp_np), dcm, atol=1e-12)
        assert np.allclose(rbk.MRP2C(mrp_np), dcm, atol=1e-12)
        assert float(np.linalg.norm(mrp_np)) <= 1.0 + 1e-12

        # Short-rotation MRP away from exact 180 deg matches C2MRP directly; at 180 deg shadow sets share the DCM
        mrp_bsk = rbk.C2MRP(dcm)
        if np.linalg.norm(np.array(mrp_np) - np.array(mrp_bsk)) < 1e-6:
            assert np.allclose(mrp_np, mrp_bsk, atol=1e-12)
        assert np.allclose(rbk.MRP2C(dcm_to_mrp(dcm)), dcm, atol=1e-12)
