"""Tests for Embryonic Pinched-Torus self-differentiating PRIME (`prime.anthropos.embryo`)."""

from __future__ import annotations

import math

import numpy as np

from prime.anthropos.embryo import (
    EmbryoConfig,
    EmbryonicPinchedTorus,
    run_embryo_morphogenesis_lab,
)
from prime.anthropos.geometry_lab import _fmv, icosahedral_12_ports


def test_embryo_starts_uniform_and_differentiates() -> None:
    em = EmbryonicPinchedTorus(EmbryoConfig(seed=101))
    assert em.morphology_metrics()["conductance_cv"] == 0.0

    proj = icosahedral_12_ports()
    for t in range(80):
        vec = np.array([0.6 * math.sin(0.15 * t), 0.6 * math.cos(0.15 * t), 0.3 * math.sin(0.08 * t)])
        em.step(_fmv(proj, vec), target_3d=vec, blackout=False, gate_verified=True)

    morph = em.morphology_metrics()
    assert morph["conductance_cv"] > 0.05


def test_reconnection_skew_zero_work_and_aligned_zero_shear() -> None:
    em = EmbryonicPinchedTorus(EmbryoConfig(seed=101))
    # Phase-aligned psi_+ == psi_- => shear J_i == 0
    aligned = np.ones(em.n_nodes, dtype=np.complex128) * (0.5 + 0.3j)
    shear_aligned, _ = em._compute_reconnection(aligned, aligned)
    assert float(np.max(np.abs(shear_aligned))) < 1e-8

    # Skew-symmetric reconnection work Re(conj(p+)*k*p- + conj(p-)*(-k)*p+) == 0
    p_p = np.exp(1j * np.linspace(0.0, 2.0, em.n_nodes))
    p_m = np.exp(-1j * np.linspace(0.0, 2.0, em.n_nodes))
    _, kappa = em._compute_reconnection(p_p, p_m)
    work = np.real(np.conj(p_p) * (kappa * p_m) + np.conj(p_m) * ((-kappa) * p_p))
    assert float(np.max(np.abs(work))) < 1e-12


def test_gate_false_freezes_morphogenesis_identically() -> None:
    em = EmbryonicPinchedTorus(EmbryoConfig(seed=202))
    proj = icosahedral_12_ports()
    for t in range(25):
        vec = np.array([0.5 * math.sin(0.2 * t), 0.5 * math.cos(0.2 * t), 0.1])
        em.step(_fmv(proj, vec), target_3d=vec, gate_verified=True)

    g_before = em.g_edges.copy()
    for t in range(25, 45):
        vec = np.array([0.7, -0.5, 0.3])
        em.step(_fmv(proj, vec), target_3d=vec, gate_verified=False)

    assert float(np.max(np.abs(em.g_edges - g_before))) == 0.0


def test_pinched_throat_persists_through_blackout_and_receipt_deterministic() -> None:
    em = EmbryonicPinchedTorus(EmbryoConfig(pinched=True, seed=101))
    proj = icosahedral_12_ports()
    for t in range(50):
        vec = np.array([0.6 * math.sin(0.15 * t), 0.6 * math.cos(0.15 * t), 0.25])
        em.step(_fmv(proj, vec), target_3d=vec, blackout=False, gate_verified=True)
    # 15 steps of total sensory blackout
    blk_info = None
    for _ in range(15):
        blk_info = em.step(np.zeros(12), blackout=True, gate_verified=True)
    assert blk_info is not None
    assert blk_info["throat_energy"] > blk_info["equator_energy"]

    r1 = run_embryo_morphogenesis_lab(None)
    r2 = run_embryo_morphogenesis_lab(None)
    assert r1["science_sha256"] == r2["science_sha256"]
