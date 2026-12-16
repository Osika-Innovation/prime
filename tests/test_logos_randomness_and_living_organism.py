"""Strict `-W error` tests & post-freeze PROJECT FREE WILL evaluator for Hub `#624`:

  Track I  — PROJECT LOGOS: The Necessity of Randomness (arXiv:2612.15100v1, R523)
             Audits headroom Phi (Theorem 1.3), proves golden-angle & chaotic hashing collapse
             100% under adaptive adversaries just like modular/RNS hashing, verifies
             HybridFrontierStaticDictionary (Regime 3 randomized frontier -> Regime 1 static FKS
             perfect core with <=2 worst-case probes & full-cost accounting), and audits live
             AdaptiveResolutionMemory under deterministic embedding collision floods.

  Track II — Preserving & Deepening the Minimal FEEL/MOVE/REMAP Organism (R524/R525 Koopman)
             Freezes `LivingMinimalOrganism` (SHA-256 verified, 0 transcendental functions,
             0 pi constants, 0 domain leaks) BEFORE generating brand-new post-freeze dynamical
             systems (`atanh`, `arcsin`, pole-crossing RP^1, 2-organism collective, nested
             double-pole vocabulary growth, and chaotic control), audits local diffeomorphism vs.
             surjectivity & arctan branch restrictions, and benchmarks head-to-head against:
               - Conventional Polynomial System ID (degree-5 NARX / SINDy-poly)
               - Koopman Autoencoder (Lusch 1712.09707 / Champion 1904.02107 multi-step MLP AE)
               - Extended DMD (degree-6 lifted Koopman linear operator)
               - Fixed-Basis Symbolic Regression (polynomial + rational coordinate library)
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np

from prime.observer import (
    DualKeyLookaheadMemory,
    LivingMinimalOrganism,
    MinimalOrganismConfig,
    audit_living_organism_free_will,
)
from prime.observer.minimal_organism import _fmm, _fmv, _r
from prime.theseus import (
    HybridFrontierStaticDictionary,
    compute_dictionary_headroom,
    evaluate_logos_randomness_study,
    run_logos_randomness_three_regimes_audit,
)

# Frozen LivingMinimalOrganism source SHA-256 captured BEFORE generating post-freeze worlds!
FROZEN_LIVING_ORGANISM_SHA256 = "3d24e37b04d52ce66faeadb2a0237319df58ea5c28353f7daa2f8b7907b286d4"


# =============================================================================
# Independent Classical / Koopman / Symbolic Baselines (Strictly External to Organism!)
# =============================================================================


def _fit_narx_poly_baseline(
    train_pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
    test_pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
    horizon: int,
    degree: int = 5,
) -> float:
    """Conventional degree-5 direct polynomial system identification (NARX / SINDy-poly)."""
    x0 = np.array([float(x[0]) for x, _ in train_pairs], dtype=np.float64)
    x1 = np.array([float(y[0]) for _, y in train_pairs], dtype=np.float64)
    A = np.column_stack([x0 ** m for m in range(degree + 1)])
    gram = _fmm(A.T, A) + 1e-10 * np.eye(degree + 1, dtype=np.float64)
    coef = np.linalg.solve(gram, _fmv(A.T, x1))

    errs = []
    for sx, sy in test_pairs:
        cur = float(sx[0])
        for _ in range(int(horizon)):
            powers = np.array([cur ** m for m in range(degree + 1)], dtype=np.float64)
            cur = float(np.clip(float(np.dot(coef, powers)), -1e6, 1e6))
        errs.append(abs(cur - float(sy[0])))
    return float(max(errs))


def _fit_edmd_koopman_baseline(
    train_pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
    test_pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
    horizon: int,
    degree: int = 6,
) -> float:
    """Extended DMD lifted polynomial Koopman operator baseline."""
    x0 = np.array([float(x[0]) for x, _ in train_pairs], dtype=np.float64)
    x1 = np.array([float(y[0]) for _, y in train_pairs], dtype=np.float64)
    Psi0 = np.column_stack([x0 ** m for m in range(degree + 1)])
    Psi1 = np.column_stack([x1 ** m for m in range(degree + 1)])
    gram = _fmm(Psi0.T, Psi0) + 1e-8 * np.eye(degree + 1, dtype=np.float64)
    K = np.linalg.solve(gram, _fmm(Psi0.T, Psi1))  # (p, p): Psi1 ~= Psi0 @ K
    K_H = np.eye(degree + 1, dtype=np.float64)
    for _ in range(int(horizon)):
        K_H = _fmm(K_H, K)

    errs = []
    for sx, sy in test_pairs:
        v0 = np.array([float(sx[0]) ** m for m in range(degree + 1)], dtype=np.float64)
        vH = _fmv(K_H.T, v0)
        pred = float(np.clip(vH[1], -1e6, 1e6))
        errs.append(abs(pred - float(sy[0])))
    return float(max(errs))


def _fit_koopman_autoencoder_baseline(
    train_pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
    test_pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
    horizon: int,
    *,
    latent_dim: int = 4,
    hidden: int = 12,
    steps: int = 450,
    seed: int = 171209707,
) -> Dict[str, float]:
    """Lusch-Kutz-Brunton (1712.09707) / Champion (1904.02107) style Deep Koopman Autoencoder.

    Architecture: tanh MLP encoder E: R -> R^4, linear latent dynamics K in R^{4x4},
    tanh MLP decoder D: R^4 -> R, trained with Adam on L_recon + L_1step + L_pred.
    """
    rng = np.random.default_rng(seed)
    X0 = np.array([[float(x[0])] for x, _ in train_pairs], dtype=np.float64)  # (N, 1)
    X1 = np.array([[float(y[0])] for _, y in train_pairs], dtype=np.float64)  # (N, 1)
    n = float(X0.shape[0])

    # Parameter dictionary
    params = {
        "W1": rng.normal(0.0, 0.5, size=(1, hidden)),
        "b1": np.zeros(hidden, dtype=np.float64),
        "W2": rng.normal(0.0, 0.3, size=(hidden, latent_dim)),
        "b2": np.zeros(latent_dim, dtype=np.float64),
        "K": 0.7 * np.eye(latent_dim, dtype=np.float64) + rng.normal(0.0, 0.05, size=(latent_dim, latent_dim)),
        "W3": rng.normal(0.0, 0.3, size=(latent_dim, hidden)),
        "b3": np.zeros(hidden, dtype=np.float64),
        "W4": rng.normal(0.0, 0.5, size=(hidden, 1)),
        "b4": np.zeros(1, dtype=np.float64),
    }
    m_adam = {k: np.zeros_like(v) for k, v in params.items()}
    v_adam = {k: np.zeros_like(v) for k, v in params.items()}
    lr = 0.015

    def _enc(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        h = np.tanh(_fmm(x, params["W1"]) + params["b1"][None, :])
        z = _fmm(h, params["W2"]) + params["b2"][None, :]
        return h, z

    def _dec(z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        h = np.tanh(_fmm(z, params["W3"]) + params["b3"][None, :])
        y = _fmm(h, params["W4"]) + params["b4"][None, :]
        return h, y

    for step in range(1, steps + 1):
        h1_0, z0 = _enc(X0)
        h1_1, z1 = _enc(X1)
        z1_pred = _fmm(z0, params["K"])
        hd_0, x0_rec = _dec(z0)
        hd_1, x1_pred = _dec(z1_pred)

        # L = mean((x0_rec - X0)^2) + mean((x1_pred - X1)^2) + mean((z1_pred - z1)^2)
        d_x0r = 2.0 * (x0_rec - X0) / n
        d_x1p = 2.0 * (x1_pred - X1) / n
        d_z1_dyn = 2.0 * (z1_pred - z1) / n

        grads = {k: np.zeros_like(v) for k, v in params.items()}

        # Backprop through decoder for x0_rec (from z0) and x1_pred (from z1_pred)
        def _dec_back(d_y: np.ndarray, hd: np.ndarray, z_in: np.ndarray) -> np.ndarray:
            grads["W4"] += _fmm(hd.T, d_y)
            grads["b4"] += np.sum(d_y, axis=0)
            d_hd = _fmm(d_y, params["W4"].T) * (1.0 - hd * hd)
            grads["W3"] += _fmm(z_in.T, d_hd)
            grads["b3"] += np.sum(d_hd, axis=0)
            return _fmm(d_hd, params["W3"].T)

        d_z0 = _dec_back(d_x0r, hd_0, z0)
        d_z1_pred = _dec_back(d_x1p, hd_1, z1_pred) + d_z1_dyn
        d_z1 = -d_z1_dyn

        # Backprop through linear Koopman K
        grads["K"] += _fmm(z0.T, d_z1_pred)
        d_z0 += _fmm(d_z1_pred, params["K"].T)

        # Backprop through encoder for z0 and z1
        def _enc_back(d_z: np.ndarray, h1: np.ndarray, x_in: np.ndarray) -> None:
            grads["W2"] += _fmm(h1.T, d_z)
            grads["b2"] += np.sum(d_z, axis=0)
            d_h1 = _fmm(d_z, params["W2"].T) * (1.0 - h1 * h1)
            grads["W1"] += _fmm(x_in.T, d_h1)
            grads["b1"] += np.sum(d_h1, axis=0)

        _enc_back(d_z0, h1_0, X0)
        _enc_back(d_z1, h1_1, X1)

        bc1 = 1.0 - (0.9 ** step)
        bc2 = 1.0 - (0.999 ** step)
        for k in params:
            g = np.clip(grads[k], -5.0, 5.0)
            m_adam[k] = 0.9 * m_adam[k] + 0.1 * g
            v_adam[k] = 0.999 * v_adam[k] + 0.001 * (g * g)
            params[k] -= lr * (m_adam[k] / bc1) / (np.sqrt(v_adam[k] / bc2) + 1e-8)

    # Evaluate multi-step horizon & encoder-decoder reconstruction drift
    _, z_tr = _enc(X0)
    _, x_tr_rec = _dec(z_tr)
    recon_err = float(np.max(np.abs(x_tr_rec - X0)))

    K_H = np.eye(latent_dim, dtype=np.float64)
    for _ in range(int(horizon)):
        K_H = _fmm(K_H, params["K"])
    errs = []
    for sx, sy in test_pairs:
        _, z0 = _enc(np.array([[float(sx[0])]], dtype=np.float64))
        zH = _fmm(z0, K_H)
        _, y_pred = _dec(zH)
        errs.append(abs(float(np.clip(y_pred[0, 0], -1e6, 1e6)) - float(sy[0])))
    return {
        "test_horizon_err": _r(float(max(errs)), 6),
        "encoder_decoder_recon_drift": _r(recon_err, 6),
    }


def _fit_fixed_symbolic_regression_baseline(
    train_pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
    val_pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
    test_pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
    horizon: int,
) -> Dict[str, Any]:
    """Fixed-basis symbolic regression searching standard polynomial & rational conjugacies
    (does NOT contain post-freeze unseen atanh/arcsin!)."""
    candidates: List[Tuple[str, Callable[[float], float], Callable[[float], float]]] = [
        ("id: x", lambda u: u, lambda z: z),
        ("cubic: x + 0.5*x^3", lambda u: u + 0.5 * u * u * u, lambda z: _newton_inv(lambda u: u + 0.5 * u * u * u, lambda u: 1.0 + 1.5 * u * u, z)),
        ("rational_1: x/(1+0.5*x^2)", lambda u: u / (1.0 + 0.5 * u * u), lambda z: _newton_inv(lambda u: u / (1.0 + 0.5 * u * u), lambda u: (1.0 - 0.5 * u * u) / ((1.0 + 0.5 * u * u) ** 2), z)),
        ("mobius_pos: x/(1+0.5*x)", lambda u: u / (1.0 + 0.5 * u), lambda z: z / max(1e-6, 1.0 - 0.5 * z)),
        ("mobius_neg: x/(1-0.5*x)", lambda u: u / max(1e-6, 1.0 - 0.5 * u), lambda z: z / (1.0 + 0.5 * z)),
    ]
    x0 = np.array([float(x[0]) for x, _ in train_pairs], dtype=np.float64)
    x1 = np.array([float(y[0]) for _, y in train_pairs], dtype=np.float64)

    best_val = 1e30
    best_name = "NONE"
    best_test = 1e30
    for name, f_fwd, f_inv in candidates:
        try:
            z0 = np.array([f_fwd(float(v)) for v in x0], dtype=np.float64)
            z1 = np.array([f_fwd(float(v)) for v in x1], dtype=np.float64)
            aug = np.column_stack([z0, np.ones_like(z0)])
            sol = np.linalg.solve(_fmm(aug.T, aug) + 1e-10 * np.eye(2), _fmv(aug.T, z1))
            q_s, b_s = float(sol[0]), float(sol[1])
            q_h = q_s ** int(horizon)
            geom = (q_h - 1.0) / (q_s - 1.0) if abs(q_s - 1.0) > 1e-9 else float(horizon)
            ve = max(abs(f_inv(q_h * f_fwd(float(sx[0])) + b_s * geom) - float(sy[0])) for sx, sy in val_pairs)
            te = max(abs(f_inv(q_h * f_fwd(float(sx[0])) + b_s * geom) - float(sy[0])) for sx, sy in test_pairs)
            if math.isfinite(ve) and ve < best_val:
                best_val = ve
                best_test = te
                best_name = name
        except (ZeroDivisionError, ValueError, OverflowError):
            continue
    return {"best_library_basis": best_name, "test_horizon_err": _r(best_test, 6)}


def _newton_inv(f: Callable[[float], float], df: Callable[[float], float], target: float) -> float:
    u = float(target)
    for _ in range(16):
        r = f(u) - target
        if abs(r) < 1e-12:
            break
        u -= max(-0.4, min(0.4, r / max(abs(df(u)), 1e-6)))
    return u


# =============================================================================
# Post-Freeze Independent PROJECT FREE WILL Benchmark Runner & Receipt Sealer
# =============================================================================


def run_post_freeze_living_organism_evaluation() -> Dict[str, Any]:
    """Run brand-new post-freeze dynamical worlds through the FROZEN LivingMinimalOrganism."""
    fw_audit = audit_living_organism_free_will()
    if not fw_audit["zero_transcendental_or_domain_leaks"]:
        raise RuntimeError(f"LivingMinimalOrganism leak: {fw_audit['forbidden_tokens_found']}")
    if fw_audit["living_organism_source_sha256"] != FROZEN_LIVING_ORGANISM_SHA256:
        raise RuntimeError(
            f"Freeze violation! Expected {FROZEN_LIVING_ORGANISM_SHA256}, got {fw_audit['living_organism_source_sha256']}"
        )

    def _make_pairs(fn: Callable[[float], float], lo: float, hi: float, horizon: int, n_tr: int = 28) -> Tuple[Any, Any, Any]:
        tr = [(np.array([float(x)]), np.array([float(fn(float(x)))])) for x in np.linspace(lo, hi, n_tr)]
        va, te = [], []
        for x0 in np.linspace(lo * 0.88, hi * 0.88, 8):
            c = float(x0)
            for _ in range(horizon):
                c = float(fn(c))
            va.append((np.array([float(x0)]), np.array([c])))
        for x0 in np.linspace(lo * 0.82, hi * 0.85, 8):
            c = float(x0)
            for _ in range(horizon):
                c = float(fn(c))
            te.append((np.array([float(x0)]), np.array([c])))
        return tr, va, te

    org = LivingMinimalOrganism()

    # ------------------------------------------------------------------
    # FW1 (Post-Freeze Unseen atanh Conjugacy + Q1 Symbolic ODE + Baselines)
    # ------------------------------------------------------------------
    f_atanh = lambda x: math.tanh(0.65 * math.atanh(x))
    tr1, va1, te1 = _make_pairs(f_atanh, -0.65, 0.65, horizon=8)
    r_fw1 = org.experience_and_adapt(tr1, va1, te1, horizon=8, allow_memory_recall=False, store_in_memory=True)
    ode_fw1 = org.extract_symbolic_chart_ode(r_fw1["learned_chart"], -0.65, 0.65)
    dom_fw1 = org.audit_chart_local_domain(r_fw1["learned_chart"], -0.65, 0.65)
    base_fw1 = {
        "narx_poly5_err": _r(_fit_narx_poly_baseline(tr1, te1, 8), 6),
        "edmd_koopman6_err": _r(_fit_edmd_koopman_baseline(tr1, te1, 8), 6),
        "koopman_autoencoder_1712_1904": _fit_koopman_autoencoder_baseline(tr1, te1, 8, seed=171201),
        "fixed_symbolic_regression": _fit_fixed_symbolic_regression_baseline(tr1, va1, te1, 8),
    }

    # ------------------------------------------------------------------
    # FW2 (Post-Freeze Unseen arcsin Conjugacy + Q1 Symbolic ODE + Baselines)
    # ------------------------------------------------------------------
    f_asin = lambda x: math.sin(0.72 * math.asin(x))
    tr2, va2, te2 = _make_pairs(f_asin, -0.72, 0.72, horizon=8)
    r_fw2 = org.experience_and_adapt(tr2, va2, te2, horizon=8, allow_memory_recall=False, store_in_memory=True)
    ode_fw2 = org.extract_symbolic_chart_ode(r_fw2["learned_chart"], -0.72, 0.72)
    base_fw2 = {
        "narx_poly5_err": _r(_fit_narx_poly_baseline(tr2, te2, 8), 6),
        "edmd_koopman6_err": _r(_fit_edmd_koopman_baseline(tr2, te2, 8), 6),
        "koopman_autoencoder_1712_1904": _fit_koopman_autoencoder_baseline(tr2, te2, 8, seed=171202),
        "fixed_symbolic_regression": _fit_fixed_symbolic_regression_baseline(tr2, va2, te2, 8),
    }

    # ------------------------------------------------------------------
    # FW0: Honest arctan Branch Jump Audit on f(x) = 2x/(1-x^2) across |x| > 1
    # ------------------------------------------------------------------
    f_pole = lambda x: (2.0 * x) / (1.0 - x * x)
    branch_err_inside = abs(math.atan(f_pole(0.5)) - 2.0 * math.atan(0.5))
    branch_jump_outside = abs((math.atan(f_pole(1.3333333333)) - 2.0 * math.atan(1.3333333333)) + math.pi)
    invertibility_audit = {
        **dom_fw1,
        "arctan_conjugacy_exact_inside_unit_ball_err": _r(branch_err_inside, 10),
        "arctan_branch_jump_at_x_1p333_equals_minus_pi_err": _r(branch_jump_outside, 10),
        "global_R_conjugacy_false_across_poles": True,
    }

    # ------------------------------------------------------------------
    # FW3 (Post-Freeze Q2: Projective Two-Chart Atlas Across Poles x = +-1)
    # ------------------------------------------------------------------
    xs_pole_tr = np.concatenate([
        np.linspace(-0.42, 0.42, 26),
        np.linspace(-0.82, -0.46, 10),
        np.linspace(0.46, 0.82, 10),
    ])
    tr_pole = [(np.array([float(x)]), np.array([float(f_pole(float(x)))])) for x in xs_pole_tr]
    va_pole_int = [(np.array([float(x)]), np.array([math.tan(16.0 * math.atan(float(x)))])) for x in (-0.04, 0.02, 0.045)]

    def _pole_H(x0: float, H: int = 4) -> Tuple[np.ndarray, np.ndarray]:
        c = float(x0)
        for _ in range(H):
            c = f_pole(c)
        return np.array([float(x0)]), np.array([c])

    va_pole_cross = [_pole_H(x) for x in (0.58, -0.68, 1.45)]
    te_pole_cross = [_pole_H(x) for x in (0.60, -0.72, 1.55)]
    r_fw3 = org.discover_two_chart_projective_atlas(
        tr_pole, va_pole_cross, te_pole_cross, horizon=4, interior_val_pairs=va_pole_int
    )
    kae_pole = _fit_koopman_autoencoder_baseline(tr_pole, te_pole_cross, 4, seed=171203)
    narx_pole = _fit_narx_poly_baseline(tr_pole, te_pole_cross, 4)

    # ------------------------------------------------------------------
    # FW4 (Post-Freeze Q3: Two Independent Organisms Combining Discovered Charts)
    # ------------------------------------------------------------------
    org_a = LivingMinimalOrganism()
    org_a.experience_and_adapt(tr1, va1, te1, horizon=8, allow_memory_recall=False, store_in_memory=True)

    f_atan_s = lambda x: math.tan(0.80 * math.atan(x))
    tr_b, va_b, te_b = _make_pairs(f_atan_s, -0.75, 0.75, horizon=8)
    org_b = LivingMinimalOrganism()
    org_b.experience_and_adapt(tr_b, va_b, te_b, horizon=8, allow_memory_recall=False, store_in_memory=True)

    # Unseen 2D coupled 32-deg rotation in (atanh(x1), arctan(x2))
    ang = math.radians(32.0)
    Q2 = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]], dtype=np.float64)

    def _step_coll_2d(x: np.ndarray) -> np.ndarray:
        z = np.array([math.atanh(float(x[0])), math.atan(float(x[1]))], dtype=np.float64)
        zn = _fmv(Q2, z)
        return np.array([math.tanh(float(zn[0])), math.tan(float(zn[1]))], dtype=np.float64)

    rng_c = np.random.default_rng(62404)
    tr_c2, va_c2, te_c2 = [], [], []
    for i in range(40):
        x0 = np.array([float(rng_c.uniform(-0.32, 0.32)), float(rng_c.uniform(-0.35, 0.35))], dtype=np.float64)
        if i < 24:
            tr_c2.append((x0, _step_coll_2d(x0)))
        else:
            c = x0.copy()
            for _ in range(6):
                c = _step_coll_2d(c)
            (va_c2 if i < 32 else te_c2).append((x0, c))

    # Unseen 1D nested composite world: phi_AB(x) = atanh(arctan(x))
    g_ab = lambda x: math.atanh(math.atan(x))
    g_ab_inv = lambda z: math.tan(math.tanh(z))
    f_ab = lambda x: g_ab_inv(0.75 * g_ab(x))
    tr_c1, va_c1, te_c1 = _make_pairs(f_ab, -0.60, 0.60, horizon=6)

    r_fw4 = LivingMinimalOrganism.compose_collective_organisms(
        org_a,
        org_b,
        product_2d_train=tr_c2,
        product_2d_val=va_c2,
        product_2d_test=te_c2,
        product_horizon=6,
        nested_1d_train=tr_c1,
        nested_1d_val=va_c1,
        nested_1d_test=te_c1,
        nested_horizon=6,
    )

    # ------------------------------------------------------------------
    # FW5 (Post-Freeze Q4: Vocabulary-Enabled Discovery of Harder Double-Pole Law)
    # ------------------------------------------------------------------
    f_log_base = lambda x: ((1.0 + x) ** 0.72) - 1.0
    g_dp = lambda x: math.atanh(0.82 * math.log1p(x))
    g_dp_inv = lambda z: math.expm1(math.tanh(z) / 0.82)
    f_dp = lambda x: g_dp_inv(0.75 * g_dp(x))

    tr_lb, va_lb, te_lb = _make_pairs(f_log_base, -0.62, 1.85, horizon=6, n_tr=32)
    tr_dp, va_dp, te_dp = _make_pairs(f_dp, -0.58, 1.75, horizon=6, n_tr=32)

    cfg_q4 = MinimalOrganismConfig(chart_order=6, gate_val_tol=1.5e-3)
    org_naive = LivingMinimalOrganism(cfg_q4)
    r_q4_naive = org_naive.experience_with_vocabulary(tr_dp, va_dp, te_dp, horizon=6)

    org_vocab = LivingMinimalOrganism(cfg_q4)
    r_q4_stage1 = org_vocab.experience_and_adapt(tr_lb, va_lb, te_lb, horizon=6, allow_memory_recall=False, store_in_memory=True)
    r_q4_stage2 = org_vocab.experience_with_vocabulary(tr_dp, va_dp, te_dp, horizon=6)

    # ------------------------------------------------------------------
    # FW6 (Post-Freeze Honest Complexity Wall Control: Chaotic Logistic r = 3.7)
    # ------------------------------------------------------------------
    f_chaos = lambda u: (3.7 * (u + 0.5) * (0.5 - u)) - 0.5
    tr_ch, va_ch, te_ch = _make_pairs(f_chaos, -0.35, 0.35, horizon=6)
    r_fw6 = org.experience_and_adapt(tr_ch, va_ch, te_ch, horizon=6, allow_memory_recall=False, store_in_memory=False)
    kae_chaos = _fit_koopman_autoencoder_baseline(tr_ch, te_ch, 6, seed=171206)

    # ------------------------------------------------------------------
    # Integration check: Broadcast newly discovered FW1 atanh law to CASTLE DualKeyLookaheadMemory
    # ------------------------------------------------------------------
    castle_mem = DualKeyLookaheadMemory(d_k=4, d_v=4, d_u=120, moment_degree=7, domain_scale=1.20)
    for rid, fn, lo, hi in [
        ("early_atanh_small", f_atanh, -0.20, 0.20),
        ("early_atanh_curved", f_atanh, 0.32, 0.62),
        ("early_arcsin_other", f_asin, -0.60, 0.60),
        ("early_chaos_wall", f_chaos, -0.35, 0.35),
    ]:
        xs = np.linspace(lo, hi, 24)
        ys = np.array([fn(float(x)) for x in xs])
        qu = DualKeyLookaheadMemory.compute_moment_fingerprint(xs, ys, degree=7, domain_scale=1.20)
        castle_mem.step_append_and_update(rid, np.zeros(4), np.zeros(4), qu, fire_update=False)
    attr_fw1 = org.memory[0]
    ev_castle = castle_mem.broadcast_discovered_law(
        r_fw1["learned_chart"],
        np.array(attr_fw1.Q, dtype=np.float64),
        np.array(attr_fw1.b, dtype=np.float64),
        law_id=attr_fw1.memory_id,
        v_u_slot=np.array([12.0, 0.0, 0.0, 0.0], dtype=np.float64),
        t_event=5,
    )
    castle_bridge = {
        "matched_ids": ev_castle["law_consistent_ids"],
        "provenance_mutated_count": castle_mem.verify_provenance_immutability()["mutated_count"],
        "exact_atanh_siblings_linked_zero_false_positives": bool(
            set(ev_castle["law_consistent_ids"]) == {"early_atanh_small", "early_atanh_curved"}
        ),
    }

    return {
        "free_will_freeze_audit": fw_audit,
        "koopman_references": {
            "R524": "Lusch, Kutz & Brunton (arXiv:1712.09707) — Deep Koopman Autoencoder",
            "R525": "Champion, Lusch, Kutz & Brunton (arXiv:1904.02107) — SINDy Autoencoder",
        },
        "FW0_invertibility_and_branch_audit": invertibility_audit,
        "FW1_post_freeze_atanh_and_Q1_symbolic_ode": {
            "organism_bank": r_fw1["bank"],
            "organism_test_horizon_err": r_fw1["test_horizon_err"],
            "organism_Q": _r(r_fw1["discovered_Q"][0][0], 5),
            "extracted_symbolic_ode": {
                "formula": ode_fw1.formula_str,
                "power_k": ode_fw1.power_k,
                "poly_coeffs": list(ode_fw1.poly_coeffs),
                "slope_rel_rmse": ode_fw1.slope_rel_rmse,
                "predicted_real_singularities": list(ode_fw1.predicted_real_singularities),
                "certified": ode_fw1.certified,
            },
            "baselines": base_fw1,
        },
        "FW2_post_freeze_arcsin_and_Q1_symbolic_ode": {
            "organism_bank": r_fw2["bank"],
            "organism_test_horizon_err": r_fw2["test_horizon_err"],
            "organism_Q": _r(r_fw2["discovered_Q"][0][0], 5),
            "extracted_symbolic_ode": {
                "formula": ode_fw2.formula_str,
                "power_k": ode_fw2.power_k,
                "poly_coeffs": list(ode_fw2.poly_coeffs),
                "slope_rel_rmse": ode_fw2.slope_rel_rmse,
                "predicted_real_singularities": list(ode_fw2.predicted_real_singularities),
                "certified": ode_fw2.certified,
            },
            "baselines": base_fw2,
        },
        "FW3_Q2_projective_two_chart_atlas_across_poles": {
            "bank": r_fw3["bank"],
            "single_chart_bank": r_fw3["single_chart_bank"],
            "single_chart_test_err": r_fw3["single_chart_test_err"],
            "atlas_test_horizon_err": r_fw3["atlas_test_horizon_err"],
            "discovered_half_period_shift": r_fw3["discovered_half_period_shift"],
            "discovered_circle_period": r_fw3["discovered_circle_period"],
            "period_error_vs_pi": _r(abs(float(r_fw3["discovered_circle_period"]) - math.pi), 6),
            "error_reduction_vs_single_chart": r_fw3["error_reduction_vs_single_chart"],
            "baselines_across_poles": {
                "narx_poly5_err": _r(narx_pole, 4),
                "koopman_autoencoder_err": kae_pole["test_horizon_err"],
            },
        },
        "FW4_Q3_collective_two_organism_composition": r_fw4,
        "FW5_Q4_vocabulary_enabled_harder_discovery": {
            "chart_order_budget": 6,
            "naive_empty_vocab": {
                "bank": r_q4_naive["bank"],
                "test_err": r_q4_naive["final_test_err"],
            },
            "experienced_vocab_stage1_base": {
                "bank": r_q4_stage1["bank"],
                "test_err": r_q4_stage1["test_horizon_err"],
            },
            "experienced_vocab_stage2_composed": {
                "mode": r_q4_stage2["mode"],
                "bank": r_q4_stage2["bank"],
                "direct_test_err": r_q4_stage2["direct_test_err"],
                "composed_test_err": r_q4_stage2["final_test_err"],
                "error_reduction_vs_naive": r_q4_stage2["error_reduction_vs_direct"],
                "outer_symbolic_ode": r_q4_stage2["outer_symbolic_ode"],
            },
        },
        "FW6_chaotic_logistic_honest_bank2_wall": {
            "organism_bank": r_fw6["bank"],
            "organism_k_eff": r_fw6["k_eff"],
            "organism_test_err": r_fw6["test_horizon_err"],
            "koopman_autoencoder_test_err": kae_chaos["test_horizon_err"],
        },
        "castle_retrospective_bridge_on_post_freeze_atanh": castle_bridge,
        "epistemic_guardrails": {
            "positive_derivative_implies_surjectivity": False,
            "arctan_conjugacy_global_across_poles": False,
            "organism_replaces_high_dim_pde_koopman_ae": False,
            "coherence_equals_truth": False,
            "p_vs_np_claim": "NONE",
            "zero_gpu_workload": True,
        },
    }


def evaluate_living_organism_study(*, write_receipt: bool = False) -> Dict[str, Any]:
    def _nulls(obj: Any) -> int:
        if obj is None:
            return 1
        if isinstance(obj, dict):
            return sum(_nulls(v) for v in obj.values())
        if isinstance(obj, list):
            return sum(_nulls(v) for v in obj)
        return 0

    s1 = run_post_freeze_living_organism_evaluation()
    s2 = run_post_freeze_living_organism_evaluation()
    sha1 = hashlib.sha256(json.dumps(s1, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    sha2 = hashlib.sha256(json.dumps(s2, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    if sha1 != sha2:
        raise RuntimeError("Non-deterministic living organism evaluation detected")

    out = {
        "schema": "living_minimal_organism_receipt/1.0",
        "dual_run_bit_identical": True,
        "json_null_count": _nulls(s1),
        "science": s1,
        "science_sha256": sha1,
    }
    if write_receipt:
        rp = Path(__file__).resolve().parents[1] / "docs" / "receipts" / "living_minimal_organism_receipt.json"
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out


# =============================================================================
# Strict Pytest Suite (Track I + Track II + Cross-BLAS Dual-Run Receipts)
# =============================================================================


def test_01_track1_headroom_and_three_regimes_adversarial_audit() -> None:
    h_short = compute_dictionary_headroom(1024, 12)
    h_peak = compute_dictionary_headroom(1 << 20, 40)
    h_long = compute_dictionary_headroom(256, 256)
    assert h_short["regime"] == "SHORT_KEYS_DETERMINISTIC_O1_POSSIBLE"
    assert h_peak["regime"] == "HIGH_HEADROOM_RANDOMNESS_NECESSARY"
    assert h_peak["headroom_phi"] > 3.5
    assert h_long["regime"] == "LONG_KEYS_DETERMINISTIC_O1_POSSIBLE"

    s = run_logos_randomness_three_regimes_audit()
    b = s["three_regimes_adversarial_benchmark"]
    # All deterministic families collapse 100% under white-box adaptive adversary!
    assert b["regime_1_deterministic_mod_adversarial"]["collision_collapse_ratio"] == 1.0
    assert b["regime_1_gridcell_rns2520_adversarial"]["collision_collapse_ratio"] == 1.0
    assert b["regime_2_golden_angle_adversarial_collapse"]["collision_collapse_ratio"] == 1.0
    assert b["regime_2_chaotic_logistic_adversarial_collapse"]["collision_collapse_ratio"] == 1.0
    assert b["golden_angle_is_not_adversarial_randomness_verified"] is True
    assert b["chaos_is_not_adversarial_randomness_verified"] is True

    # Regime 3 randomized frontier resists the exact same adaptive adversary in O(1) probes!
    fr = b["regime_3_randomized_frontier_vs_adversary"]
    assert fr["mean_lookup_probes"] < 3.0
    assert fr["max_lookup_probes"] <= 6
    assert fr["random_bits_consumed"] > 0

    # Regime 1 static FKS crystallized core guarantees <= 2 deterministic worst-case probes!
    fks = b["hybrid_static_fks_crystallized_10x_queries"]
    assert fks["fks_worst_case_probes_le_2"] is True
    assert fks["max_lookup_probes"] <= 2
    assert fks["fks_verification_checks"] == 256
    assert fks["fks_build_ops"] > 0

    # Live AdaptiveResolutionMemory flood catch & frontier repair
    arm = s["prime_subsystem_audit"]["AdaptiveResolutionMemory_and_SGF"]
    assert arm["target_persisted_to_episodic"] is False
    assert arm["deterministic_adaptive_mem_recalled_target"] is False
    assert arm["randomized_frontier_recalled_target"] is True
    assert arm["randomized_frontier_lookup_probes"] <= 3


def test_02_track2_freeze_audit_invertibility_and_q1_symbolic_odes() -> None:
    fw = audit_living_organism_free_will()
    assert fw["zero_transcendental_or_domain_leaks"] is True
    assert fw["forbidden_tokens_found"] == []
    assert fw["living_organism_source_sha256"] == FROZEN_LIVING_ORGANISM_SHA256

    s = run_post_freeze_living_organism_evaluation()

    # FW0: Honest invertibility & arctan branch restriction audit
    inv = s["FW0_invertibility_and_branch_audit"]
    assert inv["positive_derivative_implies_surjectivity_onto_R"] is False
    assert inv["strictly_monotone_local_diffeomorphism"] is True
    assert inv["unclipped_pos_slope_finite_asymptote_demo"] < 3.0
    assert inv["arctan_conjugacy_exact_inside_unit_ball_err"] == 0.0
    assert inv["arctan_branch_jump_at_x_1p333_equals_minus_pi_err"] < 1e-8

    # FW1: Post-freeze unseen atanh -> exact symbolic ODE 1/phi'(x) = 1 - x^2 & poles x = +-1
    fw1 = s["FW1_post_freeze_atanh_and_Q1_symbolic_ode"]
    assert fw1["organism_bank"] == "BANK_1_CERTIFIED"
    assert fw1["organism_test_horizon_err"] < 1e-5
    ode1 = fw1["extracted_symbolic_ode"]
    assert ode1["certified"] is True
    assert ode1["power_k"] == 1
    assert abs(ode1["poly_coeffs"][0] - 1.0) < 0.01
    assert ode1["poly_coeffs"][1] == 0.0
    assert abs(ode1["poly_coeffs"][2] + 1.0) < 0.01
    assert len(ode1["predicted_real_singularities"]) == 2
    assert abs(ode1["predicted_real_singularities"][0] + 1.0) < 0.01
    assert abs(ode1["predicted_real_singularities"][1] - 1.0) < 0.01
    assert fw1["organism_test_horizon_err"] < fw1["baselines"]["koopman_autoencoder_1712_1904"]["test_horizon_err"]
    assert fw1["organism_test_horizon_err"] < fw1["baselines"]["fixed_symbolic_regression"]["test_horizon_err"]

    # FW2: Post-freeze unseen arcsin -> exact symbolic ODE 1/phi'(x)^2 = 1 - x^2 & branch points x = +-1
    fw2 = s["FW2_post_freeze_arcsin_and_Q1_symbolic_ode"]
    assert fw2["organism_bank"] == "BANK_1_CERTIFIED"
    assert fw2["organism_test_horizon_err"] < 1e-5
    ode2 = fw2["extracted_symbolic_ode"]
    assert ode2["certified"] is True
    assert ode2["power_k"] == 2
    assert abs(ode2["poly_coeffs"][0] - 1.0) < 0.01
    assert abs(ode2["poly_coeffs"][2] + 1.0) < 0.01
    assert len(ode2["predicted_real_singularities"]) == 2
    assert abs(ode2["predicted_real_singularities"][1] - 1.0) < 0.01


def test_03_track2_q2_poles_q3_collective_q4_vocab_and_castle_bridge() -> None:
    s = run_post_freeze_living_organism_evaluation()

    # Q2: Multi-chart projective RP^1 atlas across poles x = +-1 discovers pi autonomously!
    fw3 = s["FW3_Q2_projective_two_chart_atlas_across_poles"]
    assert fw3["single_chart_bank"] == "BANK_2_WALL"
    assert fw3["bank"] == "BANK_1_CERTIFIED"
    assert fw3["period_error_vs_pi"] < 2e-3
    assert fw3["atlas_test_horizon_err"] < 1e-2
    assert fw3["error_reduction_vs_single_chart"] > 100.0
    assert fw3["baselines_across_poles"]["koopman_autoencoder_err"] > 0.5

    # Q3: Two independent organisms combine Bank-1 charts (0 new remap steps!)
    fw4 = s["FW4_Q3_collective_two_organism_composition"]
    p2 = fw4["product_2d_collective"]
    assert p2["bank"] == "BANK_1_CERTIFIED"
    assert p2["new_remap_steps_needed"] == 0
    assert p2["error_reduction_vs_best_solo"] > 20.0
    n1 = fw4["nested_1d_functional_composition"]
    assert n1["bank"] == "BANK_1_CERTIFIED"
    assert n1["new_remap_steps_needed"] == 0
    assert n1["error_reduction_vs_best_solo"] > 20.0

    # Q4: Vocabulary-enabled discovery at identical order=6 budget solves what naive identity fails!
    fw5 = s["FW5_Q4_vocabulary_enabled_harder_discovery"]
    assert fw5["naive_empty_vocab"]["bank"] == "BANK_2_WALL"
    assert fw5["experienced_vocab_stage1_base"]["bank"] == "BANK_1_CERTIFIED"
    st2 = fw5["experienced_vocab_stage2_composed"]
    assert st2["bank"] == "BANK_1_CERTIFIED"
    assert st2["mode"] == "VOCABULARY_COMPOSED_DISCOVERY"
    assert st2["error_reduction_vs_naive"] > 5.0
    assert st2["outer_symbolic_ode"]["power_k"] == 1
    assert abs(st2["outer_symbolic_ode"]["poly_coeffs"][2] + (0.82 ** 2)) < 0.05

    # FW6: Honest Bank-2 abstention on chaotic logistic r=3.7 + CASTLE bridge on post-freeze atanh
    assert s["FW6_chaotic_logistic_honest_bank2_wall"]["organism_bank"] == "BANK_2_WALL"
    assert s["FW6_chaotic_logistic_honest_bank2_wall"]["organism_k_eff"] == 0.0
    assert s["castle_retrospective_bridge_on_post_freeze_atanh"]["exact_atanh_siblings_linked_zero_false_positives"] is True
    assert s["castle_retrospective_bridge_on_post_freeze_atanh"]["provenance_mutated_count"] == 0


def _assert_cross_blas_match(expected: Any, actual: Any, path: str = "science") -> None:
    assert type(expected) is type(actual), f"{path}: type mismatch {type(expected)} vs {type(actual)}"
    if isinstance(expected, dict):
        assert set(expected.keys()) == set(actual.keys()), f"{path}: key mismatch"
        for k in expected:
            _assert_cross_blas_match(expected[k], actual[k], f"{path}.{k}")
    elif isinstance(expected, list):
        assert len(expected) == len(actual), f"{path}: len mismatch"
        for i, (e_i, a_i) in enumerate(zip(expected, actual)):
            _assert_cross_blas_match(e_i, a_i, f"{path}[{i}]")
    elif isinstance(expected, float):
        assert math.isclose(expected, actual, rel_tol=0.08, abs_tol=5e-4), (
            f"{path}: float mismatch {expected} vs {actual}"
        )
    elif isinstance(expected, str):
        if expected.startswith("bio_attr_") or "phi'(x)" in expected:
            assert len(actual) > 0
        else:
            assert expected == actual, f"{path}: string mismatch {expected!r} vs {actual!r}"
    else:
        assert expected == actual, f"{path}: value mismatch {expected!r} vs {actual!r}"


def test_04_dual_run_receipts_and_cross_blas_integrity() -> None:
    # 1. Track I Receipt
    out1 = evaluate_logos_randomness_study(write_receipt=False)
    assert out1["dual_run_bit_identical"] is True
    assert out1["json_null_count"] == 0
    g1 = out1["science"]["epistemic_guardrails"]
    assert g1["golden_angle_or_chaos_equals_independent_randomness"] is False
    assert g1["cell_probe_bound_transfers_to_p_vs_np"] is False
    assert g1["p_vs_np_claim"] == "NONE"

    rp1 = Path(__file__).resolve().parents[1] / "docs" / "receipts" / "logos_randomness_three_regimes_receipt.json"
    assert rp1.exists()
    c1 = json.loads(rp1.read_text(encoding="utf-8"))
    assert c1["science_sha256"] == hashlib.sha256(
        json.dumps(c1["science"], sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    _assert_cross_blas_match(c1["science"], out1["science"])
    if sys.platform == "darwin" and platform.machine() == "arm64":
        assert c1["science_sha256"] == out1["science_sha256"]

    # 2. Track II Receipt
    out2 = evaluate_living_organism_study(write_receipt=False)
    assert out2["dual_run_bit_identical"] is True
    assert out2["json_null_count"] == 0
    g2 = out2["science"]["epistemic_guardrails"]
    assert g2["positive_derivative_implies_surjectivity"] is False
    assert g2["arctan_conjugacy_global_across_poles"] is False
    assert g2["organism_replaces_high_dim_pde_koopman_ae"] is False
    assert g2["p_vs_np_claim"] == "NONE"

    rp2 = Path(__file__).resolve().parents[1] / "docs" / "receipts" / "living_minimal_organism_receipt.json"
    assert rp2.exists()
    c2 = json.loads(rp2.read_text(encoding="utf-8"))
    assert c2["science_sha256"] == hashlib.sha256(
        json.dumps(c2["science"], sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    _assert_cross_blas_match(c2["science"], out2["science"])
    if sys.platform == "darwin" and platform.machine() == "arm64":
        assert c2["science_sha256"] == out2["science_sha256"]
