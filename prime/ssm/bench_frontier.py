"""Reproducible 6-Arm Frontier Benchmark for PRIME Neuromorphic & Toroidal SSMs.

Compares six distinct state-space / neuromorphic hypotheses under IDENTICAL
parameter budgets, identical blind inputs, and identical ridge-regularized
held-out linear readouts (zero target leakage, zero special overrides):

  1. `real_ssm_mamba1`               — Real diagonal selective SSM (Mamba-1 style)
  2. `complex_rotational_mamba3`     — Complex rotational + 2nd-order trapezoidal SSM (Mamba-3 style)
  3. `binary_spike_comm_csilif`      — Complex oscillatory interior + sparse binary spike seam (C-SiLIF)
  4. `quantized_weights_cim_ssm`     — Dual counter-rotating + ternary {-1,0,+1} crossbar weights (CIM-SSM)
  5. `genuinely_binary_interior`     — Hard sign() binary internal state recurrence (falsification control)
  6. `prime_dual_torus_cracked_seam` — Dual counter-rotating toroidal waves + moving selective cracked seam

Plus a controlled static-seam ablation (`prime_static_seam_ablation`) toggling
`use_selective_seam=False` to isolate the exact contribution of the moving seam.

Runs in < 2 seconds on CPU (`-W error` clean) and emits a SHA-256-sealed JSON receipt.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple

import numpy as np

from prime.genes.quantum_resonator_compression import mm
from prime.ssm.cracked_seam_ssm import (
    CrackedSeamConfig,
    DualTorusCrackedSeamSSM,
    PRESET_VARIANTS,
)


def _r(v: float, digits: int = 6) -> float:
    rv = round(float(v), digits)
    return 0.0 if rv == 0.0 else rv


def _fit_ridge_eval(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_test: np.ndarray,
    Y_test: np.ndarray,
    lam: float = 1e-2,
) -> Tuple[float, np.ndarray]:
    """Deterministic ridge linear probe on strictly held-out test split."""
    n_tr, d = X_train.shape
    Xa = np.hstack([X_train, np.ones((n_tr, 1), dtype=np.float64)])
    Xt = np.hstack([X_test, np.ones((X_test.shape[0], 1), dtype=np.float64)])
    reg = lam * np.eye(d + 1, dtype=np.float64)
    reg[-1, -1] = 0.0
    W = np.linalg.solve(mm(Xa.T, Xa) + reg, mm(Xa.T, Y_train))
    pred = mm(Xt, W)
    mse = float(np.mean((pred - Y_test) ** 2))
    var = float(np.var(Y_test)) + 1e-12
    r2 = 1.0 - mse / var
    return r2, pred


def _generate_task_a_phase_tracking(
    n_seq: int = 192, seq_len: int = 44, seed: int = 202601
) -> Tuple[np.ndarray, np.ndarray]:
    """Task A: Cyclic Mod-4 Phase State Tracking (canonical Mamba-3 discriminator).

    At t=0 an initial quadrature pulse seeds the latent phase. At sparse random
    steps, channel 2 emits a signed turn pulse (+1 or -1) corresponding to a
    +/- pi/2 group rotation (Z/4Z cyclic group). Target at t=T is the final
    cyclic phase vector [cos(Phi_T), sin(Phi_T)].
    """
    rng = np.random.default_rng(seed)
    U = np.zeros((n_seq, seq_len, 4), dtype=np.float64)
    Y = np.zeros((n_seq, 2), dtype=np.float64)
    for i in range(n_seq):
        # Seed initial state at t=0
        U[i, 0, 0] = 1.4
        U[i, 0, 1] = 0.0
        U[i, 0, 3] = 1.2
        n_turns = int(rng.integers(3, 12))
        turn_steps = rng.choice(np.arange(3, seq_len - 2), size=n_turns, replace=False)
        net_quarter_turns = 0
        for t in turn_steps:
            sgn = float(rng.choice([-1.0, 1.0]))
            U[i, int(t), 2] = sgn
            U[i, int(t), 3] = 0.2
            net_quarter_turns += int(sgn)
        # Small low-amplitude background perturbation so silent steps are non-trivial
        U[i, 1:, :2] += rng.normal(0.0, 0.025, size=(seq_len - 1, 2))
        phi = 0.5 * math.pi * (net_quarter_turns % 4)
        Y[i, 0] = math.cos(phi)
        Y[i, 1] = math.sin(phi)
    return U, Y


def _generate_task_b_chiral_clutter(
    n_seq: int = 192, seq_len: int = 64, seed: int = 202602
) -> Tuple[np.ndarray, np.ndarray]:
    """Task B: Selective Long-Horizon Memory Under 4x Opposite-Helicity Clutter.

    Early window (t=2..11): injects a co-rotating positive-helicity wave packet
    A * [cos(+w t + phi0), sin(+w t + phi0)] with unknown 2D complex key
    z0 = A * [cos(phi0), sin(phi0)].
    Middle window (t=16..52): injects 4x stronger opposite-helicity clutter
    4 * B * [cos(-w t + psi0), sin(-w t + psi0)] plus silent pauses.
    Target at t=T: recover the early 2D complex key vector z0 = [A cos(phi0), A sin(phi0)].
    """
    rng = np.random.default_rng(seed)
    U = np.zeros((n_seq, seq_len, 4), dtype=np.float64)
    Y = np.zeros((n_seq, 2), dtype=np.float64)
    omega_sig = 0.35
    for i in range(n_seq):
        amp = float(rng.uniform(0.5, 1.5))
        phi0 = float(rng.uniform(-math.pi, math.pi))
        clutter_amp = float(rng.uniform(2.5, 4.0))
        psi0 = float(rng.uniform(-math.pi, math.pi))
        for t in range(2, 12):
            U[i, t, 0] = amp * math.cos(omega_sig * t + phi0)
            U[i, t, 1] = amp * math.sin(omega_sig * t + phi0)
            U[i, t, 3] = 1.2  # signal aperture open
        for t in range(16, 52):
            if t % 3 != 0:
                U[i, t, 0] = clutter_amp * math.cos(-omega_sig * t + psi0)
                U[i, t, 1] = clutter_amp * math.sin(-omega_sig * t + psi0)
                U[i, t, 3] = -0.8  # clutter helicity / closed aperture
        Y[i, 0] = amp * math.cos(phi0)
        Y[i, 1] = amp * math.sin(phi0)
    return U, Y


def _generate_task_c_untagged_helicity(
    n_seq: int = 192, seq_len: int = 64, seed: int = 202603
) -> Tuple[np.ndarray, np.ndarray]:
    """Task C: Blind Untagged Chiral Separation (NO aperture control tag u[3]).

    Signal (co-rotating +omega_res) and 3x stronger opposite-helicity clutter
    (counter-rotating -omega_res) are superimposed SIMULTANEOUSLY across the
    entire sequence with identical constant u[3]=0.8, testing whether the
    architecture physically separates helicity without external gating cues.
    """
    rng = np.random.default_rng(seed)
    U = np.zeros((n_seq, seq_len, 4), dtype=np.float64)
    Y = np.zeros((n_seq, 2), dtype=np.float64)
    # Carrier frequency matching resonant co-rotating band
    omega_res = 0.25 * 0.92
    for i in range(n_seq):
        amp = float(rng.uniform(0.5, 1.5))
        phi0 = float(rng.uniform(-math.pi, math.pi))
        clutter = float(rng.uniform(2.5, 4.0))
        psi0 = float(rng.uniform(-math.pi, math.pi))
        for t in range(seq_len):
            sig_x = amp * math.cos(omega_res * t + phi0)
            sig_y = amp * math.sin(omega_res * t + phi0)
            clt_x = clutter * math.cos(-omega_res * t + psi0)
            clt_y = clutter * math.sin(-omega_res * t + psi0)
            U[i, t, 0] = sig_x + clt_x
            U[i, t, 1] = sig_y + clt_y
            U[i, t, 3] = 0.8  # constant blind aperture (no tag!)
        Y[i, 0] = amp * math.cos(phi0)
        Y[i, 1] = amp * math.sin(phi0)
    return U, Y


def _eval_variant_on_sequences(
    cfg: CrackedSeamConfig, U: np.ndarray, *, collect_spikes: bool = True
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Run variant over batch U[N, T, D]; returns final features, pooled spike features, and telemetry."""
    n_seq, seq_len, input_dim = U.shape
    model = DualTorusCrackedSeamSSM(cfg, input_dim=input_dim)
    feats: List[np.ndarray] = []
    spike_feats: List[np.ndarray] = []
    t0 = time.perf_counter()
    for i in range(n_seq):
        model.reset()
        spike_acc_early = np.zeros(cfg.n_modes, dtype=np.float64)
        spike_acc_late = np.zeros(cfg.n_modes, dtype=np.float64)
        last_feat = np.zeros(4 * cfg.n_modes, dtype=np.float64)
        half = seq_len // 2
        for t in range(seq_len):
            last_feat, _ = model.step(U[i, t])
            if collect_spikes:
                if t < half:
                    spike_acc_early += model.last_spikes
                else:
                    spike_acc_late += model.last_spikes
        feats.append(last_feat)
        spike_feats.append(np.concatenate([spike_acc_early / max(1, half), spike_acc_late / max(1, seq_len - half)]))
    elapsed_s = time.perf_counter() - t0
    total_steps = n_seq * seq_len
    fired_frac = float(model.active_spikes) / max(1, model.total_spike_slots)
    return (
        np.vstack(feats),
        np.vstack(spike_feats),
        {
            "fired_frac": _r(fired_frac, 4),
            "spike_silence_pct": _r(100.0 * (1.0 - fired_frac), 2),
            "us_per_step": _r(1e6 * elapsed_s / max(1, total_steps), 3),
        },
    )


def run_frontier_benchmark() -> Dict[str, Any]:
    """Run all 6 canonical variants + static-seam ablation and certify Bank-1 gene export."""
    U_a, Y_a = _generate_task_a_phase_tracking()
    U_b, Y_b = _generate_task_b_chiral_clutter()
    U_c, Y_c = _generate_task_c_untagged_helicity()
    split_a = U_a.shape[0] // 2
    split_b = U_b.shape[0] // 2
    split_c = U_c.shape[0] // 2

    variants: Dict[str, CrackedSeamConfig] = dict(PRESET_VARIANTS)
    variants["prime_static_seam_ablation"] = CrackedSeamConfig(
        variant="prime_static_seam_ablation",
        use_complex_rotation=True,
        use_trapezoidal_2nd_order=True,
        use_dual_counter_rotating=True,
        use_selective_seam=False,
        binary_spike_comm=True,
        spike_threshold=0.28,
        quantized_weights=False,
        binary_internal_state=False,
    )

    results: Dict[str, Dict[str, Any]] = {}
    for name, cfg in variants.items():
        # Task A: Mod-4 cyclic phase tracking (both R^2 and 4-quadrant classification accuracy)
        Xa, Sa, tel_a = _eval_variant_on_sequences(cfg, U_a)
        r2_a, pred_a = _fit_ridge_eval(Xa[:split_a], Y_a[:split_a], Xa[split_a:], Y_a[split_a:], lam=5e-2)
        pred_ang = np.arctan2(pred_a[:, 1], pred_a[:, 0])
        true_ang = np.arctan2(Y_a[split_a:, 1], Y_a[split_a:, 0])
        ang_diff = np.abs(np.angle(np.exp(1j * (pred_ang - true_ang))))
        quad_acc = float(np.mean(ang_diff < (math.pi / 4.0)))
        r2_a_spike, _ = _fit_ridge_eval(Sa[:split_a], Y_a[:split_a], Sa[split_a:], Y_a[split_a:], lam=5e-2)

        # Task B: Selective memory under 4x opposite-helicity clutter
        Xb, Sb, tel_b = _eval_variant_on_sequences(cfg, U_b)
        r2_b, pred_b = _fit_ridge_eval(Xb[:split_b], Y_b[:split_b], Xb[split_b:], Y_b[split_b:], lam=5e-2)
        sign_acc_b = float(np.mean(np.sign(pred_b[:, 0]) == np.sign(Y_b[split_b:, 0])))
        r2_b_spike, pred_b_sp = _fit_ridge_eval(Sb[:split_b], Y_b[:split_b], Sb[split_b:], Y_b[split_b:], lam=5e-2)
        sign_acc_b_spike = float(np.mean(np.sign(pred_b_sp[:, 0]) == np.sign(Y_b[split_b:, 0])))

        # Task C: Untagged blind chiral separation (simultaneous signal + 3x opposite-helicity clutter)
        Xc, _Sc, tel_c = _eval_variant_on_sequences(cfg, U_c)
        r2_c, pred_c = _fit_ridge_eval(Xc[:split_c], Y_c[:split_c], Xc[split_c:], Y_c[split_c:], lam=5e-2)
        sign_acc_c = float(np.mean(np.sign(pred_c[:, 0]) == np.sign(Y_c[split_c:, 0])))

        results[name] = {
            "axes": {
                "complex_rotation": cfg.use_complex_rotation,
                "trapezoidal_2nd_order": cfg.use_trapezoidal_2nd_order,
                "dual_counter_rotating": cfg.use_dual_counter_rotating,
                "selective_moving_seam": cfg.use_selective_seam,
                "binary_spike_comm": cfg.binary_spike_comm,
                "quantized_ternary_weights": cfg.quantized_weights,
                "binary_internal_state": cfg.binary_internal_state,
            },
            "task_a_phase_tracking": {
                "heldout_r2": _r(r2_a, 4),
                "quadrant_accuracy": _r(quad_acc, 4),
                "spike_only_r2": _r(r2_a_spike, 4),
                "spike_silence_pct": tel_a["spike_silence_pct"],
            },
            "task_b_chiral_clutter": {
                "heldout_r2": _r(r2_b, 4),
                "sign_accuracy": _r(sign_acc_b, 4),
                "spike_only_r2": _r(r2_b_spike, 4),
                "spike_only_sign_accuracy": _r(sign_acc_b_spike, 4),
                "spike_silence_pct": tel_b["spike_silence_pct"],
            },
            "task_c_untagged_helicity": {
                "heldout_r2": _r(r2_c, 4),
                "sign_accuracy": _r(sign_acc_c, 4),
                "spike_silence_pct": tel_c["spike_silence_pct"],
            },
            "timing_us_per_step": _r((tel_a["us_per_step"] + tel_b["us_per_step"] + tel_c["us_per_step"]) / 3.0, 3),
        }

    # Certify Bank-1 ExecutableGene export from prime_dual_torus_cracked_seam
    prime_ssm = DualTorusCrackedSeamSSM(PRESET_VARIANTS["prime_dual_torus_cracked_seam"], input_dim=4)
    gene = prime_ssm.export_bank1_linear_gene()
    x0 = np.array([1.0, 0.25, -0.5, 0.75], dtype=np.float64)
    val_h10, flops_h10 = gene.eval_query(x0, query_kind="power", horizon=10)
    direct_h10 = float(gene.D_read @ (np.linalg.matrix_power(gene.Q_core, 10) @ x0))
    gene_err = abs(val_h10 - direct_h10)

    scientific_summary = {
        "schema": "prime.ssm.frontier_benchmark/v1",
        "p_vs_np_claim": "NONE",
        "epistemic_label": "MEASURED_SYNTHETIC_BENCHMARK",
        "references": [
            "Mamba-1 (Gu & Dao, arXiv:2312.00752)",
            "Mamba-2 SSD (Dao & Gu, arXiv:2405.21060)",
            "Mamba-3 Complex Rotational & Trapezoidal (Lahoti et al., arXiv:2603.15569)",
            "Falcon Mamba (Zuo et al., arXiv:2410.05355)",
            "SiLIF / C-SiLIF Spiking SSM (Fabre et al., arXiv:2506.06374)",
            "CIM-SSM Crossbar Event SSM (Zhang & Lu, Nature Comms 17:1513, 2026)",
        ],
        "variants": results,
        "bank1_gene_certificate": {
            "gene_id": gene.gene_id,
            "integrity_ok": bool(gene.verify_integrity()),
            "reduced_rank": int(gene.reduced_rank),
            "rho_Q": _r(gene.rho_Q, 6),
            "delta_intertwine": float(gene.delta_intertwine),
            "h10_power_error": float(gene_err),
            "h10_flops": int(flops_h10),
            "lean_anchor": gene.lean_anchor,
        },
    }
    canon = json.dumps(scientific_summary, sort_keys=True, separators=(",", ":")).encode("utf-8")
    scientific_summary["science_sha256"] = hashlib.sha256(canon).hexdigest()
    return scientific_summary


def main() -> int:
    report = run_frontier_benchmark()
    out_path = Path(__file__).resolve().parents[2] / "docs" / "receipts" / "frontier_ssm_benchmark_receipt.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("=== PRIME FRONTIER SSM 6-ARM + ABLATION BENCHMARK ===")
    print(f"science_sha256: {report['science_sha256']}")
    print(
        f"{'Variant':32} | {'TaskA R2':>8} | {'QuadAcc':>7} | {'TaskB R2':>8} | "
        f"{'TaskC R2':>8} | {'Silence%':>8} | {'us/step':>7}"
    )
    print("-" * 98)
    for name, row in report["variants"].items():
        ta = row["task_a_phase_tracking"]
        tb = row["task_b_chiral_clutter"]
        tc = row["task_c_untagged_helicity"]
        sil = 0.5 * (ta["spike_silence_pct"] + tb["spike_silence_pct"])
        print(
            f"{name:32} | {ta['heldout_r2']:8.4f} | {ta['quadrant_accuracy']:7.4f} | "
            f"{tb['heldout_r2']:8.4f} | {tc['heldout_r2']:8.4f} | {sil:7.2f}% | {row['timing_us_per_step']:7.3f}"
        )
    cert = report["bank1_gene_certificate"]
    print(
        f"Bank-1 Gene: {cert['gene_id']} integrity={cert['integrity_ok']} "
        f"rho_Q={cert['rho_Q']} h10_err={cert['h10_power_error']:.2e}"
    )
    print(f"Receipt saved -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
