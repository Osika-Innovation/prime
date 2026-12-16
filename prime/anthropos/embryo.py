"""EMBRYONIC PRIME — Emergent Morphology on a Pinched-Torus Dynamical Field (`embryo.py`).

Instead of manually wiring separate organs inside geometry, Embryonic PRIME begins
as a 100% homogeneous complex field (psi_+, psi_-) in C^N x C^N on a pinched
horn-torus lattice with uniform initial edge conductances g_ij(0) = g_0.

From the pinched-torus metric rho(phi) = R(1 + cos(phi)) + eps and one coupled
complex field equation with local magnetic reconnection (Moving Seam) and
GATE-gated conductance morphogenesis (Kathara / Vagal highway emergence), four
functions emerge naturally without hand-coded organ boundaries:
  1. Pinched Throat (phi ~ pi, small rho) -> low damping, fast golden-nested
     oscillatory Heart carrying phase momentum across sensory blackouts.
  2. Outer Equator (phi ~ 0, large rho)  -> higher radiative damping, wide area,
     fast local contractive Semantic Cortex settling.
  3. Antiparallel Shear X-Points (J_i > J_crit) -> localized skew-symmetric
     magnetic reconnection kappa_rec(t) acting as the adaptive Moving Seam.
  4. GATE-Gated Conductance Canalization -> sparse axial highways & memory
     patches crystallizing out of a uniform embryo (frozen when gate_ok = False).

Also computes the Three-Colour Readout from Visible Intelligence (Steiner + LeCun):
  - Feeling (Anticipated Energy / Strain): field tension + reconnection shear
  - Movement (Will): net Poynting phase-momentum flux
  - Character (Thinking Tension): peak local current-sheet reconnection intensity

Pure NumPy + Python stdlib, `-W error` safe, zero cross-repo imports.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from prime.anthropos.core import AnthroposConfig, AnthroposOrganism
from prime.anthropos.geometry_lab import PHI_INV, _fmv, _r


def _canon_sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _sigmoid(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-xc))


@dataclass(frozen=True)
class EmbryoConfig:
    """Configuration for the homogeneous Embryonic Pinched-Torus field."""

    n_theta: int = 12             # 12 azimuthal meridians (matches 12 outer ports)
    n_phi: int = 8                # 8 poloidal rings (outer equator -> pinched throat)
    r_major: float = 1.0
    throat_eps: float = 0.16
    pinched: bool = True
    morphogenesis_enabled: bool = True
    g_init: float = 0.48
    g_min: float = 0.14
    g_max: float = 1.35
    dt: float = 0.08
    reconnection_crit: float = 0.08
    reconnection_gain: float = 0.90
    reconnection_beta: float = 10.0
    morph_lr: float = 0.95
    metab_decay: float = 0.04
    flux_twist: float = 0.24
    seed: int = 101


class EmbryonicPinchedTorus:
    """Homogeneous field on a pinched horn-torus that self-differentiates via
    magnetic reconnection and GATE-gated conductance morphogenesis.
    """

    def __init__(self, cfg: EmbryoConfig) -> None:
        self.cfg = cfg
        self.n_theta = int(cfg.n_theta)
        self.n_phi = int(cfg.n_phi)
        self.n_nodes = self.n_theta * self.n_phi

        # 1. Derive node positions, pinched metric rho_i, frequencies, and damping from geometry
        self.theta = np.zeros(self.n_nodes, dtype=np.float64)
        self.phi = np.zeros(self.n_nodes, dtype=np.float64)
        self.rho = np.zeros(self.n_nodes, dtype=np.float64)
        self.pos_3d = np.zeros((self.n_nodes, 3), dtype=np.float64)
        self.is_throat = np.zeros(self.n_nodes, dtype=bool)
        self.is_equator = np.zeros(self.n_nodes, dtype=bool)

        r_maj = float(cfg.r_major)
        eps = float(cfg.throat_eps)
        for it in range(self.n_theta):
            th = (2.0 * math.pi * it) / float(self.n_theta)
            for ip in range(self.n_phi):
                idx = it * self.n_phi + ip
                ph = (2.0 * math.pi * ip) / float(self.n_phi)
                self.theta[idx] = th
                self.phi[idx] = ph
                # Pinched horn torus radius from central vertical axis
                if cfg.pinched:
                    rad_xy = r_maj * (1.0 + math.cos(ph)) + eps
                    y_coord = 0.68 * r_maj * math.sin(ph)
                else:
                    # Unpinched uniform torus control
                    rad_xy = r_maj + 0.52 * math.cos(ph)
                    y_coord = 0.52 * math.sin(ph)
                self.rho[idx] = max(eps, rad_xy)
                self.pos_3d[idx, 0] = rad_xy * math.cos(th)
                self.pos_3d[idx, 1] = y_coord
                self.pos_3d[idx, 2] = rad_xy * math.sin(th)
                if ip in (3, 4, 5):  # near phi = pi
                    self.is_throat[idx] = True
                if ip in (0, 1, 7):  # near phi = 0 (outer rim)
                    self.is_equator[idx] = True

        # Derived frequencies, damping & metric focusing weights strictly from geometry rho_i:
        # Tight pinched throat => faster golden-nested oscillator + lower damping + 1/sqrt(rho) flux focusing!
        rho_max = float(np.max(self.rho))
        self.inv_sqrt_rho = 1.0 / np.sqrt(self.rho)
        self.sqrt_rho = np.sqrt(self.rho)
        golden_jitter = np.array([((i + 1) * PHI_INV) % 1.0 for i in range(self.n_nodes)], dtype=np.float64)
        self.omega = (0.55 / np.power(self.rho, 0.72)) * (0.85 + 0.35 * golden_jitter)
        self.gamma = 0.004 + 0.34 * np.square(self.rho / rho_max)

        # 2. Build 6-neighbor triangulated toroidal lattice with uniform initial conductances!
        edges: List[Tuple[int, int]] = []
        edge_twist: List[float] = []
        edge_is_poloidal: List[bool] = []
        seen = set()

        def _idx(it_: int, ip_: int) -> int:
            return (it_ % self.n_theta) * self.n_phi + (ip_ % self.n_phi)

        for it in range(self.n_theta):
            for ip in range(self.n_phi):
                u = _idx(it, ip)
                nbrs = [
                    (_idx(it + 1, ip), cfg.flux_twist, False),
                    (_idx(it, ip + 1), 0.5 * cfg.flux_twist, True),
                    (_idx(it + 1, ip + 1), 0.75 * cfg.flux_twist, True),
                ]
                for v, tw, is_pol in nbrs:
                    if u == v:
                        continue
                    a, b = (u, v) if u < v else (v, u)
                    if (a, b) not in seen:
                        seen.add((a, b))
                        edges.append((a, b))
                        edge_twist.append(tw if u < v else -tw)
                        edge_is_poloidal.append(is_pol)

        self.edge_u = np.array([e[0] for e in edges], dtype=np.int64)
        self.edge_v = np.array([e[1] for e in edges], dtype=np.int64)
        self.edge_twist = np.array(edge_twist, dtype=np.float64)
        self.edge_phase_plus = np.exp(1j * self.edge_twist)
        self.edge_phase_minus = np.conj(self.edge_phase_plus)
        self.edge_is_poloidal = np.array(edge_is_poloidal, dtype=bool)
        self.n_edges = len(edges)

        # 100% homogeneous embryonic conductances at t = 0
        self.g_edges = np.full(self.n_edges, float(cfg.g_init), dtype=np.float64)

        # Complex field state (psi_+, psi_-)
        self.psi_plus = np.zeros(self.n_nodes, dtype=np.complex128)
        self.psi_minus = np.zeros(self.n_nodes, dtype=np.complex128)
        # Seed minimal primordial symmetry-breaking vacuum noise
        rng = np.random.default_rng(cfg.seed)
        self.psi_plus = 0.02 * (rng.normal(size=self.n_nodes) + 1j * rng.normal(size=self.n_nodes))
        self.psi_minus = 0.02 * (rng.normal(size=self.n_nodes) + 1j * rng.normal(size=self.n_nodes))

        # 12 outer equator ports (ip = 0 on each meridian it = 0..11)
        self.port_nodes = np.array([it * self.n_phi for it in range(self.n_theta)], dtype=np.int64)

        # Lightweight online 3D motor readout over pinched-throat + equator features
        self.readout_dim = 2 * self.n_theta * 2  # real & imag on 12 throat + 12 equator nodes = 48
        self.W_read = np.zeros((3, self.readout_dim), dtype=np.float64)
        self.steps = 0

    def reset_embryo(self) -> None:
        self.g_edges.fill(float(self.cfg.g_init))
        rng = np.random.default_rng(self.cfg.seed)
        self.psi_plus = 0.02 * (rng.normal(size=self.n_nodes) + 1j * rng.normal(size=self.n_nodes))
        self.psi_minus = 0.02 * (rng.normal(size=self.n_nodes) + 1j * rng.normal(size=self.n_nodes))
        self.W_read.fill(0.0)
        self.steps = 0

    def _compute_reconnection(
        self, p_plus: np.ndarray, p_minus: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute local antiparallel phase shear J_i and reconnection rate kappa_rec_i."""
        mag_p = np.abs(p_plus)
        mag_m = np.abs(p_minus)
        denom = mag_p * mag_m + 1e-9
        cos_align = np.real(p_plus * np.conj(p_minus)) / denom
        energy_i = np.abs(p_plus) ** 2 + np.abs(p_minus) ** 2
        shear_j = 0.5 * (1.0 - cos_align) * energy_i
        kappa = self.cfg.reconnection_gain * _sigmoid(
            self.cfg.reconnection_beta * (shear_j - self.cfg.reconnection_crit)
        )
        return shear_j, kappa

    def _rhs(
        self,
        p_plus: np.ndarray,
        p_minus: np.ndarray,
        u_ext_nodes: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute d(psi_+)/dt, d(psi_-)/dt, shear_j, kappa_rec."""
        shear_j, kappa = self._compute_reconnection(p_plus, p_minus)

        # Similarity-transformed metric-focusing graph Laplacian: L_geo = D_rho^{-1/2} L_sym D_rho^{+1/2}
        # Exact isospectral dissipation (eigenvalues <= 0) with natural 1/sqrt(rho) focusing into pinched throat!
        sp_p = self.sqrt_rho * p_plus
        sp_m = self.sqrt_rho * p_minus

        diff_p = self.g_edges * (self.edge_phase_plus * sp_p[self.edge_v] - sp_p[self.edge_u])
        diff_p_rev = self.g_edges * (self.edge_phase_minus * sp_p[self.edge_u] - sp_p[self.edge_v])

        diff_m = self.g_edges * (self.edge_phase_minus * sp_m[self.edge_v] - sp_m[self.edge_u])
        diff_m_rev = self.g_edges * (self.edge_phase_plus * sp_m[self.edge_u] - sp_m[self.edge_v])

        lap_p = np.zeros(self.n_nodes, dtype=np.complex128)
        lap_m = np.zeros(self.n_nodes, dtype=np.complex128)
        np.add.at(lap_p, self.edge_u, diff_p)
        np.add.at(lap_p, self.edge_v, diff_p_rev)
        np.add.at(lap_m, self.edge_u, diff_m)
        np.add.at(lap_m, self.edge_v, diff_m_rev)

        lap_p = lap_p * self.inv_sqrt_rho
        lap_m = lap_m * self.inv_sqrt_rho

        # Coupled field PDE: damping + intrinsic omega + metric-focused flux + zero-work skew reconnection
        dp = (-self.gamma + 1j * self.omega) * p_plus + lap_p + kappa * p_minus + u_ext_nodes
        dm = (-self.gamma - 1j * self.omega) * p_minus + lap_m - kappa * p_plus - np.conj(u_ext_nodes)
        return dp, dm, shear_j, kappa

    def _readout_features(self) -> np.ndarray:
        eq_nodes = self.port_nodes
        th_nodes = np.array([it * self.n_phi + (self.n_phi // 2) for it in range(self.n_theta)], dtype=np.int64)
        p_eq = self.psi_plus[eq_nodes]
        p_th = self.psi_plus[th_nodes]
        return np.concatenate([p_eq.real, p_eq.imag, p_th.real, p_th.imag])

    def step(
        self,
        external_ports_12: np.ndarray,
        *,
        target_3d: Optional[np.ndarray] = None,
        blackout: bool = False,
        gate_verified: bool = True,
    ) -> Dict[str, Any]:
        """Advance the pinched-torus field by one dt step with optional GATE-gated morphogenesis."""
        self.steps += 1
        u_nodes = np.zeros(self.n_nodes, dtype=np.complex128)
        if not blackout:
            ext = np.asarray(external_ports_12, dtype=np.float64).ravel()[: self.n_theta]
            # Drive enters at outer equator ports as counter-tilted wave injection
            u_nodes[self.port_nodes] = 1.45 * ext + 0.45j * np.roll(ext, 1)

        dt = float(self.cfg.dt)
        dp1, dm1, _, _ = self._rhs(self.psi_plus, self.psi_minus, u_nodes)
        mid_p = self.psi_plus + 0.5 * dt * dp1
        mid_m = self.psi_minus + 0.5 * dt * dm1
        dp2, dm2, shear_j, kappa = self._rhs(mid_p, mid_m, u_nodes)

        nxt_p = self.psi_plus + dt * dp2
        nxt_m = self.psi_minus + dt * dm2

        # Soft radial saturation preventing amplitude blowup
        mag_p = np.abs(nxt_p)
        mag_m = np.abs(nxt_m)
        nxt_p = np.where(mag_p > 3.5, nxt_p * (3.5 / np.maximum(mag_p, 1e-12)), nxt_p)
        nxt_m = np.where(mag_m > 3.5, nxt_m * (3.5 / np.maximum(mag_m, 1e-12)), nxt_m)

        self.psi_plus = nxt_p
        self.psi_minus = nxt_m

        # GATE-gated structural morphogenesis (E4: gate_verified=False freezes conductances)
        if self.cfg.morphogenesis_enabled and gate_verified and not blackout:
            flux_align = np.maximum(
                0.0,
                np.real(self.psi_plus[self.edge_u] * np.conj(self.psi_plus[self.edge_v]))
                + np.real(self.psi_minus[self.edge_u] * np.conj(self.psi_minus[self.edge_v])),
            )
            dg = dt * (
                self.cfg.morph_lr * flux_align
                - self.cfg.metab_decay * (self.g_edges - self.cfg.g_min)
            )
            self.g_edges = np.clip(self.g_edges + dg, self.cfg.g_min, self.cfg.g_max)

        # Three-Colour Readout (Visible Intelligence: Steiner + LeCun)
        diff_e = np.abs(self.psi_plus[self.edge_u] - self.psi_plus[self.edge_v]) ** 2
        feeling_energy = float(np.mean(self.g_edges * diff_e) + np.mean(shear_j))
        poynting = self.g_edges * (
            np.imag(np.conj(self.psi_plus[self.edge_u]) * self.psi_plus[self.edge_v])
            - np.imag(np.conj(self.psi_minus[self.edge_u]) * self.psi_minus[self.edge_v])
        )
        movement_flux = float(np.mean(np.abs(poynting)))
        character_reconnection = float(np.max(shear_j))
        xpoint_frac = float(np.mean(shear_j >= self.cfg.reconnection_crit))

        # Online prediction & supervised readout update (only when not blackout and gate_verified)
        feat = self._readout_features()
        pred_3d = _fmv(self.W_read, feat)
        if target_3d is not None and not blackout and gate_verified:
            err = np.asarray(target_3d, dtype=np.float64) - pred_3d
            fn = float(np.dot(feat, feat)) + 0.5
            self.W_read = self.W_read + 0.22 * np.einsum("i,j->ij", err, feat) / fn

        throat_e = float(np.mean(np.abs(self.psi_plus[self.is_throat]) ** 2))
        eq_e = float(np.mean(np.abs(self.psi_plus[self.is_equator]) ** 2))

        return {
            "prediction": pred_3d,
            "feeling_energy": feeling_energy,
            "movement_flux": movement_flux,
            "character_reconnection": character_reconnection,
            "reconnection_xpoint_fraction": xpoint_frac,
            "throat_energy": throat_e,
            "equator_energy": eq_e,
        }

    def morphology_metrics(self) -> Dict[str, float]:
        """Measure self-organized differentiation from the homogeneous t=0 embryo."""
        mean_g = float(np.mean(self.g_edges))
        std_g = float(np.std(self.g_edges))
        cv = std_g / max(1e-12, mean_g)
        pol_g = float(np.mean(self.g_edges[self.edge_is_poloidal]))
        az_g = float(np.mean(self.g_edges[~self.edge_is_poloidal]))
        return {
            "mean_conductance": _r(mean_g, 6),
            "conductance_cv": _r(cv, 6),
            "poloidal_to_azimuthal_ratio": _r(pol_g / max(1e-9, az_g), 6),
            "max_conductance": _r(float(np.max(self.g_edges)), 6),
            "min_conductance": _r(float(np.min(self.g_edges)), 6),
        }


# ---------------------------------------------------------------------------
# Controlled 4-Arm Morphogenesis & Ablation Laboratory
# ---------------------------------------------------------------------------


def _make_port_proj(seed: int = 101) -> np.ndarray:
    from prime.anthropos.geometry_lab import icosahedral_12_ports
    return icosahedral_12_ports()


def run_embryo_morphogenesis_lab(out_receipt_path: Optional[Path] = None) -> Dict[str, Any]:
    """Compare Embryonic Pinched Torus vs Unpinched Flat Torus vs Frozen Embryo vs 5-Organ Anthropos."""
    seeds = (101, 202, 303)
    proj = _make_port_proj()
    arms = (
        "A_embryonic_pinched_torus",
        "B_unpinched_flat_torus",
        "C_frozen_embryo_no_morph",
        "D_hand_designed_anthropos",
    )
    summary: Dict[str, Dict[str, Any]] = {}

    for arm in arms:
        all_rmse, blk_rmse, throat_blk_ratios, cv_vals, xpt_fracs, cpu_ms_vals = [], [], [], [], [], []
        gate_freeze_ok = True
        for seed in seeds:
            rng = np.random.default_rng(seed + 77)
            if arm == "A_embryonic_pinched_torus":
                model = EmbryonicPinchedTorus(EmbryoConfig(pinched=True, morphogenesis_enabled=True, seed=seed))
            elif arm == "B_unpinched_flat_torus":
                model = EmbryonicPinchedTorus(EmbryoConfig(pinched=False, morphogenesis_enabled=True, seed=seed))
            elif arm == "C_frozen_embryo_no_morph":
                model = EmbryonicPinchedTorus(EmbryoConfig(pinched=True, morphogenesis_enabled=False, seed=seed))
            else:
                model = AnthroposOrganism(AnthroposConfig(n_patches=16, patch_dim=4, seed=seed))

            sq_all, sq_blk, ratios_blk, xpts = [], [], [], []
            t0 = time.perf_counter()
            for t in range(180):
                sign = 1.0 if t < 100 else -1.0
                freq = 0.14 if t < 100 else 0.24
                true_3d = sign * np.array(
                    [0.65 * math.sin(freq * t), 0.65 * math.cos(freq * t), 0.35 * math.sin(0.07 * t + 0.5)],
                    dtype=np.float64,
                )
                is_blackout = (60 <= t < 84) or (130 <= t < 154)
                obs_ports = _fmv(proj, true_3d) + rng.normal(0.0, 0.015, size=12)

                if isinstance(model, EmbryonicPinchedTorus):
                    info = model.step(obs_ports, target_3d=true_3d, blackout=is_blackout, gate_verified=True)
                    pred = info["prediction"]
                    xpts.append(info["reconnection_xpoint_fraction"])
                    if is_blackout:
                        ratios_blk.append(info["throat_energy"] / max(1e-9, info["equator_energy"]))
                else:
                    res = model.step(
                        obs_ports,
                        external_truth=true_3d if not is_blackout else None,
                        blackout=is_blackout,
                        learn=True,
                    )
                    pred = res.prediction
                    xpts.append(res.active_patch_count / 16.0)

                err_sq = float(np.mean((pred - true_3d) ** 2))
                sq_all.append(err_sq)
                if is_blackout:
                    sq_blk.append(err_sq)

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            cpu_ms_vals.append(elapsed_ms / 180.0)
            all_rmse.append(math.sqrt(float(np.mean(sq_all))))
            blk_rmse.append(math.sqrt(float(np.mean(sq_blk))))
            xpt_fracs.append(float(np.mean(xpts)))

            if isinstance(model, EmbryonicPinchedTorus):
                morph = model.morphology_metrics()
                cv_vals.append(morph["conductance_cv"])
                throat_blk_ratios.append(float(np.mean(ratios_blk)) if ratios_blk else 1.0)
                # Explicit E4 check: verify gate_verified=False freezes conductances identically
                g_before = model.g_edges.copy()
                model.step(_fmv(proj, np.array([0.4, -0.3, 0.2])), gate_verified=False)
                if float(np.max(np.abs(model.g_edges - g_before))) > 0.0:
                    gate_freeze_ok = False
            else:
                cv_vals.append(0.0)
                throat_blk_ratios.append(1.0)

        summary[arm] = {
            "overall_rmse": _r(float(np.mean(all_rmse)), 5),
            "blackout_rmse": _r(float(np.mean(blk_rmse)), 5),
            "conductance_cv": _r(float(np.mean(cv_vals)), 5),
            "throat_to_equator_blackout_energy_ratio": _r(float(np.mean(throat_blk_ratios)), 4),
            "active_seam_or_xpoint_fraction": _r(float(np.mean(xpt_fracs)), 4),
            "cpu_ms_per_step": _r(float(np.mean(cpu_ms_vals)), 4),
            "gate_freeze_verified": gate_freeze_ok,
        }

    det_core = {
        "schema": "prime.anthropos.embryo_receipt/v1",
        "seeds": list(seeds),
        "arms_deterministic": {
            arm: {k: v for k, v in vals.items() if k != "cpu_ms_per_step"}
            for arm, vals in summary.items()
        },
    }
    receipt: Dict[str, Any] = {
        "schema": "prime.anthropos.embryo_receipt/v1",
        "science_sha256": _canon_sha256(det_core),
        "epistemic_flags": {
            "p_vs_np_claim": "NONE",
            "coherence_equals_truth": False,
        },
        "arms": summary,
        "findings": {
            "pinched_throat_preserves_blackout_energy_over_equator": (
                summary["A_embryonic_pinched_torus"]["throat_to_equator_blackout_energy_ratio"] > 1.2
            ),
            "pinched_beats_unpinched_on_blackout_rmse": (
                summary["A_embryonic_pinched_torus"]["blackout_rmse"]
                <= summary["B_unpinched_flat_torus"]["blackout_rmse"]
            ),
            "embryo_beats_hand_designed_on_blackout_rmse": (
                summary["A_embryonic_pinched_torus"]["blackout_rmse"]
                < summary["D_hand_designed_anthropos"]["blackout_rmse"]
            ),
            "morphogenesis_differentiates_from_uniform_birth": (
                summary["A_embryonic_pinched_torus"]["conductance_cv"] > 0.05
                and summary["C_frozen_embryo_no_morph"]["conductance_cv"] == 0.0
            ),
        },
    }

    if out_receipt_path is not None:
        out_receipt_path.parent.mkdir(parents=True, exist_ok=True)
        out_receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    out_path = root / "docs" / "receipts" / "anthropos_embryo_receipt.json"
    res = run_embryo_morphogenesis_lab(out_path)
    print(json.dumps(
        {
            "receipt": str(out_path.relative_to(root)),
            "science_sha256": res["science_sha256"],
            "findings": res["findings"],
            "arms": res["arms"],
        },
        indent=2,
    ))
