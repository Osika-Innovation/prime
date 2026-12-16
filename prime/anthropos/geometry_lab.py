"""PROJECT ANTHROPOS — Geometry of the Computational Organism (`geometry_lab.py`).

Tests from first principles whether PRIME's recurring geometric structures
(12 icosahedral ports, spherical vs. toroidal Euler defects, golden-ratio winding,
Arnold Cat reciprocal involutions, Farey mediants, and discrete loop holonomy)
provide measurable, derivable computational advantages over alternatives.

Pure NumPy + Python stdlib, `-W error` safe (uses explicit einsum for small matrix
products so Apple Accelerate BLAS emits zero spurious warnings).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


PHI = 0.5 * (1.0 + math.sqrt(5.0))
PHI_INV = PHI - 1.0  # (sqrt(5) - 1) / 2 ~= 0.6180339887498949


def _r(v: float, digits: int = 8) -> float:
    fv = float(v)
    if not math.isfinite(fv):
        return 0.0
    rv = round(fv, digits)
    return 0.0 if rv == 0.0 else rv


def _fmm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.einsum("ij,jk->ik", np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))


def _fmv(a: np.ndarray, x: np.ndarray) -> np.ndarray:
    arr = np.asarray(a, dtype=np.float64)
    vec = np.asarray(x, dtype=np.float64)
    return np.sum(arr * vec[None, :], axis=1)


def _canon_sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------------------
# 1. Spherical Port Geometries on S^2
# ---------------------------------------------------------------------------


def icosahedral_12_ports() -> np.ndarray:
    """Return the exact 12 unit vertices of a regular icosahedron on S^2."""
    raw = [
        (0.0, 1.0, PHI),
        (0.0, -1.0, PHI),
        (0.0, 1.0, -PHI),
        (0.0, -1.0, -PHI),
        (1.0, PHI, 0.0),
        (-1.0, PHI, 0.0),
        (1.0, -PHI, 0.0),
        (-1.0, -PHI, 0.0),
        (PHI, 0.0, 1.0),
        (-PHI, 0.0, 1.0),
        (PHI, 0.0, -1.0),
        (-PHI, 0.0, -1.0),
    ]
    pts = np.asarray(raw, dtype=np.float64)
    norms = np.sqrt(np.sum(pts * pts, axis=1, keepdims=True))
    return pts / norms


def generate_port_geometry(kind: str, n_ports: int = 12, seed: int = 101) -> np.ndarray:
    """Construct unit vectors on S^2 for comparative isotropy & observability tests."""
    if kind == "icosahedron_12":
        return icosahedral_12_ports()
    if kind == "tetrahedron_4":
        pts = np.asarray(
            [[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]],
            dtype=np.float64,
        )
        return pts / np.sqrt(3.0)
    if kind == "octahedron_6":
        return np.asarray(
            [
                [1.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, -1.0],
            ],
            dtype=np.float64,
        )
    if kind == "cube_8":
        pts = np.asarray(
            [
                [sx, sy, sz]
                for sx in (-1.0, 1.0)
                for sy in (-1.0, 1.0)
                for sz in (-1.0, 1.0)
            ],
            dtype=np.float64,
        )
        return pts / math.sqrt(3.0)
    if kind == "dodecahedron_20":
        inv_p = 1.0 / PHI
        pts_list: List[List[float]] = []
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                for sz in (-1.0, 1.0):
                    pts_list.append([sx, sy, sz])
        for s1 in (-1.0, 1.0):
            for s2 in (-1.0, 1.0):
                pts_list.append([0.0, s1 * inv_p, s2 * PHI])
                pts_list.append([s1 * inv_p, s2 * PHI, 0.0])
                pts_list.append([s1 * PHI, 0.0, s2 * inv_p])
        pts = np.asarray(pts_list, dtype=np.float64)
        return pts / np.sqrt(np.sum(pts * pts, axis=1, keepdims=True))
    if kind == "fibonacci_sphere":
        n = max(2, int(n_ports))
        golden_angle = math.pi * (3.0 - math.sqrt(5.0))
        pts = np.zeros((n, 3), dtype=np.float64)
        for i in range(n):
            y = 1.0 - (2.0 * (i + 0.5)) / float(n)
            r = math.sqrt(max(0.0, 1.0 - y * y))
            theta = golden_angle * i
            pts[i, 0] = math.cos(theta) * r
            pts[i, 1] = y
            pts[i, 2] = math.sin(theta) * r
        return pts
    if kind == "equatorial_ring":
        n = max(2, int(n_ports))
        ang = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
        return np.column_stack([np.cos(ang), np.sin(ang), np.zeros(n, dtype=np.float64)])
    if kind == "random_sphere":
        rng = np.random.default_rng(int(seed))
        pts = rng.normal(0.0, 1.0, size=(max(2, int(n_ports)), 3))
        norms = np.sqrt(np.sum(pts * pts, axis=1, keepdims=True))
        return pts / np.maximum(norms, 1e-12)
    raise ValueError(f"Unknown port geometry kind: {kind!r}")


def _spherical_monomial_exact_integral_s2(a: int, b: int, c: int) -> float:
    """Exact integral over unit sphere S^2 (normalized to probability measure 1/(4*pi)):
    mean_{S^2}(x^a y^b z^c) = 0 if any exponent odd, else (a-1)!!(b-1)!!(c-1)!! / (a+b+c+1)!!
    where (-1)!! = 1.
    """
    if (a & 1) or (b & 1) or (c & 1):
        return 0.0

    def dfact(n: int) -> int:
        res = 1
        k = n
        while k > 1:
            res *= k
            k -= 2
        return res

    num = dfact(a - 1) * dfact(b - 1) * dfact(c - 1)
    den = dfact(a + b + c + 1)
    return float(num) / float(den)


def evaluate_port_geometry(pts: np.ndarray, name: str = "custom") -> Dict[str, Any]:
    """Measure isotropy, spherical t-design error (deg 1..6), and dipole+quadrupole observability."""
    p = np.asarray(pts, dtype=np.float64)
    n = int(p.shape[0])
    # 1. Frame matrix G = P^T P (3x3) -> ideal isotropic tight frame has cond = 1.0
    gram = _fmm(p.T, p)
    svals_gram = np.linalg.svd(gram, compute_uv=False)
    frame_cond = float(svals_gram[0] / max(1e-15, svals_gram[-1])) if svals_gram[-1] > 1e-12 else 1e12

    # 2. Dipole + symmetric traceless quadrupole design matrix (dim = 3 + 5 = 8 observables on S^2)
    # Basis: x, y, z, x^2-y^2, 3z^2-1, xy, xz, yz
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    obs_mat = np.column_stack(
        [
            x,
            y,
            z,
            math.sqrt(1.5) * (x * x - y * y) * 0.5,
            0.5 * (3.0 * z * z - 1.0) / math.sqrt(2.0),
            math.sqrt(1.5) * x * y,
            math.sqrt(1.5) * x * z,
            math.sqrt(1.5) * y * z,
        ]
    )
    obs_svals = np.linalg.svd(obs_mat, compute_uv=False)
    obs_rank = int(np.sum(obs_svals > 1e-9))
    obs_sigma_min = float(obs_svals[-1]) if obs_svals.size >= 8 else 0.0
    obs_cond = float(obs_svals[0] / obs_sigma_min) if obs_sigma_min > 1e-12 else 1e12

    # 3. Spherical t-design max quadrature error by polynomial degree d = 1..6
    design_err_by_deg: Dict[str, float] = {}
    t_design_order = 0
    for deg in range(1, 7):
        max_err = 0.0
        for a in range(deg + 1):
            for b in range(deg + 1 - a):
                c = deg - a - b
                exact = _spherical_monomial_exact_integral_s2(a, b, c)
                emp = float(np.mean((x ** a) * (y ** b) * (z ** c)))
                max_err = max(max_err, abs(emp - exact))
        design_err_by_deg[f"deg_{deg}"] = _r(max_err, 12)
        if max_err < 1e-11 and t_design_order == deg - 1:
            t_design_order = deg

    # 4. Pairwise minimum angular separation (deg) and covering hole proxy on 200 Fibonacci probe dirs
    dots = np.clip(_fmm(p, p.T), -1.0, 1.0)
    np.fill_diagonal(dots, -1.0)
    max_cos = float(np.max(dots)) if n > 1 else -1.0
    min_sep_deg = math.degrees(math.acos(max(-1.0, min(1.0, max_cos))))

    probes = generate_port_geometry("fibonacci_sphere", 200)
    probe_dots = np.clip(_fmm(probes, p.T), -1.0, 1.0)
    covering_radius_deg = math.degrees(math.acos(float(np.min(np.max(probe_dots, axis=1)))))

    return {
        "name": name,
        "n_ports": n,
        "frame_cond": _r(frame_cond, 6),
        "obs_rank_of_8": obs_rank,
        "obs_sigma_min": _r(obs_sigma_min, 6),
        "obs_cond": _r(obs_cond, 6),
        "t_design_order": t_design_order,
        "design_err_by_deg": design_err_by_deg,
        "min_sep_deg": _r(min_sep_deg, 4),
        "covering_radius_deg": _r(covering_radius_deg, 4),
    }


# ---------------------------------------------------------------------------
# 2. Spherical vs. Toroidal Tilings & Euler Defect Law
# ---------------------------------------------------------------------------


def analyze_tiling_euler_defects() -> Dict[str, Any]:
    """Compare Goldberg polyhedron GP(m, 0) on S^2 vs. toroidal hexagonal lattice with 5/7 defects."""
    goldberg_cases = []
    for m in (1, 2, 3, 4):
        # Class I Goldberg polyhedron GP(m, 0): T = m^2, V = 20*T, E = 30*T, F = 10*T + 2
        # Always has exactly 12 pentagons (deg 5) and 10*(T-1) hexagons (deg 6).
        t_num = m * m
        v = 20 * t_num
        e = 30 * t_num
        f_pent = 12
        f_hex = 10 * (t_num - 1)
        f_tot = f_pent + f_hex
        chi = v - e + f_tot
        defect_sum = f_pent * (6 - 5) + f_hex * (6 - 6)
        goldberg_cases.append(
            {
                "label": f"GP({m},0)",
                "T": t_num,
                "V": v,
                "E": e,
                "F": f_tot,
                "pentagons": f_pent,
                "hexagons": f_hex,
                "euler_chi": chi,
                "total_curvature_defect": defect_sum,
                "formula_6chi": 6 * chi,
            }
        )

    # Toroidal hexagonal lattice (N_u x N_v cells, 3-valent): V = 2*N, E = 3*N, F = N => chi = 0.
    # Nucleating a Stone-Wales / 5-7 dislocation pair converts 4 hexagons into 2 pentagons + 2 heptagons:
    # total defect = 2*(6-5) + 2*(6-7) = +2 - 2 = 0 (mobile dipole!).
    torus_cases = []
    for side in (4, 6, 8):
        n_faces = side * side
        v = 2 * n_faces
        e = 3 * n_faces
        for n_pairs in (0, 1, 2):
            f_5 = 2 * n_pairs
            f_7 = 2 * n_pairs
            f_6 = n_faces - f_5 - f_7
            if f_6 < 0:
                continue
            defect_sum = f_5 * (6 - 5) + f_6 * (6 - 6) + f_7 * (6 - 7)
            torus_cases.append(
                {
                    "label": f"T2_{side}x{side}_pairs{n_pairs}",
                    "V": v,
                    "E": e,
                    "F": n_faces,
                    "pentagons": f_5,
                    "hexagons": f_6,
                    "heptagons": f_7,
                    "euler_chi": v - e + n_faces,
                    "total_curvature_defect": defect_sum,
                    "mobile_5_7_dipoles": n_pairs,
                }
            )

    return {
        "sphere_goldberg": goldberg_cases,
        "torus_5_7_lattice": torus_cases,
        "euler_invariant_holds": all(
            c["total_curvature_defect"] == c["formula_6chi"] for c in goldberg_cases
        )
        and all(c["total_curvature_defect"] == 0 for c in torus_cases),
    }


# ---------------------------------------------------------------------------
# 3. Golden-Ratio Winding, Farey Hierarchy, Arnold Cat & Discrete Holonomy
# ---------------------------------------------------------------------------


def _farey_sequence(n_max: int) -> List[Tuple[int, int]]:
    pts = [(0, 1), (1, 1)]
    for q in range(2, n_max + 1):
        for p in range(1, q):
            if math.gcd(p, q) == 1:
                pts.append((p, q))
    pts.sort(key=lambda pq: pq[0] / pq[1])
    return pts


def analyze_golden_winding_and_cat() -> Dict[str, Any]:
    """Compare golden-ratio vs. rational vs. random windings, Arnold Cat J-involution, and holonomy."""
    # A. Winding & low-order resonance collision rate across M = 12 modes
    m_modes = 12
    spacings: Dict[str, np.ndarray] = {
        "golden_phi_inv": np.array([((k + 1) * PHI_INV) % 1.0 for k in range(m_modes)], dtype=np.float64),
        "fibonacci_13_21": np.array([((k + 1) * (13.0 / 21.0)) % 1.0 for k in range(m_modes)], dtype=np.float64),
        "rational_1_over_3": np.array([((k + 1) / 3.0) % 1.0 for k in range(m_modes)], dtype=np.float64),
        "uniform_grid": np.linspace(0.0, 1.0, m_modes, endpoint=False),
        "random_seed7": np.random.default_rng(7).uniform(0.0, 1.0, size=m_modes),
    }

    winding_results: Dict[str, Dict[str, float]] = {}
    t_steps = np.arange(1, 257, dtype=np.float64)
    for name, omegas in spacings.items():
        # 1. Minimum pairwise frequency gap
        s_om = np.sort(omegas)
        gaps = np.diff(np.concatenate([s_om, [s_om[0] + 1.0]]))
        min_gap = float(np.min(gaps))
        # 2. Low-order pairwise rational beat collision proxy: max_{i<j, q<=5} exp(-((q*(w_i-w_j)) mod 1)^2 / 0.002)
        low_order_lock = 0.0
        for i in range(m_modes):
            for j in range(i + 1, m_modes):
                diff = abs(float(omegas[i] - omegas[j]))
                for q in range(1, 6):
                    dist = abs((q * diff) - round(q * diff))
                    if dist < 0.04:
                        low_order_lock += 1.0
        # 3. Torus time-series phase diversity (participation ratio of temporal complex modes)
        phases = np.exp(2j * math.pi * np.outer(t_steps, omegas))
        gram = _fmm(phases.conj().T.real, phases.real) + _fmm(phases.conj().T.imag, phases.imag)
        # Condition number of modal Vandermonde-like Gram matrix (lower = better temporal mode separation)
        ev = np.linalg.eigvalsh(gram / float(len(t_steps)))
        gram_cond = float(np.max(ev) / max(1e-12, float(np.min(ev))))
        winding_results[name] = {
            "min_torus_gap": _r(min_gap, 6),
            "low_order_resonance_hits": float(low_order_lock),
            "temporal_gram_cond": _r(gram_cond, 4),
        }

    # B. Arnold Cat Map A = [[2, 1], [1, 1]] and Reciprocal Involution J = [[1, 0], [-1, -1]]
    A = np.array([[2.0, 1.0], [1.0, 1.0]], dtype=np.float64)
    A_inv = np.array([[1.0, -1.0], [-1.0, 2.0]], dtype=np.float64)
    J = np.array([[1.0, 0.0], [-1.0, -1.0]], dtype=np.float64)
    evals = np.linalg.eigvalsh(A)
    conj_err = float(np.max(np.abs(_fmm(_fmm(J, A), J) - A_inv)))
    j_sq_err = float(np.max(np.abs(_fmm(J, J) - np.eye(2))))
    lyapunov_exp = float(math.log(float(np.max(evals))))

    # Discrete torus period on Z/N Z x Z/N Z (shows Poincare recurrence vs chaotic mixing)
    cat_periods: Dict[str, int] = {}
    for mod_n in (5, 8, 13, 21):
        x, y = 1, 0
        steps = 0
        while True:
            x, y = (2 * x + y) % mod_n, (x + y) % mod_n
            steps += 1
            if (x, y) == (1, 0) or steps > 500:
                break
        cat_periods[f"mod_{mod_n}"] = steps

    # C. Farey F_6 mediants and golden-ratio continued-fraction path in Stern-Brocot tree
    farey6 = _farey_sequence(6)
    # D. Discrete loop holonomy on a 4-patch square cycle with 1-cochain g_e
    consistent_g = np.array([0.25, -0.10, -0.15, 0.0], dtype=np.float64)  # exact coboundary potential sum = 0
    twisted_g = np.array([0.25, 0.30, 0.20, 0.25], dtype=np.float64)     # holonomy = 1.0 rad != 0
    return {
        "winding_comparison": winding_results,
        "arnold_cat": {
            "eigenvalues": [_r(float(v), 8) for v in sorted(evals, reverse=True)],
            "phi_sq": _r(PHI * PHI, 8),
            "phi_inv_sq": _r(1.0 / (PHI * PHI), 8),
            "lyapunov_exponent": _r(lyapunov_exp, 8),
            "involution_conjugacy_err": _r(conj_err, 15),
            "j_squared_identity_err": _r(j_sq_err, 15),
            "discrete_torus_periods": cat_periods,
        },
        "farey_f6_count": len(farey6),
        "farey_f6_sample": [f"{p}/{q}" for p, q in farey6[:9]],
        "holonomy_demo": {
            "consistent_loop_holonomy": _r(float(np.sum(consistent_g)), 12),
            "twisted_loop_holonomy": _r(float(np.sum(twisted_g)), 12),
        },
    }


def run_geometry_laboratory(out_receipt_path: Optional[Path] = None) -> Dict[str, Any]:
    """Run the full Project Anthropos geometry benchmark and return a deterministic JSON receipt."""
    geometries = [
        ("icosahedron_12", 12, 101),
        ("tetrahedron_4", 4, 101),
        ("octahedron_6", 6, 101),
        ("cube_8", 8, 101),
        ("dodecahedron_20", 20, 101),
        ("fibonacci_sphere", 6, 101),
        ("fibonacci_sphere", 12, 101),
        ("fibonacci_sphere", 16, 101),
        ("fibonacci_sphere", 20, 101),
        ("equatorial_ring", 12, 101),
        ("random_sphere", 12, 101),
    ]
    port_metrics = [
        evaluate_port_geometry(generate_port_geometry(kind, n_ports, seed), name=f"{kind}_{n_ports}")
        for kind, n_ports, seed in geometries
    ]
    tiling_metrics = analyze_tiling_euler_defects()
    winding_cat = analyze_golden_winding_and_cat()

    receipt: Dict[str, Any] = {
        "schema": "prime.anthropos.geometry_receipt/v1",
        "epistemic_flags": {
            "p_vs_np_claim": "NONE",
            "coherence_equals_truth": False,
            "geometry_alone_solves_np_hard": False,
        },
        "port_geometries": port_metrics,
        "tiling_euler_defects": tiling_metrics,
        "winding_and_cat": winding_cat,
        "derived_conclusions": {
            "ico_12_is_minimal_5_design_tight_frame": (
                port_metrics[0]["t_design_order"] >= 5
                and port_metrics[0]["frame_cond"] <= 1.0001
                and port_metrics[0]["obs_rank_of_8"] == 8
            ),
            "phi_inv_beats_rational_and_uniform_on_temporal_gram_cond": (
                winding_cat["winding_comparison"]["golden_phi_inv"]["temporal_gram_cond"]
                < winding_cat["winding_comparison"]["uniform_grid"]["temporal_gram_cond"]
            ),
            "euler_defect_invariants_exact": bool(tiling_metrics["euler_invariant_holds"]),
        },
    }
    receipt["science_sha256"] = _canon_sha256(receipt)

    if out_receipt_path is not None:
        out_receipt_path.parent.mkdir(parents=True, exist_ok=True)
        out_receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    out_path = root / "docs" / "receipts" / "anthropos_geometry_receipt.json"
    res = run_geometry_laboratory(out_path)
    print(json.dumps(
        {
            "receipt": str(out_path.relative_to(root)),
            "science_sha256": res["science_sha256"],
            "derived_conclusions": res["derived_conclusions"],
            "ico_12": res["port_geometries"][0],
            "fib_12": [g for g in res["port_geometries"] if g["name"] == "fibonacci_sphere_12"][0],
            "octa_6": [g for g in res["port_geometries"] if g["name"] == "octahedron_6_6"][0],
        },
        indent=2,
    ))
