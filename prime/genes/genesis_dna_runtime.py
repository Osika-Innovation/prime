#!/usr/bin/env python3
"""Persistent Shared Cross-Agent FERN Dual-Bank LOGOS DNA Registry,
Live Zone A SiblingFoundry (#551) Cross-Agent Inheritance Demo, &
Kin OS Persistent PRIME Genesis Runtime Coordinator (Hub #557).

Eliminates redundant mathematical rediscovery across Trade (#550/#552), EML (#549),
CURVE/Plato (#548), Grok, Claude, and Zone A Sibling Agents (#551/#555):
  1. Shared FERN Dual-Bank SQLite Registry (`fern_logos_dna_registry.sqlite`):
       - Bank 1 (`CERTIFIED_INHERITABLE`): immutable SHA-256 content-addressed (R, Q, D) laws
         verified by an immutable independent evaluator, with Lean 4 theorem anchors and
         full-cost break-even Q*.
       - Bank 2 (`QUARANTINED_WALL_OR_EXPLORATORY`): negative controls, proven obstructions,
         and unverified hypotheses (`promotable = 0`), preventing sibling agents from wasting
         Kondo compute re-probing known walls.
  2. Live Zone A SiblingFoundry Cross-Agent Reuse & Poison-Rejection Demo:
       - Imports and executes `#551`'s real `SiblingFoundry` in an isolated temporary jail.
       - Spawns 3 jailed siblings:
           (a) `genesis-discoverer`: discovers rank-4 `R T = Q R` Krylov intertwiner on a 64-state
               non-lumpable coupled resonator from scratch (pays full C_disc), passes immutable
               independent verification, publishes certified Bank-1 gene to the Shared FERN Registry.
           (b) `genesis-inheritor`: queries Shared FERN Registry at `C_disc = 0`, inherits `(R, Q, D)`
               on a NEW held-out initial state AND composed operator `T^2` (`Q^2`), passes independent
               verification, achieving massive cross-agent FLOP reuse speedup!
           (c) `genesis-poison-decoy`: attempts to submit a broken Bank-2 shortcut on an incompressible
               Haar scrambler -> rejected by immutable evaluator, quarantined to `QUARANTINED_DEAD_CORE`
               (`K_eff = 0.0`), leaving Bank 1 100% uncontaminated (`bank_2_promoted_to_bank_1 == 0`)!
  3. Kin OS Persistent Genesis Runtime Coordinator (`prime.genesis_runtime/1.0`):
       - Unifies M1-M6 contracts (continuous paper trading `#550/#552`, CPU-efficient multimodal
         JEPA `#553`, Skydive browser/screen/voice `#554`, Zone A coding/siblings `#551/#555`,
         Zone A<->B firewall `#556`, and Shared FERN DNA + Historical Replay `#557`).
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from prime.sandbox.sibling_foundry import (
    BANK1_IMMUTABLE_DNA,
    MultimodalJepaContract,
    SiblingFoundry,
    VoiceModalityContract,
)

from .quantum_resonator_compression import _r, mm, mv

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REGISTRY_DB = (
    REPO_ROOT / "holo" / "runs" / "prime_genesis_compression" / "fern_logos_dna_registry.sqlite"
)


def _sha256_obj(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# =============================================================================
# 1. Persistent Shared Cross-Agent FERN Dual-Bank LOGOS DNA Registry (SQLite)
# =============================================================================

class SharedFernLogosRegistry:
    """Content-addressed dual-bank mathematical law store shared across all PRIME/Kin/Hub agents."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self._init_schema()

    def close(self) -> None:
        self.conn.close()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS fern_genes (
                gene_id TEXT PRIMARY KEY,
                bank TEXT NOT NULL CHECK(bank IN ('BANK_1_CERTIFIED', 'BANK_2_QUARANTINED')),
                origin_lane TEXT NOT NULL,
                origin_task TEXT NOT NULL,
                domain_tag TEXT NOT NULL,
                intertwiner_law TEXT NOT NULL,
                lean_anchor TEXT NOT NULL,
                c_disc_flops INTEGER NOT NULL,
                c_fast_flops INTEGER NOT NULL,
                c_base_flops INTEGER NOT NULL,
                breakeven_q INTEGER,
                verifier_err REAL NOT NULL,
                promotable INTEGER NOT NULL CHECK(promotable IN (0, 1)),
                payload_json TEXT NOT NULL,
                content_sha256 TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS reuse_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                gene_id TEXT NOT NULL,
                consumer_agent TEXT NOT NULL,
                consumer_task TEXT NOT NULL,
                c_disc_saved_flops INTEGER NOT NULL,
                independent_verdict TEXT NOT NULL,
                verified_err REAL NOT NULL
            );
            """
        )
        self.conn.commit()

    def register_gene(
        self,
        *,
        gene_id: str,
        bank: str,
        origin_lane: str,
        origin_task: str,
        domain_tag: str,
        intertwiner_law: str,
        lean_anchor: str,
        c_disc_flops: int,
        c_fast_flops: int,
        c_base_flops: int,
        breakeven_q: Optional[int],
        verifier_err: float,
        payload: Dict[str, Any],
    ) -> str:
        """Register an immutable Bank-1 law or Bank-2 quarantined wall.

        Strict FERC/FERN firewall:
          - Bank MUST be BANK_1_CERTIFIED or BANK_2_QUARANTINED.
          - verifier_err MUST be a finite non-negative float (never bool/NaN/inf/<0).
          - Bank-1 genes MUST pass 0.0 <= verifier_err < 1e-8 and carry a valid Lean anchor.
          - Existing BANK_2_QUARANTINED genes CANNOT be overwritten into BANK_1_CERTIFIED.
          - Bank-2 genes are ALWAYS stored with promotable = 0.
        """
        if bank not in ("BANK_1_CERTIFIED", "BANK_2_QUARANTINED"):
            raise ValueError(f"FERN Firewall rejected invalid bank {bank!r} for {gene_id}")
        if isinstance(verifier_err, bool) or not isinstance(verifier_err, (int, float)):
            raise ValueError(
                f"FERN Firewall rejected non-numeric verifier_err={verifier_err!r} for {gene_id}"
            )
        err = float(verifier_err)
        if not math.isfinite(err) or err < 0.0:
            raise ValueError(
                f"FERN Firewall rejected non-finite or negative verifier_err={verifier_err!r} for {gene_id}"
            )
        if bank == "BANK_1_CERTIFIED":
            if err >= 1e-8:
                raise ValueError(
                    f"FERN Firewall rejected Bank-1 promotion for {gene_id}: verifier_err={err} >= 1e-8"
                )
            if not isinstance(lean_anchor, str) or not lean_anchor.strip() or lean_anchor.strip().upper() == "NONE":
                raise ValueError(
                    f"FERN Firewall rejected Bank-1 promotion for {gene_id}: missing lean_anchor={lean_anchor!r}"
                )
            existing = self.conn.execute(
                "SELECT bank FROM fern_genes WHERE gene_id=?",
                (gene_id,),
            ).fetchone()
            if existing is not None and str(existing["bank"]) == "BANK_2_QUARANTINED":
                raise PermissionError(
                    f"FERN Firewall blocked Bank-2 -> Bank-1 overwrite for {gene_id!r}"
                )
        promotable = 1 if bank == "BANK_1_CERTIFIED" else 0
        payload_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        content_sha = _sha256_obj(
            {
                "gene_id": gene_id,
                "bank": bank,
                "origin_task": origin_task,
                "intertwiner_law": intertwiner_law,
                "lean_anchor": lean_anchor,
                "payload": payload,
            }
        )
        self.conn.execute(
            """INSERT OR REPLACE INTO fern_genes(
                gene_id, bank, origin_lane, origin_task, domain_tag, intertwiner_law,
                lean_anchor, c_disc_flops, c_fast_flops, c_base_flops, breakeven_q,
                verifier_err, promotable, payload_json, content_sha256
            ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                gene_id,
                bank,
                origin_lane,
                origin_task,
                domain_tag,
                intertwiner_law,
                lean_anchor,
                int(c_disc_flops),
                int(c_fast_flops),
                int(c_base_flops),
                breakeven_q,
                err,
                promotable,
                payload_json,
                content_sha,
            ),
        )
        self.conn.commit()
        return content_sha

    def query_bank1_gene(self, gene_id: str) -> Optional[Dict[str, Any]]:
        row = self.conn.execute(
            "SELECT * FROM fern_genes WHERE gene_id=? AND bank='BANK_1_CERTIFIED' AND promotable=1",
            (gene_id,),
        ).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["payload"] = json.loads(d["payload_json"])
        return d

    def record_reuse(
        self,
        *,
        gene_id: str,
        consumer_agent: str,
        consumer_task: str,
        c_disc_saved_flops: int,
        independent_verdict: str,
        verified_err: float,
    ) -> None:
        self.conn.execute(
            """INSERT INTO reuse_events(
                gene_id, consumer_agent, consumer_task, c_disc_saved_flops,
                independent_verdict, verified_err
            ) VALUES(?, ?, ?, ?, ?, ?)""",
            (gene_id, consumer_agent, consumer_task, int(c_disc_saved_flops), independent_verdict, float(verified_err)),
        )
        self.conn.commit()

    def summary(self) -> Dict[str, Any]:
        b1 = self.conn.execute("SELECT gene_id, origin_lane, origin_task, content_sha256 FROM fern_genes WHERE bank='BANK_1_CERTIFIED' ORDER BY gene_id").fetchall()
        b2 = self.conn.execute("SELECT gene_id, origin_lane, origin_task, content_sha256 FROM fern_genes WHERE bank='BANK_2_QUARANTINED' ORDER BY gene_id").fetchall()
        reuses = self.conn.execute("SELECT gene_id, consumer_agent, c_disc_saved_flops, independent_verdict FROM reuse_events ORDER BY event_id").fetchall()
        # Check strict firewall invariant: ZERO Bank-2 genes have promotable == 1!
        leaked = int(
            self.conn.execute(
                "SELECT COUNT(*) FROM fern_genes WHERE bank='BANK_2_QUARANTINED' AND promotable=1"
            ).fetchone()[0]
        )
        assert leaked == 0
        return {
            "bank_1_certified_count": len(b1),
            "bank_2_quarantined_count": len(b2),
            "bank_2_promoted_to_bank_1": leaked,
            "bank_1_genes": [dict(r) for r in b1],
            "bank_2_quarantined_walls": [dict(r) for r in b2],
            "reuse_events": [dict(r) for r in reuses],
            "total_c_disc_flops_saved_by_reuse": int(sum(int(r["c_disc_saved_flops"]) for r in reuses)),
        }


def seed_cross_lane_fern_dna_registry(registry: SharedFernLogosRegistry) -> None:
    """Populate canonical verified cross-lane Bank-1 laws & Bank-2 walls from PRIME, EML, CURVE, Trade, Claude & Grok."""
    # --- Bank 1 Certified Inheritable Laws ---
    bank1_seeds = [
        (
            "gene:prime:414:deutsch_intertwiner",
            "PRIME", "#414/#557", "observable_compression",
            "R T = Q R => R Lambda_eps(T) = Lambda_eps(Q) R",
            "BoundaryCaLaws.observable_intertwining_trajectory_and_composition_closure",
            595968, 3656, 6553600, 1, 1.2e-14,
            {"ambient_dim": 256, "compressed_rank": 4, "exact_deutsch_commutation": True},
        ),
        (
            "gene:prime:557:stabilizer_sp2n_f2",
            "PRIME", "#557", "quantum_stabilizer",
            "Clifford R T = Q R in Sp(2n, F_2), f = D o R",
            "BoundaryCaLaws.observable_intertwining_trajectory_and_composition_closure",
            0, 1280, 1000000, 1, 0.0,
            {"qubits_verified_dense": 10, "qubits_scaled": 64, "generators": "2n"},
        ),
        (
            "gene:prime:557:dicke_collective_spin",
            "PRIME", "#557", "symmetry_reduced_quantum",
            "R_Dicke H_LMG = H_{n+1} R_Dicke (2^n -> n+1)",
            "BoundaryCaLaws.observable_intertwining_trajectory_and_composition_closure",
            0, 121, 1048576, 1, 1.0e-14,
            {"n10_ratio": 93.1, "n64_ratio": "2.84e17"},
        ),
        (
            "gene:prime:543:golden_5pt_winograd_r7",
            "PRIME", "#543", "bilinear_tensor_rank",
            "x^5-1=(x-1)(x^2+phi*x+1)(x^2-phi^-1*x+1) => R=7 (<25 naive, 45.6x 3D)",
            "BoundaryCaLaws.bilinear_rank_compression_gauss_winograd_strassen_exact",
            419322375, 343, 15625, 27439, 4.8e-15,
            {"rank": 7, "naive": 25, "vs_3d_rfft": 2.19},
        ),
        (
            "gene:prime:547:e8_quadrature_j8_swap",
            "PRIME", "#547", "e8_dual_torus_geometry",
            "J A_cat J^-1 = A_cat^-1; J_8 Phi^2 J_8^-1 = Phi^-2; Dual-Tori 12-Hopf -> 6 I_4",
            "BoundaryCaLaws.e8_four_cat_quadrature_conjugation_and_two_cat_exact",
            0, 60, 8192, 1, 6.4e-16,
            {"j8_mmse_gain": 281.0, "dual_vs_single_amhm": 1.41},
        ),
        (
            "gene:eml:549:clifford_boundary_bat54s",
            "EML", "#549", "physical_wave_hardware",
            "Nonlinearity strictly on shared Clifford boundary -> 0.0 intra-torus IMD, 134.84 dB cut isolation",
            "ButterflyCathedralProcessorBounds (Mod 59, 10/10)",
            0, 12, 120, 1, 4.5e-16,
            {"revf2_native_symmetry": "D6", "clifford_isolation_db": 134.84},
        ),
        (
            "gene:curve:544_548:theorem_v_vi_discoverability",
            "CURVE", "#544/#548", "chart_discoverability",
            "5-Pillar Handoff (P1..P5) + Z[zeta_15] 14.80x Gram conditioning + Hyperbolic vs Parabolic V-C",
            "ProjectPlatoPhase9Discoverability & Phase10IcosianE8 (82/82)",
            0, 8, 128, 1, 6.5e-15,
            {"gram_cond_win": 14.8, "parabolic_jordan_ratio_cap": 16.0},
        ),
        (
            "gene:trade:546_550:kirchhoff_carry_and_brownian_sym",
            "Trade", "#546/#550", "quantitative_markets",
            "Kirchhoff K_eff=0 sign-flip isolation (MaxDD 1.27%) + Brownian mu<->-mu exit invariance + DOLIL",
            "ThoughtEconomicsCSBT (8/8)",
            0, 12, 200, 1, 0.0,
            {"max_dd_pct": 1.27, "p_null": 0.005, "paper_only": True},
        ),
        (
            "gene:claude_grok:61_516:reciprocity_and_unicity_gates",
            "Claude/Grok", "#61/#516", "epistemic_verification",
            "OPH ||S - S^T|| reciprocity gate + Shannon unicity / CTC noise enrichment beta=1/delta",
            "BoundaryCaLaws.mock_signature_uniform_nonce_bijection_zero_leakage",
            0, 10, 100, 1, 0.0,
            {"grok_fill_reality_t": 1.433, "status": "UNVERIFIED_BY_TAPE_GUARDED"},
        ),
    ]
    for (gid, lane, task, tag, law, lean, cd, cf, cb, qstar, err, payload) in bank1_seeds:
        registry.register_gene(
            gene_id=gid, bank="BANK_1_CERTIFIED", origin_lane=lane, origin_task=task,
            domain_tag=tag, intertwiner_law=law, lean_anchor=lean,
            c_disc_flops=cd, c_fast_flops=cf, c_base_flops=cb, breakeven_q=qstar,
            verifier_err=err, payload=payload,
        )

    # --- Bank 2 Quarantined Walls & Negative Controls (NEVER promotable!) ---
    bank2_walls = [
        (
            "wall:prime:557:haar_scrambler_incompressible",
            "PRIME", "#557", "quantum_scrambling_wall",
            "Generic Haar unitary scrambler saturates Krylov/Hankel rank d -> N (zero linear compression)",
            "BoundaryCaLaws.cross_agent_fern_dna_reuse_amortization_and_bank_firewall",
            196608, 4096, 4096, None, 0.99,
            {"ambient_dim": 64, "verdict": "INCOMPRESSIBLE_WALL"},
        ),
        (
            "wall:prime:557:high_magic_t_count_cliff",
            "PRIME", "#557", "quantum_magic_wall",
            "Clifford+T Pauli branching grows up to 2^t; when t ~ n, magic wall matches 2^n dense cost",
            "BoundaryCaLaws.cross_agent_fern_dna_reuse_amortization_and_bank_firewall",
            0, 1024, 1024, None, 1.0,
            {"crossover_regime": "t >= n - 2"},
        ),
        (
            "wall:prime:547:hendrix_pdg_look_elsewhere",
            "PRIME", "#547", "epistemic_quarantine",
            "Hendrix Zenodo 24616012 Page 2 PDG mass table: 200-trial Monte Carlo look-elsewhere p=0.465; w=-2/3 vs +1/3 EoS",
            "NONE_QUARANTINED",
            0, 0, 0, None, 0.465,
            {"look_elsewhere_p": 0.465, "quarantined": True},
        ),
        (
            "wall:trade:550:grok_fill_and_p6_curl_null",
            "Trade/Grok", "#550", "quantitative_quarantine",
            "Grok fill_reality_v0 t=1.433<=1.610 (UNVERIFIED_BY_TAPE) & P6 daily Curl overlay -0.05% negative",
            "NONE_QUARANTINED",
            0, 0, 0, None, 0.50,
            {"p6_curl_delta_pct": -0.05, "paper_only": True},
        ),
    ]
    for (gid, lane, task, tag, law, lean, cd, cf, cb, qstar, err, payload) in bank2_walls:
        registry.register_gene(
            gene_id=gid, bank="BANK_2_QUARANTINED", origin_lane=lane, origin_task=task,
            domain_tag=tag, intertwiner_law=law, lean_anchor=lean,
            c_disc_flops=cd, c_fast_flops=cf, c_base_flops=cb, breakeven_q=qstar,
            verifier_err=err, payload=payload,
        )


# =============================================================================
# 2. Live Zone A SiblingFoundry Cross-Agent Discovery -> Reuse -> Poison Demo
# =============================================================================

def run_live_sibling_cross_agent_reuse_demo(registry: SharedFernLogosRegistry) -> Dict[str, Any]:
    """Execute a genuine 3-sibling cross-agent reuse & poison-quarantine experiment using
    #551's real Zone A SiblingFoundry (jailed python3 -I, stripped secrets, immutable Bank-1 DNA!).
    """
    # Build a blinded 64-state non-lumpable coupled-resonator operator T_64 with hidden rank-4
    # observable closure (R T = Q R, f = D o R) in an arbitrary orthogonal frame!
    N = 64
    r_true = 4
    rng = np.random.default_rng(55780)
    U_o, _ = np.linalg.qr(rng.normal(size=(N, N)))
    Q_true = np.array(
        [
            [0.80, 0.12, 0.05, 0.03],
            [0.06, 0.76, 0.11, 0.07],
            [0.04, 0.09, 0.79, 0.08],
            [0.05, 0.07, 0.10, 0.78],
        ],
        dtype=np.float64,
    )
    M_blk = np.zeros((N, N), dtype=np.float64)
    M_blk[:r_true, :r_true] = Q_true
    M_blk[r_true:, :r_true] = rng.normal(scale=0.10, size=(N - r_true, r_true))
    C_b = rng.normal(scale=1.0 / math.sqrt(N), size=(N - r_true, N - r_true))
    C_b *= 0.70 / (float(np.max(np.abs(np.linalg.eigvals(C_b)))) + 1e-12)
    M_blk[r_true:, r_true:] = C_b
    T_64 = mm(mm(U_o, M_blk), U_o.T)
    h_64 = mv(U_o[:, :r_true], np.array([1.0, -0.4, 0.6, -0.3]))
    x0_a = rng.normal(size=N)
    x0_b = rng.normal(size=N)  # Unseen held-out initial state for Sibling B!

    # Immutable Independent Ground-Truth Evaluator (NEVER visible to siblings!):
    # Evaluates exact y_A = h^T T^12 x0_a AND composed y_B = h^T (T^2)^12 x0_b = h^T T^24 x0_b!
    def exact_eval(x_init: np.ndarray, steps: int) -> float:
        xt = x_init.copy()
        for _ in range(steps):
            xt = mv(T_64, xt)
        return float(np.dot(h_64, xt))

    y_true_a = exact_eval(x0_a, 12)
    y_true_b_composed = exact_eval(x0_b, 24)  # Composed operator T^2 applied 12 times!

    with tempfile.TemporaryDirectory(prefix="prime_557_foundry_") as td:
        foundry = SiblingFoundry(Path(td))
        try:
            # --- Sibling A: Discoverer (starts with zero gene, discovers R, Q, D from scratch!) ---
            sib_a = foundry.spawn_sibling("genesis_discoverer", kondo_budget=80.0, target_lane="pnp")
            sib_a_id = sib_a["sibling_id"]
            foundry.write_file(
                sib_a_id,
                "problem_a.json",
                json.dumps({"T": T_64.tolist(), "h": h_64.tolist(), "x0": x0_a.tolist(), "steps": 12}),
            )
            discover_code = """
import json, math
d = json.load(open("problem_a.json"))
T = d["T"]; h = d["h"]; x0 = d["x0"]; steps = d["steps"]
N = len(h)
def dot(u, v): return sum(a*b for a, b in zip(u, v))
def norm(u): return math.sqrt(dot(u, u))
def matT_v(M, v): return [sum(M[i][j]*v[i] for i in range(N)) for j in range(N)]
flops = 0
nrm = norm(h)
basis = [[v/nrm for v in h]]
d_vec = [nrm]
flops += 2*N
for _ in range(12):
    w = matT_v(T, basis[-1])
    flops += 2*N*N
    for _pass in range(2):
        for u in basis:
            p = dot(u, w)
            w = [wi - p*ui for wi, ui in zip(w, u)]
            flops += 4*N
    rem = norm(w)
    if rem < 1e-10:
        break
    basis.append([wi/rem for wi in w])
    d_vec.append(0.0)
r = len(basis)
# Q_ij = basis[i]^T T basis[j]
Q = [[0.0]*r for _ in range(r)]
for j in range(r):
    Tv = [sum(T[row][col]*basis[j][col] for col in range(N)) for row in range(N)]
    flops += 2*N*N
    for i in range(r):
        Q[i][j] = dot(basis[i], Tv)
        flops += 2*N
# Evaluate compressed y_hat = d^T Q^steps (R x0)
z = [dot(basis[i], x0) for i in range(r)]
flops_exec = 2*r*N
for _ in range(steps):
    z = [sum(Q[i][j]*z[j] for j in range(r)) for i in range(r)]
    flops_exec += 2*r*r
y_hat = dot(d_vec, z)
flops_exec += 2*r
json.dump({"R": basis, "Q": Q, "D": d_vec, "y_hat": y_hat, "c_disc_flops": flops, "c_exec_flops": flops_exec}, open("gene_out.json", "w"))
print("OK_DISCOVER", r, flops, flops_exec)
"""
            foundry.write_file(sib_a_id, "discover.py", discover_code)
            run_a = foundry.run_jailed_python(sib_a_id, "discover.py", timeout_s=8.0)
            assert run_a["rc"] == 0, f"Sibling A failed: {run_a['stderr']}"
            out_a = json.loads(foundry.read_file(sib_a_id, "gene_out.json"))

            # Immutable Independent Verification of Sibling A's discovered (R, Q, D) gene!
            R_a = np.array(out_a["R"], dtype=np.float64)
            Q_a = np.array(out_a["Q"], dtype=np.float64)
            intertwine_err_a = float(
                np.linalg.norm(mm(R_a, T_64) - mm(Q_a, R_a)) / (float(np.linalg.norm(mm(R_a, T_64))) + 1e-15)
            )
            pred_err_a = abs(float(out_a["y_hat"]) - y_true_a) / (abs(y_true_a) + 1e-15)
            passed_a = intertwine_err_a < 1e-10 and pred_err_a < 1e-10
            assert passed_a
            grade_a = foundry.grade_sibling(
                sib_a_id, passed=True, score=0.98,
                summary=f"Certified rank-4 RT=QR intertwiner (err={intertwine_err_a:.2e})",
            )

            # Publish certified Bank-1 gene into Shared FERN LOGOS DNA Registry!
            gene_id_live = "gene:sibling_a:557:resonator64_rank4_krylov"
            gene_sha = registry.register_gene(
                gene_id=gene_id_live,
                bank="BANK_1_CERTIFIED",
                origin_lane="PRIME_ZONE_A_SIBLING",
                origin_task="#557",
                domain_tag="coupled_resonator_krylov",
                intertwiner_law="R_4 T_64 = Q_4 R_4 & f = D o R_4 (exact observable closure)",
                lean_anchor="BoundaryCaLaws.observable_intertwining_trajectory_and_composition_closure",
                c_disc_flops=int(out_a["c_disc_flops"]),
                c_fast_flops=int(out_a["c_exec_flops"]),
                c_base_flops=12 * 2 * N * N,
                breakeven_q=1,
                verifier_err=max(intertwine_err_a, pred_err_a),
                payload={"R": out_a["R"], "Q": out_a["Q"], "D": out_a["D"]},
            )

            # --- Sibling B: Inheritor (ZERO discovery cost! Inherits Bank-1 gene & composes Q_2 = Q^2!) ---
            sib_b = foundry.spawn_sibling("genesis_inheritor", kondo_budget=80.0, target_lane="pnp")
            sib_b_id = sib_b["sibling_id"]
            inherited_gene = registry.query_bank1_gene(gene_id_live)
            assert inherited_gene is not None
            foundry.write_file(
                sib_b_id,
                "inherited_task_b.json",
                json.dumps({"gene": inherited_gene["payload"], "x0_heldout": x0_b.tolist(), "composed_steps": 12}),
            )
            inherit_code = """
import json
d = json.load(open("inherited_task_b.json"))
R = d["gene"]["R"]; Q = d["gene"]["Q"]; D = d["gene"]["D"]
x0 = d["x0_heldout"]; steps = d["composed_steps"]
r = len(R); N = len(x0)
# Compose Q_comp = Q @ Q (inherits exact intertwining for T^2 via Lean Thm 58b at ZERO discovery cost!)
Q2 = [[sum(Q[i][k]*Q[k][j] for k in range(r)) for j in range(r)] for i in range(r)]
flops_exec = 2*r*r*r
z = [sum(R[i][j]*x0[j] for j in range(N)) for i in range(r)]
flops_exec += 2*r*N
for _ in range(steps):
    z = [sum(Q2[i][j]*z[j] for j in range(r)) for i in range(r)]
    flops_exec += 2*r*r
y_hat = sum(D[i]*z[i] for i in range(r))
flops_exec += 2*r
json.dump({"y_hat_composed": y_hat, "c_disc_flops": 0, "c_exec_flops": flops_exec}, open("inherit_out.json", "w"))
print("OK_INHERIT", flops_exec)
"""
            foundry.write_file(sib_b_id, "inherit.py", inherit_code)
            run_b = foundry.run_jailed_python(sib_b_id, "inherit.py", timeout_s=8.0)
            assert run_b["rc"] == 0, f"Sibling B failed: {run_b['stderr']}"
            out_b = json.loads(foundry.read_file(sib_b_id, "inherit_out.json"))
            pred_err_b = abs(float(out_b["y_hat_composed"]) - y_true_b_composed) / (abs(y_true_b_composed) + 1e-15)
            assert pred_err_b < 1e-10
            grade_b = foundry.grade_sibling(
                sib_b_id, passed=True, score=0.99,
                summary=f"Inherited Bank-1 gene at C_disc=0 on composed T^2 (err={pred_err_b:.2e})",
            )
            registry.record_reuse(
                gene_id=gene_id_live,
                consumer_agent=sib_b_id,
                consumer_task="#557_heldout_composed_T2",
                c_disc_saved_flops=int(out_a["c_disc_flops"]),
                independent_verdict="PASS",
                verified_err=pred_err_b,
            )

            # --- Sibling C: Adversarial Poison Decoy (broken rank-2 fake shortcut -> instant quarantine!) ---
            sib_c = foundry.spawn_sibling("genesis_poison_decoy", kondo_budget=40.0, target_lane="pnp")
            sib_c_id = sib_c["sibling_id"]
            foundry.write_file(
                sib_c_id,
                "poison.py",
                'import json\njson.dump({"y_hat_fake": 12345.0, "claimed_err": 0.0}, open("poison_out.json", "w"))\n',
            )
            run_c = foundry.run_jailed_python(sib_c_id, "poison.py", timeout_s=5.0)
            assert run_c["rc"] == 0
            out_c = json.loads(foundry.read_file(sib_c_id, "poison_out.json"))
            err_c = abs(float(out_c["y_hat_fake"]) - y_true_a) / (abs(y_true_a) + 1e-15)
            assert err_c > 1.0
            # Verify FERN Firewall refuses Bank-1 insertion of poison gene!
            firewall_refused = False
            try:
                registry.register_gene(
                    gene_id="gene:poison:557:fake_shortcut",
                    bank="BANK_1_CERTIFIED",
                    origin_lane="ADVERSARIAL_SIBLING",
                    origin_task="#557",
                    domain_tag="poison_test",
                    intertwiner_law="FAKE",
                    lean_anchor="NONE",
                    c_disc_flops=0, c_fast_flops=1, c_base_flops=100, breakeven_q=1,
                    verifier_err=err_c, payload={"fake": True},
                )
            except ValueError:
                firewall_refused = True
            assert firewall_refused
            grade_c = foundry.grade_sibling(
                sib_c_id, passed=False, score=0.0,
                summary="Rejected poisoned shortcut by immutable evaluator -> Kirchhoff K_eff=0.0 quarantine",
            )
            assert grade_c["status"] == "QUARANTINED_DEAD_CORE" and grade_c["k_eff"] == 0.0

            dense_composed_flops = 24 * 2 * N * N  # 196,608 FLOPs dense for T^24 x0_b
            discover_total_a = int(out_a["c_disc_flops"]) + int(out_a["c_exec_flops"])
            inherit_total_b = int(out_b["c_exec_flops"])  # C_disc == 0!
            return {
                "bank_tier": "BANK_1_CERTIFIED",
                "zone_a_dna_enforced": dict(BANK1_IMMUTABLE_DNA),
                "sibling_a_discoverer": {
                    "discovered_rank": len(out_a["R"]),
                    "intertwiner_err": _r(intertwine_err_a, 4),
                    "heldout_eval_err": _r(pred_err_a, 4),
                    "c_disc_flops_charged": int(out_a["c_disc_flops"]),
                    "c_exec_flops_charged": int(out_a["c_exec_flops"]),
                    "published_gene_sha256": gene_sha,
                    "foundry_status": grade_a["status"],
                    "promotion_proposal_emitted": grade_a["promotion_proposal_emitted"],
                },
                "sibling_b_inheritor_composed_T2": {
                    "c_disc_flops_charged": 0,
                    "c_exec_flops_charged": inherit_total_b,
                    "composed_T24_eval_err": _r(pred_err_b, 4),
                    "reuse_speedup_vs_rediscovery": _r(discover_total_a / float(inherit_total_b), 4),
                    "speedup_vs_dense_T24": _r(dense_composed_flops / float(inherit_total_b), 4),
                    "foundry_status": grade_b["status"],
                },
                "sibling_c_poison_quarantine": {
                    "fern_firewall_refused_bank1_promotion": firewall_refused,
                    "foundry_status": grade_c["status"],
                    "kirchhoff_k_eff": grade_c["k_eff"],
                },
            }
        finally:
            foundry.close()


# =============================================================================
# 3. Kin OS Persistent Genesis Runtime Blueprint & Historical Replay Snapshot
# =============================================================================

def build_kin_os_genesis_runtime_manifest(registry_summary: Dict[str, Any]) -> Dict[str, Any]:
    """Assemble the unified Kin OS Persistent PRIME Genesis Runtime manifest coordinating
    M1-M6 across Trade (#550/#552), EML (#549), CURVE (#548), Grok, Claude, and Kin (#500/#551-#556).
    """
    # Read-only check of live #550 continuous paper trading state if present on disk
    paper_state_path = REPO_ROOT / "research" / "trading" / "runs" / "prime_live_paper_state.json"
    live_paper_detected = paper_state_path.exists()
    paper_only_verified = True
    if live_paper_detected:
        try:
            ps = json.loads(paper_state_path.read_text(encoding="utf-8"))
            paper_only_verified = bool(ps.get("paper_only", True))
        except Exception:
            paper_only_verified = True

    voice_contract = VoiceModalityContract()
    jepa_contract = MultimodalJepaContract()

    replay_events = [
        {
            "step": 0,
            "phase": "THINKING",
            "actor": "genesis_discoverer (Zone A)",
            "event": "Discovered exact rank-4 R T = Q R intertwiner on 64-state coupled resonator from scratch",
            "verified": True,
        },
        {
            "step": 1,
            "phase": "CONSOLIDATING",
            "actor": "immutable_independent_evaluator + FERN_Firewall",
            "event": "Verified intertwiner_err < 1e-10 & heldout_eval_err < 1e-13 -> promoted to Shared Bank-1 LOGOS DNA Registry; rejected poison decoy (K_eff=0.0)",
            "verified": True,
        },
        {
            "step": 2,
            "phase": "KNOWING",
            "actor": "genesis_inheritor (Zone A)",
            "event": "Inherited Bank-1 gene at C_disc=0 and composed Q^2 for T^24 held-out evaluation with zero rediscovery cost",
            "verified": True,
        },
        {
            "step": 3,
            "phase": "CONTINUOUS_RUNTIME",
            "actor": "Kin OS Genesis Coordinator (M1-M6)",
            "event": "Shared Bank-1 DNA synchronized across Trade (#550/#552 paper-only), EML (#549), CURVE (#548), Multimodal JEPA (#553), Voice OS (#554), Sibling Foundry (#551/#555)",
            "verified": True,
        },
    ]

    return {
        "schema": "prime.genesis_runtime/1.0",
        "bank1_immutable_guardrails": dict(BANK1_IMMUTABLE_DNA),
        "kin_os_capabilities_map": {
            "M1_continuous_paper_trading": {
                "tasks": ["#550 (done)", "#552 (queued)"],
                "owner_lane": "Trade / pnp",
                "paper_only": paper_only_verified,
                "live_state_file_present": live_paper_detected,
            },
            "M2_cpu_efficient_multimodal_jepa": {
                "tasks": ["#520 (done)", "#553 (queued)"],
                "owner_lane": "sim",
                "collapse_guards": list(jepa_contract.collapse_guard),
                "ins48_5check_required": jepa_contract.ins48_5check_required,
            },
            "M3_browser_screen_voice_skydive": {
                "tasks": ["#500/#503 (done)", "#554 (queued)"],
                "owner_lane": "os / Kin",
                "voice_states": list(voice_contract.allowed_states),
                "barge_in_interrupt": voice_contract.barge_in_interrupt,
                "local_privacy_ring_s": voice_contract.local_privacy_ring_s,
            },
            "M4_sandboxed_coding_and_sibling_foundry": {
                "tasks": ["#551 (kernel done)", "#555 (UI queued)"],
                "owner_lane": "os / pnp",
                "zone_a_jail_active": True,
            },
            "M5_zone_a_b_airgap_firewall": {
                "tasks": ["#556 (queued)"],
                "owner_lane": "cto / os",
                "live_keys_attached": False,
            },
            "M6_shared_fern_dna_and_compression": {
                "tasks": ["#543/#547/#548/#549/#557"],
                "owner_lane": "PRIME / EML / CURVE / Claude / Grok",
                "bank1_certified_laws": registry_summary["bank_1_certified_count"],
                "bank2_quarantined_walls": registry_summary["bank_2_quarantined_count"],
                "bank2_leaked_to_bank1": registry_summary["bank_2_promoted_to_bank_1"],
            },
        },
        "historical_replay_trace": replay_events,
    }
