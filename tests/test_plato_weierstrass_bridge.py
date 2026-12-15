#!/usr/bin/env python3
"""Canonical PRIME Project Plato Phase XVI — Weierstrass Bridge Suite (6 strict tests)."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

from prime.plato import (
    compile_selective_solenoid_chart,
    run_weierstrass_bridge_experiment,
    weierstrass_dlog_seam_guard,
)
from prime.plato.geometry_compiler import (
    make_solenoid_state,
    solenoid_inverse_step,
    solenoid_mul_p_step,
    verify_weierstrass_two_scale_identity,
)

PRIME_ROOT = Path(__file__).resolve().parents[1]
RECEIPT_PATH = PRIME_ROOT / "docs" / "receipts" / "plato_weierstrass_bridge_receipt.json"
LEAN_FILE = PRIME_ROOT / "lean" / "ProjectPlatoPhase16WeierstrassBridge.lean"


def test_01_solenoid_branch_bits_and_exact_roundtrip() -> None:
    st0 = make_solenoid_state(base_p=3, depth=5, theta=0.618, n_val=179)
    assert st0.branch_bits_stored > 7.9
    st1, emitted = solenoid_mul_p_step(st0)
    carry = int(st0.theta * 3.0)
    rec = solenoid_inverse_step(st1, emitted_digit=emitted, phase_carry=carry)
    assert rec.digits == st0.digits
    assert abs(rec.theta - st0.theta) < 1e-10


def test_02_weierstrass_two_scale_mahler_identity() -> None:
    err = verify_weierstrass_two_scale_identity(a=0.65, p=3, depth=8)
    assert err < 1e-12


def test_03_selective_solenoid_wins_when_sparse_and_abstain_fallbacks_when_dense() -> None:
    sparse = [0.0] * 10
    sparse[0] = 1.0
    sparse[6] = 0.25
    res_sparse = compile_selective_solenoid_chart(sparse, base_p=3, character_tol=1e-3, label="sparse")
    assert res_sparse["active_scales"] == [0, 6]
    assert res_sparse["heldout_rel_err"] < 1e-12
    assert res_sparse["beats_uniform_with_full_accounting"] is True
    assert res_sparse["fallback_to_uniform"] is False

    dense = [0.8 ** k for k in range(10)]
    res_dense = compile_selective_solenoid_chart(dense, base_p=3, character_tol=1e-3, label="dense_neg")
    assert res_dense["active_scale_count"] == 10
    assert res_dense["beats_uniform_with_full_accounting"] is False
    assert res_dense["fallback_to_uniform"] is True


def test_04_anomalous_vs_non_anomalous_dlog_seam_guard() -> None:
    g = weierstrass_dlog_seam_guard()
    anom = g["anomalous_control"]
    assert anom["order"] == anom["p"] == 79
    assert anom["trace_t"] == 1
    assert anom["p_lift_hits_kernel_of_reduction"] is True
    assert anom["smart_padic_lift_matches"] == anom["smart_padic_lift_total"] == 3

    non = g["non_anomalous_control"]
    assert non["p"] == 97
    assert non["order"] == 89
    assert non["is_anomalous"] is False
    assert non["p_lift_hits_kernel_of_reduction"] is False
    assert non["dlog_shortcut_claimed"] is False

    secp = g["secp256k1_public_seam_audit"]
    assert secp["p_equals_n"] is False
    assert secp["is_anomalous"] is False
    assert secp["dlog_shortcut_claimed"] is False


def test_05_dual_run_receipt_zero_nulls_and_guardrails() -> None:
    r1 = run_weierstrass_bridge_experiment()
    r2 = run_weierstrass_bridge_experiment()
    assert r1["science_sha256"] == r2["science_sha256"]
    assert r1["json_null_count"] == 0
    assert RECEIPT_PATH.exists()
    disk = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    live_sha = hashlib.sha256(
        json.dumps(r1["science"], sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert disk["science_sha256"] == live_sha
    guard = disk["science"]["epistemic_guardrails"]
    assert guard["inverse_branch_bits_explicitly_charged"] is True
    assert guard["dense_fractal_selective_beats_uniform"] is False
    assert guard["dense_fractal_falls_back_to_uniform"] is True
    assert guard["non_anomalous_dlog_shortcut_claimed"] is False
    assert guard["p_vs_np_claim"] == "NONE"


def test_06_lean4_phase16_clean_source_and_axioms() -> None:
    src = LEAN_FILE.read_text(encoding="utf-8")
    stripped = re.sub(r"/\-.*?\-/", "", src, flags=re.S)
    stripped = re.sub(r"--[^\n]*", "", stripped)
    assert "sorry" not in stripped
    assert "Mathlib" not in stripped
    assert "ac_rfl" not in stripped

    toolchain_lean = Path.home() / ".elan" / "toolchains" / "leanprover--lean4---v4.31.0" / "bin" / "lean"
    lean_which = shutil.which("lean")
    lean_bin = toolchain_lean if toolchain_lean.exists() else (Path(lean_which) if lean_which else toolchain_lean)
    if lean_bin.exists():
        proc = subprocess.run([str(lean_bin), str(LEAN_FILE)], capture_output=True, text=True, check=False)
        if "no default toolchain configured" not in proc.stderr:
            assert proc.returncode == 0
            out = proc.stdout + "\n" + proc.stderr
            assert "sorryAx" not in out
            assert "Quot.sound" not in out
            assert "Classical.choice" not in out
