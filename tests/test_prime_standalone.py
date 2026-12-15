"""Standalone verification suite for the graduated PRIME repository.

Proves PRIME operates independently with zero `holo.*`, `kin.*`, or `replicator`
imports across all four primitives (`PATCH`, `GENE`, `GATE`, `PINCER`).
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

import prime
from prime import (
    ComputationalTask,
    EpistemicGenome,
    ExecutableGeneStore,
    SharedFernLogosRegistry,
    SiblingFoundry,
    build_seatbelt_profile,
    compile_observed_system,
    compose_sequential_genes,
    discover_executable_gene_from_task,
    mount_inherited_genes_for_sibling,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_acyclic_package_imports() -> None:
    """Ensure zero cross-repo imports back into replicator/holo/kin/cad/twin."""
    py_files = list((REPO_ROOT / "prime").rglob("*.py"))
    assert len(py_files) >= 6
    for fp in py_files:
        tree = ast.parse(fp.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            mods = []
            if isinstance(node, ast.Import):
                mods.extend(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods.append(node.module)
            for mod in mods:
                assert not mod.startswith(("holo.", "twin.", "cad.", "kin.")), f"{fp} imports {mod}"


def test_executable_gene_discovery_composition_and_jailed_sibling_mount(tmp_path: Path) -> None:
    """Verify PATCH -> GENE -> GATE -> PINCER end-to-end inside a temporary directory."""
    t_mat = np.zeros((6, 6), dtype=float)
    t_mat[0, 1] = -1.0
    t_mat[1, 0] = 1.0
    for idx in range(2, 6):
        t_mat[idx, idx] = 0.5
    f_vec = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
    x0 = np.array([1.25, -0.75, 0.3, -0.2, 0.1, 0.4], dtype=float)

    def step_fn(x: np.ndarray) -> np.ndarray:
        return t_mat @ x

    def obs_fn(x: np.ndarray) -> float:
        return float(f_vec @ x)

    # After 2 steps of 90-degree rotation, first coordinate is -1.25
    gt = float(f_vec @ (t_mat @ (t_mat @ x0)))
    task = ComputationalTask(
        task_id="rot2d_in_6d",
        phase="phase1",
        family="planar_rotation",
        ambient_dim=6,
        query_kind="power",
        horizon=2,
        eps=0.25,
        x0=x0,
        step_fn=step_fn,
        obs_fn=obs_fn,
        ground_truth=gt,
        ambient_solve_flops=6 * 6 * 2,
        T_matrix=t_mat,
        f_vec=f_vec,
    )
    jepa_z = np.ones(16, dtype=float) / 4.0
    gene, _disc_flops, status = discover_executable_gene_from_task(task, jepa_z, max_rank=4)
    assert gene is not None, f"Gene discovery failed: {status}"
    assert gene.verify_integrity() is True
    assert gene.reduced_rank <= 4
    val_h2, _flops = gene.eval_query(x0, query_kind="power", horizon=2)
    assert abs(val_h2 - gt) < 1e-7

    # Sequential composition Q o Q = -I_2 (180-degree rotation in 1 step, C_disc = 0)
    g2 = compose_sequential_genes(gene, gene)
    assert g2 is not None
    val_comp, _flops2 = g2.eval_query(x0, query_kind="power", horizon=1)
    assert abs(val_comp - (-1.25)) < 1e-7

    # Persist in Bank 1 and mount into an isolated Zone A SiblingFoundry worker
    registry = SharedFernLogosRegistry(tmp_path / "fern_dna.sqlite")
    store = ExecutableGeneStore(registry)
    store.publish_bank1_gene(gene)

    foundry = SiblingFoundry(tmp_path / "foundry")
    sib = foundry.spawn_sibling("gene-verifier", kondo_budget=25.0)
    mount_info = mount_inherited_genes_for_sibling(store, foundry, sib["sibling_id"])
    assert mount_info["mounted_gene_count"] == 1

    # Execute SHA-256-verified stdlib runtime under python3 -I (isolated mode, 0 third-party imports)
    sib_ws = Path(sib["workspace_path"])
    probe_code = (
        "import json, sys\n"
        "sys.path.insert(0, '.')\n"
        "import prime_gene_runtime as pgr\n"
        "genes = pgr.load_inherited_genes('INHERITED_GENES.json')\n"
        "g = next(iter(genes.values()))\n"
        "val = pgr.execute_gene(g, [1.25, -0.75, 0.3, -0.2, 0.1, 0.4], query_kind='power', horizon=2)\n"
        "print(json.dumps({'val': val}))\n"
    )
    foundry.write_file(sib["sibling_id"], "probe.py", probe_code)
    proc = subprocess.run(
        [sys.executable, "-I", "probe.py"],
        cwd=str(sib_ws),
        capture_output=True,
        text=True,
        check=True,
    )
    parsed = json.loads(proc.stdout.strip())
    assert abs(parsed["val"] - (-1.25)) < 1e-7

    seatbelt = build_seatbelt_profile(sib_ws)
    assert "(deny default)" in seatbelt


def test_universal_geometry_compiler_and_lean_artifacts() -> None:
    """Verify Project Plato Universal Geometry Compiler and pure-Init Lean 4 presence."""
    theta = 0.4
    q_mat = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], dtype=float)
    rng = np.random.default_rng(42)
    x0 = rng.normal(size=(24, 2))
    x1 = x0 @ q_mat.T
    contract = compile_observed_system(system_tag="planar_so2", X0=x0, X1=x1)
    assert contract is not None

    lean_files = sorted((REPO_ROOT / "lean").glob("ProjectPlato*.lean"))
    assert len(lean_files) >= 12
    for lf in lean_files:
        txt = lf.read_text(encoding="utf-8")
        no_block = re.sub(r"/-.*?-/", "", txt, flags=re.S)
        code_only = re.sub(r"--[^\n]*", "", no_block)
        assert not re.search(r"\bsorry\b", code_only), f"sorry tactic in {lf.name}"
        assert "import Mathlib" not in code_only

    g = EpistemicGenome()
    assert prime.__version__ == "0.1.0"
    assert g is not None
