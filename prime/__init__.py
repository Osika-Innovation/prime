"""PRIME — Independent Representation Discovery & Recursive Intelligence Kernel.

Four irreducible primitives (TempleOS ethos):
  1. PATCH  — Bounded probe screen & single-pass observation cache (`TaskProbeCache`).
  2. GENE   — Content-addressed validity-guarded intertwiner (`ExecutableGene`: E o T = Q o E + Delta, f = D o E).
  3. GATE   — Deterministic non-circular verifier + Kirchhoff `K_eff = 0.0` Bank-2 quarantine.
  4. PINCER — Air-gapped Zone A creative sandbox (`SiblingFoundry`) <-> Zone B signed manifest boundary.
"""

from prime.genes.executable_gene_kernel import (
    ComputationalTask,
    ExecutableGene,
    ExecutableGeneStore,
    PrimeIntelligenceKernel,
    SphericalGeneJEPA,
    TaskProbeCache,
    build_task_probe_cache,
    compose_direct_sum_genes,
    compose_sequential_genes,
    discover_executable_gene_from_task,
    mount_inherited_genes_for_sibling,
    validate_gene_on_task,
)
from prime.genes.genesis_dna_runtime import SharedFernLogosRegistry
from prime.minimal.genome import EpistemicGenome, Gene, stable_digest
from prime.plato.geometry_compiler import (
    FullCostLedger,
    GeometryChartContract,
    SectorDecomposition,
    TransformationKind,
    compile_observed_system,
)
from prime.sandbox.sibling_foundry import SiblingFoundry, build_seatbelt_profile

__version__ = "0.1.0"

__all__ = [
    "ComputationalTask",
    "EpistemicGenome",
    "ExecutableGene",
    "ExecutableGeneStore",
    "FullCostLedger",
    "Gene",
    "GeometryChartContract",
    "PrimeIntelligenceKernel",
    "SectorDecomposition",
    "SharedFernLogosRegistry",
    "SiblingFoundry",
    "SphericalGeneJEPA",
    "TaskProbeCache",
    "TransformationKind",
    "__version__",
    "build_seatbelt_profile",
    "build_task_probe_cache",
    "compile_observed_system",
    "compose_direct_sum_genes",
    "compose_sequential_genes",
    "discover_executable_gene_from_task",
    "mount_inherited_genes_for_sibling",
    "stable_digest",
    "validate_gene_on_task",
]
