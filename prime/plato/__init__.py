"""Project Plato Universal Geometry Compiler & Adaptive Mathematical Language."""

from prime.plato.adaptive_language import (
    AdaptiveMathLanguageEngine,
    GROWTH_OP_PROPERTIES,
    GrowthOpKind,
    brent_discovery_cost_gate,
    compare_meta_jepa_merges,
    discover_affine_chebyshev_conjugacy,
    kitamasa_fast_forward,
)
from prime.plato.continual_benchmark import run_continual_benchmark
from prime.plato.geometry_compiler import (
    SolenoidState,
    compile_selective_solenoid_chart,
    run_weierstrass_bridge_experiment,
    weierstrass_dlog_seam_guard,
)
from prime.plato.periodic_catalogue import (
    ChebConjugacyPrimitive,
    ComputationalMolecule,
    EXECUTABLE_PRIMITIVE_CATALOGUE,
    ExecutablePrimitive,
    PrimitiveSpec,
    select_primitive_for_workload,
)

__all__ = [
    "AdaptiveMathLanguageEngine",
    "ChebConjugacyPrimitive",
    "ComputationalMolecule",
    "EXECUTABLE_PRIMITIVE_CATALOGUE",
    "ExecutablePrimitive",
    "GROWTH_OP_PROPERTIES",
    "GrowthOpKind",
    "PrimitiveSpec",
    "SolenoidState",
    "brent_discovery_cost_gate",
    "compare_meta_jepa_merges",
    "compile_selective_solenoid_chart",
    "discover_affine_chebyshev_conjugacy",
    "kitamasa_fast_forward",
    "run_continual_benchmark",
    "run_weierstrass_bridge_experiment",
    "select_primitive_for_workload",
    "weierstrass_dlog_seam_guard",
]
