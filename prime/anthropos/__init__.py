"""PROJECT ANTHROPOS — The Computational Anatomy of PRIME (`prime.anthropos`).

Clean-room Apache-2.0 CPU implementation of the Heart-Mind-Observer organism,
Embryonic Pinched-Torus self-differentiating field, geometric derivations,
6-arm experimental laboratory, and Plato's Key streaming voice embodiment.
Uses PEP 562 lazy attribute export so `-W error -m ...` invocations remain
warning-free.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "AnthroposConfig": ("prime.anthropos.core", "AnthroposConfig"),
    "AnthroposOrganism": ("prime.anthropos.core", "AnthroposOrganism"),
    "CadenceAdapterContract": ("prime.anthropos.core", "CadenceAdapterContract"),
    "EquilibriumSemanticCortex": ("prime.anthropos.core", "EquilibriumSemanticCortex"),
    "ExternalTruthGate": ("prime.anthropos.core", "ExternalTruthGate"),
    "MovingSeamGate": ("prime.anthropos.core", "MovingSeamGate"),
    "OrganismStepResult": ("prime.anthropos.core", "OrganismStepResult"),
    "ToroidalHeart": ("prime.anthropos.core", "ToroidalHeart"),
    "TwelvePortObserver": ("prime.anthropos.core", "TwelvePortObserver"),
    "EmbryoConfig": ("prime.anthropos.embryo", "EmbryoConfig"),
    "EmbryonicPinchedTorus": ("prime.anthropos.embryo", "EmbryonicPinchedTorus"),
    "run_embryo_morphogenesis_lab": ("prime.anthropos.embryo", "run_embryo_morphogenesis_lab"),
    "analyze_golden_winding_and_cat": ("prime.anthropos.geometry_lab", "analyze_golden_winding_and_cat"),
    "analyze_tiling_euler_defects": ("prime.anthropos.geometry_lab", "analyze_tiling_euler_defects"),
    "evaluate_port_geometry": ("prime.anthropos.geometry_lab", "evaluate_port_geometry"),
    "generate_port_geometry": ("prime.anthropos.geometry_lab", "generate_port_geometry"),
    "icosahedral_12_ports": ("prime.anthropos.geometry_lab", "icosahedral_12_ports"),
    "run_geometry_laboratory": ("prime.anthropos.geometry_lab", "run_geometry_laboratory"),
    "run_anthropos_benchmark_suite": ("prime.anthropos.bench_laboratory", "run_anthropos_benchmark_suite"),
    "ContinuousVoiceOrganism": ("prime.anthropos.voice_plato_lab", "ContinuousVoiceOrganism"),
    "plato_key_exact_similarity_audit": ("prime.anthropos.voice_plato_lab", "plato_key_exact_similarity_audit"),
    "run_voice_plato_laboratory": ("prime.anthropos.voice_plato_lab", "run_voice_plato_laboratory"),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = _EXPORTS[name]
    mod = import_module(mod_name)
    return getattr(mod, attr_name)
