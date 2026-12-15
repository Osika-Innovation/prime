"""PRIME Genesis — The Ship of Theseus Self-Compiling Runtime (`prime.theseus`).

Closes the full recursive self-compiling loop inside ONE minimal runtime connecting:
  - `MovingObserverOrganism` (Two-clock non-freezing wave + Moving Seam + FastSeams + 5/7 growth)
  - `AdaptiveNervousCell` & `SubstrateRouter` & `TheoremXFastForwarder` (EML #574)
  - `ExecutableGene` & `SphericalGeneJEPA` & `SharedFernLogosRegistry` (LOGOS DNA Bank 1/2)
  - `SiblingFoundry` (air-gapped Zone A `python3 -I` synthesis & validation jail)
  - Full-cost accounting (discovery, compilation, failed attempts, verification, rollback)
  - KIN `kin.crystallized_tool/v1` local-software crystallization export
"""

from prime.theseus.adaptive_memory import (
    AdaptiveMemoryConfig,
    AdaptiveResolutionMemory,
    SemanticPrototype,
    WorkingRecord,
)
from prime.theseus.free_will_discovery import (
    GeneOriginClass,
    GeneProvenance,
    autonomous_blind_discover_or_compose,
    get_prime_runtime_identity,
)
from prime.theseus.runtime import (
    CompiledCapability,
    CompositionContract,
    ExecutionOutcome,
    FullCostAccount,
    LiveHttpFrontierProvider,
    MeasuredApiUsage,
    ShipOfTheseusRuntime,
    ValidityContract,
    WorkflowKind,
    WorkflowTask,
    verify_composition_contract,
)
from prime.theseus.temporal_pincer import (
    AnalyticSADLSupplyRepair,
    KinGoalActionPincer,
    PincerActionPrescription,
    PincerConfig,
    PincerProposalResult,
    SADLDemandSupplyMonitor,
    SADLRegime,
    SADLReport,
    TemporalPincerOperator,
    run_pure_cem_control,
    sadl_excitation,
    sadl_regularizer_satisfaction,
    sadl_transmission,
)

__all__ = [
    "AdaptiveMemoryConfig",
    "AdaptiveResolutionMemory",
    "AnalyticSADLSupplyRepair",
    "CompiledCapability",
    "CompositionContract",
    "ExecutionOutcome",
    "FullCostAccount",
    "GeneOriginClass",
    "GeneProvenance",
    "autonomous_blind_discover_or_compose",
    "get_prime_runtime_identity",
    "KinGoalActionPincer",
    "LiveHttpFrontierProvider",
    "MeasuredApiUsage",
    "PincerActionPrescription",
    "PincerConfig",
    "PincerProposalResult",
    "SADLDemandSupplyMonitor",
    "SADLRegime",
    "SADLReport",
    "SemanticPrototype",
    "ShipOfTheseusRuntime",
    "TemporalPincerOperator",
    "ValidityContract",
    "WorkflowKind",
    "WorkflowTask",
    "WorkingRecord",
    "run_pure_cem_control",
    "sadl_excitation",
    "sadl_regularizer_satisfaction",
    "sadl_transmission",
    "verify_composition_contract",
]
