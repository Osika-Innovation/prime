"""PRIME — Independent Representation Discovery & Recursive Intelligence Kernel.

Four irreducible primitives (TempleOS ethos):
  1. PATCH  — Bounded probe screen & single-pass observation cache (`TaskProbeCache`).
  2. GENE   — Content-addressed validity-guarded intertwiner (`ExecutableGene`: E o T = Q o E + Delta, f = D o E).
  3. GATE   — Deterministic non-circular verifier + Kirchhoff `K_eff = 0.0` Bank-2 quarantine.
  4. PINCER — Air-gapped Zone A creative sandbox (`SiblingFoundry`) <-> Zone B signed manifest boundary.
"""

from prime.embodiment.live_eye import (
    LiveEyeConfig,
    LiveEyeEngine,
    LiveEyeStepResult,
    SensoryAction,
    SensoryConsentPolicy,
)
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
from prime.native.nervous_cell import (
    AdaptiveNervousCell,
    NervousCellConfig,
    OnlinePrequentialRLS,
    SubstrateProfile,
    SubstrateRouter,
    TheoremXFastForwarder,
    export_urc_executable_gene,
)
from prime.observer.moving_observer import (
    BinaryBoundaryCodec,
    CoherentBlockSeamScheduler,
    CouplingGeometry,
    EventPreservationCertificate,
    FastSeamsMemory,
    LocalTopology57Adapter,
    MovingObserverConfig,
    MovingObserverOrganism,
    ObserverStepReport,
    TiedFeedbackEqPropHead,
)
from prime.plato.geometry_compiler import (
    FullCostLedger,
    GeometryChartContract,
    SectorDecomposition,
    TransformationKind,
    compile_observed_system,
)
from prime.sandbox.sibling_foundry import SiblingFoundry, build_seatbelt_profile
from prime.serve.daemon import PrimeRuntimeContext, create_prime_server
from prime.ssm.cracked_seam_ssm import (
    CrackedSeamConfig,
    DualTorusCrackedSeamSSM,
    PRESET_VARIANTS,
    quantize_ternary,
)
from prime.theseus.adaptive_memory import (
    AdaptiveMemoryConfig,
    AdaptiveResolutionMemory,
    SemanticPrototype,
    WorkingRecord,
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

__version__ = "0.1.0"

__all__ = [
    "AdaptiveMemoryConfig",
    "AdaptiveNervousCell",
    "AdaptiveResolutionMemory",
    "BinaryBoundaryCodec",
    "CoherentBlockSeamScheduler",
    "CompiledCapability",
    "CompositionContract",
    "ComputationalTask",
    "CouplingGeometry",
    "CrackedSeamConfig",
    "DualTorusCrackedSeamSSM",
    "EpistemicGenome",
    "EventPreservationCertificate",
    "ExecutableGene",
    "ExecutableGeneStore",
    "ExecutionOutcome",
    "FastSeamsMemory",
    "FullCostAccount",
    "FullCostLedger",
    "Gene",
    "GeometryChartContract",
    "LiveEyeConfig",
    "LiveEyeEngine",
    "LiveEyeStepResult",
    "LiveHttpFrontierProvider",
    "LocalTopology57Adapter",
    "MeasuredApiUsage",
    "MovingObserverConfig",
    "MovingObserverOrganism",
    "NervousCellConfig",
    "ObserverStepReport",
    "OnlinePrequentialRLS",
    "PRESET_VARIANTS",
    "PrimeIntelligenceKernel",
    "PrimeRuntimeContext",
    "SectorDecomposition",
    "SemanticPrototype",
    "SensoryAction",
    "SensoryConsentPolicy",
    "SharedFernLogosRegistry",
    "ShipOfTheseusRuntime",
    "SiblingFoundry",
    "SphericalGeneJEPA",
    "SubstrateProfile",
    "SubstrateRouter",
    "TaskProbeCache",
    "TheoremXFastForwarder",
    "TiedFeedbackEqPropHead",
    "TransformationKind",
    "ValidityContract",
    "WorkflowKind",
    "WorkflowTask",
    "WorkingRecord",
    "__version__",
    "build_seatbelt_profile",
    "build_task_probe_cache",
    "compile_observed_system",
    "compose_direct_sum_genes",
    "compose_sequential_genes",
    "create_prime_server",
    "discover_executable_gene_from_task",
    "export_urc_executable_gene",
    "mount_inherited_genes_for_sibling",
    "quantize_ternary",
    "stable_digest",
    "validate_gene_on_task",
    "verify_composition_contract",
]
