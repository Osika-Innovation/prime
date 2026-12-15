"""Canonical PRIME Native Adaptive Nervous System (`prime.native`)."""

from prime.native.adaptive_resolution import (
    AdaptiveResolutionController,
    CompressedSensoryOperator,
    ModalityResolutionSpec,
    ModalityUncertaintyCalibrator,
    ResolutionTier,
    SemanticGravityMemory,
    embed_window_s15,
)
from prime.native.multimodal_adapters import (
    EpistemicClass,
    HumanBiofeedbackRecord,
    InferredGeometryEstimate,
    MacBookCoreWLANAdapter,
    OptionalRFAdapterSpec,
    RawRFMeasurement,
    infer_coarse_presence_from_rf,
    inventory_local_sensors,
    rayleigh_half_lambda_cm,
)
from prime.native.nervous_cell import (
    AdaptiveNervousCell,
    NervousCellConfig,
    OnlinePrequentialRLS,
    SubstrateProfile,
    SubstrateRouter,
    TheoremXFastForwarder,
    export_urc_executable_gene,
)
from prime.native.sensory_cortex import (
    ChannelSpec,
    EventDetectionAudit,
    MultimodalMovingObserverScheduler,
    PersistentSensoryCortex,
    SensoryCortexConfig,
)
from prime.native.unified_backend import (
    CIC2KConfig,
    UnifiedNativeBackend,
)

__all__ = [
    "AdaptiveNervousCell",
    "AdaptiveResolutionController",
    "CIC2KConfig",
    "ChannelSpec",
    "CompressedSensoryOperator",
    "EpistemicClass",
    "EventDetectionAudit",
    "HumanBiofeedbackRecord",
    "InferredGeometryEstimate",
    "MacBookCoreWLANAdapter",
    "ModalityResolutionSpec",
    "ModalityUncertaintyCalibrator",
    "MultimodalMovingObserverScheduler",
    "NervousCellConfig",
    "OnlinePrequentialRLS",
    "OptionalRFAdapterSpec",
    "PersistentSensoryCortex",
    "RawRFMeasurement",
    "ResolutionTier",
    "SemanticGravityMemory",
    "SensoryCortexConfig",
    "SubstrateProfile",
    "SubstrateRouter",
    "TheoremXFastForwarder",
    "UnifiedNativeBackend",
    "embed_window_s15",
    "export_urc_executable_gene",
    "infer_coarse_presence_from_rf",
    "inventory_local_sensors",
    "rayleigh_half_lambda_cm",
]
