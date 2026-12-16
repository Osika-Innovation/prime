"""PROJECT VIVA — The Living Voice of PRIME (`prime.viva`)."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "ChiralDuplexResult": ("prime.viva.audio_duplex", "ChiralDuplexResult"),
    "CausalStateMachine": ("prime.viva.causal_mechanics", "CausalStateMachine"),
    "CompiledTemporalOption": ("prime.viva.causal_mechanics", "CompiledTemporalOption"),
    "ComputationalDnaGenome": ("prime.viva.causal_mechanics", "ComputationalDnaGenome"),
    "benchmark_temporal_compression": ("prime.viva.causal_mechanics", "benchmark_temporal_compression"),
    "benchmark_whirlpool_turnover_identity": ("prime.viva.causal_mechanics", "benchmark_whirlpool_turnover_identity"),
    "run_causal_viva_experiment": ("prime.viva.causal_mechanics", "run_causal_viva_experiment"),
    "VivaAudioDuplex": ("prime.viva.audio_duplex", "VivaAudioDuplex"),
    "benchmark_audio_duplex_vs_baselines": ("prime.viva.audio_duplex", "benchmark_audio_duplex_vs_baselines"),
    "CandidateUpdateProposal": ("prime.viva.continual_learning", "CandidateUpdateProposal"),
    "RollbackCheckpoint": ("prime.viva.continual_learning", "RollbackCheckpoint"),
    "VivaContinualLearner": ("prime.viva.continual_learning", "VivaContinualLearner"),
    "benchmark_continual_learning": ("prime.viva.continual_learning", "benchmark_continual_learning"),
    "audit_plato_12port_voice_ssm": ("prime.viva.plato_voice_bridge", "audit_plato_12port_voice_ssm"),
    "PROVENANCE_CATALOG": ("prime.viva.runtime", "PROVENANCE_CATALOG"),
    "VivaConfig": ("prime.viva.runtime", "VivaConfig"),
    "VivaLivingVoiceRuntime": ("prime.viva.runtime", "VivaLivingVoiceRuntime"),
    "create_viva_server": ("prime.viva.server", "create_viva_server"),
    "dispatch_viva_get": ("prime.viva.server", "dispatch_viva_get"),
    "dispatch_viva_post": ("prime.viva.server", "dispatch_viva_post"),
    "SixLayerInformationLedger": ("prime.viva.session_geometry", "SixLayerInformationLedger"),
    "apply_group_move_to_phases": ("prime.viva.session_geometry", "apply_group_move_to_phases"),
    "benchmark_session_geometry": ("prime.viva.session_geometry", "benchmark_session_geometry"),
    "encode_session_coordinate": ("prime.viva.session_geometry", "encode_session_coordinate"),
    "restore_session_coordinate": ("prime.viva.session_geometry", "restore_session_coordinate"),
    "DEFAULT_FAST_MODEL": ("prime.viva.neural_plato_core", "DEFAULT_FAST_MODEL"),
    "DEFAULT_PRIMARY_MODEL": ("prime.viva.neural_plato_core", "DEFAULT_PRIMARY_MODEL"),
    "DeterministicHeadlessBackend": ("prime.viva.neural_plato_core", "DeterministicHeadlessBackend"),
    "MlxQwenNeuralBackend": ("prime.viva.neural_plato_core", "MlxQwenNeuralBackend"),
    "PlatoNeuralCore": ("prime.viva.neural_plato_core", "PlatoNeuralCore"),
    "PlatoSpectralFastWeightMemory": ("prime.viva.neural_plato_core", "PlatoSpectralFastWeightMemory"),
    "KokoroVoiceEngine": ("prime.viva.neural_voice", "KokoroVoiceEngine"),
    "SkydiveAsyncExecutor": ("prime.viva.skydive_agent", "SkydiveAsyncExecutor"),
    "AffectiveHeartState": ("prime.viva.vocal_organ", "AffectiveHeartState"),
    "ContinuousPresenceOrganism": ("prime.viva.vocal_organ", "ContinuousPresenceOrganism"),
    "CoupledVocalTractResonator": ("prime.viva.vocal_organ", "CoupledVocalTractResonator"),
    "MoshiMlxAdapterSpec": ("prime.viva.vocal_organ", "MoshiMlxAdapterSpec"),
    "RespiratoryHeartOscillator": ("prime.viva.vocal_organ", "RespiratoryHeartOscillator"),
    "benchmark_vocal_organ": ("prime.viva.vocal_organ", "benchmark_vocal_organ"),
    "LivePresenceHub": ("prime.viva.full_duplex_ws", "LivePresenceHub"),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = _EXPORTS[name]
    mod = import_module(mod_name)
    return getattr(mod, attr_name)
