"""PRIME Frontier SSM package — Mamba-3 complex rotations, Dual-Torus Cracked Seam,
C-SiLIF binary spike communication, and CIM-SSM quantized weights.
"""

from .cracked_seam_ssm import (
    PRESET_VARIANTS,
    CrackedSeamConfig,
    DualTorusCrackedSeamSSM,
    quantize_ternary,
)

__all__ = [
    "CrackedSeamConfig",
    "DualTorusCrackedSeamSSM",
    "PRESET_VARIANTS",
    "quantize_ternary",
]
