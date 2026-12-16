"""Consented Multimodal & Optional RF/Biofeedback Adapters for PRIME (`prime.native`).

Zero cross-repo imports (`holo.*`, `kin.*`, `cad.*`). Pure Python stdlib + NumPy,
with read-only macOS CoreWLAN (`ctypes`) and optional lazy `cv2` webcam probes.

Hard Engineering & Ethical Guardrails:
  - Read-only local hardware inventory first; never opens USB ports unprompted.
  - Strict separation between actual measured RF observables (`RawRFMeasurement`)
    and model-inferred geometry (`InferredGeometryEstimate`).
  - Strictly consented laboratory self-sensing only (`covert_or_through_wall = False`).
  - Compatible with ORACLE (`oracle.human_observation/v1`) and Crystal Harmony
    biofeedback contracts (zero flashing, zero active EM head stimulation,
    strictly air-gapped from crypto/trading, `SUBJECTIVE_REPORT` never mutates truth).
"""

from __future__ import annotations

import ctypes
import ctypes.util
from dataclasses import dataclass, asdict
from enum import Enum
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional


SPEED_OF_LIGHT_M_S = 299_792_458.0


class EpistemicClass(str, Enum):
    """ORACLE `oracle.human_observation/v1` immutable epistemic provenance tags."""

    MEASURED_EXTERNAL = "MEASURED_EXTERNAL"
    VERIFIED_FORMAL = "VERIFIED_FORMAL"
    HUMAN_HYPOTHESIS = "HUMAN_HYPOTHESIS"
    SUBJECTIVE_REPORT = "SUBJECTIVE_REPORT"


def rayleigh_half_lambda_cm(carrier_ghz: float) -> float:
    """Free-space half-wavelength diffraction scale c / (2 * f) in centimeters."""
    f_hz = max(float(carrier_ghz), 1e-6) * 1e9
    return round((SPEED_OF_LIGHT_M_S / (2.0 * f_hz)) * 100.0, 4)


@dataclass(frozen=True)
class RawRFMeasurement:
    """Actual physical RF scalar/vector observables — explicitly NOT an optical image."""

    adapter_kind: str  # "macbook_corewlan_rssi" | "esp32_s3_csi" | "uwb_dwm3000" | "mmwave_60ghz"
    carrier_ghz: float
    bandwidth_mhz: float
    rayleigh_half_lambda_cm: float
    rssi_dbm: Optional[float]
    noise_dbm: Optional[float]
    snr_db: Optional[float]
    tx_rate_mbps: Optional[float]
    complex_csi_available: bool
    complex_subcarrier_count: int
    interface_name: str
    epistemic_class: str = EpistemicClass.MEASURED_EXTERNAL.value
    consented_lab_only: bool = True
    covert_or_through_wall: bool = False
    raw_rf_is_not_3d_photograph: bool = True

    def __post_init__(self) -> None:
        if not self.consented_lab_only or self.covert_or_through_wall:
            raise PermissionError("RF sensing restricted strictly to consented non-covert lab use")
        if not self.raw_rf_is_not_3d_photograph:
            raise ValueError("raw_rf_is_not_3d_photograph invariant cannot be disabled")

    def digest_sha256(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class InferredGeometryEstimate:
    """Downstream model inference derived from RF measurements (distinct from raw RF)."""

    source_measurement_sha256: str
    adapter_kind: str
    diffraction_resolution_floor_cm: float
    confidence: float
    estimate_summary: str
    is_model_inference: bool = True
    is_direct_measurement: bool = False

    def __post_init__(self) -> None:
        if not self.is_model_inference or self.is_direct_measurement:
            raise ValueError("InferredGeometryEstimate must always be marked model inference, never direct physics")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HumanBiofeedbackRecord:
    """Conventional biofeedback / ORACLE human-interface record obeying safety firewalls."""

    channel: str  # "hrv_rr_ms" | "breath_rate_hz" | "keystroke_cadence_ms" | "room_elf_rm3100_ut"
    value: float
    epistemic_class: str = EpistemicClass.MEASURED_EXTERNAL.value
    subjective_confidence_c_subj: Optional[float] = None
    subjective_report_epistemic_class: str = EpistemicClass.SUBJECTIVE_REPORT.value
    subjective_allowed_to_mutate_truth: bool = False
    no_flashing_or_active_em: bool = True
    airgapped_from_crypto_and_trading: bool = True

    def __post_init__(self) -> None:
        if self.subjective_allowed_to_mutate_truth:
            raise ValueError("ORACLE firewall forbids SUBJECTIVE_REPORT from mutating formal truth weights")
        if not self.no_flashing_or_active_em or not self.airgapped_from_crypto_and_trading:
            raise ValueError("Crystal Harmony / ORACLE safety & airgap flags must stay True")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OptionalRFAdapterSpec:
    """Declarative hardware capability & physical limit spec for optional RF adapters."""

    adapter_kind: str
    typical_hardware: str
    carrier_ghz: float
    bandwidth_mhz: float
    rayleigh_half_lambda_cm: float
    complex_csi_available: bool
    complex_subcarrier_count: int
    approx_cost_usd: str
    physical_limit_note: str
    consented_lab_only: bool = True
    covert_or_through_wall: bool = False

    def __post_init__(self) -> None:
        if not self.consented_lab_only or self.covert_or_through_wall:
            raise PermissionError("Optional RF adapter specs must forbid covert or non-consented sensing")

    @classmethod
    def macbook_corewlan_rssi(cls) -> "OptionalRFAdapterSpec":
        return cls(
            adapter_kind="macbook_corewlan_rssi",
            typical_hardware="Apple MacBook Broadcom Wi-Fi en0 (CoreWLAN read-only)",
            carrier_ghz=5.0,
            bandwidth_mhz=80.0,
            rayleigh_half_lambda_cm=rayleigh_half_lambda_cm(5.0),
            complex_csi_available=False,
            complex_subcarrier_count=0,
            approx_cost_usd="$0 (built-in)",
            physical_limit_note="macOS driver hides complex OFDM CSI; exposes 1-dB integer RSSI/noise/SNR only.",
        )

    @classmethod
    def esp32_s3_csi(cls) -> "OptionalRFAdapterSpec":
        return cls(
            adapter_kind="esp32_s3_csi",
            typical_hardware="Espressif ESP32-S3 DevKit + official esp-csi over USB UART",
            carrier_ghz=2.4,
            bandwidth_mhz=40.0,
            rayleigh_half_lambda_cm=rayleigh_half_lambda_cm(2.4),
            complex_csi_available=True,
            complex_subcarrier_count=52,
            approx_cost_usd="$5-$10",
            physical_limit_note="6.25 cm half-wavelength diffraction floor; requires phase-offset calibration; NOT 3D imaging.",
        )

    @classmethod
    def uwb_dwm3000(cls) -> "OptionalRFAdapterSpec":
        return cls(
            adapter_kind="uwb_dwm3000",
            typical_hardware="Qorvo DWM3000 / Apple U2 6.5 GHz UWB impulse transceiver",
            carrier_ghz=6.5,
            bandwidth_mhz=500.0,
            rayleigh_half_lambda_cm=rayleigh_half_lambda_cm(6.5),
            complex_csi_available=True,
            complex_subcarrier_count=16,
            approx_cost_usd="$15-$25",
            physical_limit_note="Range resolution c/(2*BW)=30 cm at 500 MHz BW; ideal for consented TOF ranging, not pose meshes.",
        )

    @classmethod
    def mmwave_60ghz(cls) -> "OptionalRFAdapterSpec":
        return cls(
            adapter_kind="mmwave_60ghz",
            typical_hardware="60 GHz FMCW mmWave module (e.g. MR60BHA2 / IWR6843 class)",
            carrier_ghz=60.0,
            bandwidth_mhz=4000.0,
            rayleigh_half_lambda_cm=rayleigh_half_lambda_cm(60.0),
            complex_csi_available=True,
            complex_subcarrier_count=64,
            approx_cost_usd="$30-$60",
            physical_limit_note="2.5 mm wavelength (~3.75 cm range bin @ 4 GHz BW); true sub-cm breathing/HRV surface sensing.",
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class MacBookCoreWLANAdapter:
    """Read-only macOS CoreWLAN adapter via `ctypes` (zero packet injection, zero driver hacks)."""

    def __init__(self, *, consented_lab_only: bool = True) -> None:
        self.consented_lab_only = bool(consented_lab_only)
        self._initialized = False
        self._available = False
        self._iface: Any = None
        self._sel_name: Any = None
        self._sel_rssi: Any = None
        self._sel_noise: Any = None
        self._sel_tx: Any = None
        self._msg_ptr: Any = None
        self._msg_long: Any = None
        self._msg_dbl: Any = None
        self._msg_cstr: Any = None

    def _init_framework(self) -> bool:
        if self._initialized:
            return self._available
        self._initialized = True
        try:
            fw_path = "/System/Library/Frameworks/CoreWLAN.framework/CoreWLAN"
            objc_lib = ctypes.util.find_library("objc")
            if not objc_lib:
                return False
            objc = ctypes.cdll.LoadLibrary(objc_lib)
            ctypes.cdll.LoadLibrary(fw_path)
            objc.objc_getClass.restype = ctypes.c_void_p
            objc.objc_getClass.argtypes = [ctypes.c_char_p]
            objc.sel_registerName.restype = ctypes.c_void_p
            objc.sel_registerName.argtypes = [ctypes.c_char_p]

            self._msg_ptr = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
            self._msg_long = ctypes.CFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
            self._msg_dbl = ctypes.CFUNCTYPE(ctypes.c_double, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
            self._msg_cstr = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))

            cls_client = objc.objc_getClass(b"CWWiFiClient")
            client = self._msg_ptr(cls_client, objc.sel_registerName(b"sharedWiFiClient"))
            iface = self._msg_ptr(client, objc.sel_registerName(b"interface"))
            if not iface:
                return False

            self._iface = iface
            self._sel_name = objc.sel_registerName(b"interfaceName")
            self._sel_rssi = objc.sel_registerName(b"rssiValue")
            self._sel_noise = objc.sel_registerName(b"noiseMeasurement")
            self._sel_tx = objc.sel_registerName(b"transmitRate")
            self._sel_utf8 = objc.sel_registerName(b"UTF8String")
            self._available = True
            return True
        except Exception:
            self._available = False
            return False

    def read(self) -> Optional[RawRFMeasurement]:
        """Read current interface RSSI, noise floor, SNR, and PHY TX rate without mutating state."""
        if not self._init_framework():
            return None
        rssi = int(self._msg_long(self._iface, self._sel_rssi))
        noise = int(self._msg_long(self._iface, self._sel_noise))
        tx_rate = float(self._msg_dbl(self._iface, self._sel_tx))
        ns_name = self._msg_ptr(self._iface, self._sel_name)
        iface_name = "en0"
        if ns_name:
            raw_b = self._msg_cstr(ns_name, self._sel_utf8)
            if raw_b:
                iface_name = raw_b.decode("utf-8", errors="ignore")
        # Treat disconnected sentinel rssi==0 cleanly
        connected = rssi < 0 and noise < 0
        snr = float(rssi - noise) if connected else 0.0
        return RawRFMeasurement(
            adapter_kind="macbook_corewlan_rssi",
            carrier_ghz=5.0,
            bandwidth_mhz=80.0,
            rayleigh_half_lambda_cm=rayleigh_half_lambda_cm(5.0),
            rssi_dbm=float(rssi) if connected else None,
            noise_dbm=float(noise) if connected else None,
            snr_db=snr if connected else None,
            tx_rate_mbps=round(tx_rate, 2) if connected else 0.0,
            complex_csi_available=False,
            complex_subcarrier_count=0,
            interface_name=iface_name,
            epistemic_class=EpistemicClass.MEASURED_EXTERNAL.value,
            consented_lab_only=self.consented_lab_only,
            covert_or_through_wall=False,
            raw_rf_is_not_3d_photograph=True,
        )


def infer_coarse_presence_from_rf(raw: RawRFMeasurement, baseline_snr_db: float = 25.0) -> InferredGeometryEstimate:
    """Convert raw RF telemetry into a downstream inferred estimate (strictly non-pictorial)."""
    if raw.snr_db is None:
        return InferredGeometryEstimate(
            source_measurement_sha256=raw.digest_sha256(),
            adapter_kind=raw.adapter_kind,
            diffraction_resolution_floor_cm=raw.rayleigh_half_lambda_cm,
            confidence=0.0,
            estimate_summary="rf_link_disconnected_or_unavailable",
        )
    delta = float(raw.snr_db) - float(baseline_snr_db)
    summary = "link_attenuation_shift" if abs(delta) > 3.0 else "link_steady_single_scalar"
    conf = min(0.95, abs(delta) / 10.0) if not raw.complex_csi_available else min(0.98, 0.4 + abs(delta) / 10.0)
    return InferredGeometryEstimate(
        source_measurement_sha256=raw.digest_sha256(),
        adapter_kind=raw.adapter_kind,
        diffraction_resolution_floor_cm=raw.rayleigh_half_lambda_cm,
        confidence=round(conf, 4),
        estimate_summary=summary,
    )


def inventory_local_sensors(*, probe_webcam_hardware: bool = False) -> Dict[str, Any]:
    """Perform a non-intrusive, read-only inventory of attached & built-in sensory hardware.

    Webcam hardware (`cv2.VideoCapture(0)`) is NOT opened unless explicitly
    requested (`probe_webcam_hardware=True` or `PRIME_ALLOW_WEBCAM=1`), so routine
    tests and background checks never activate the camera LED.
    """
    cw = MacBookCoreWLANAdapter()
    rf_sample = cw.read()

    # Check USB serial devices strictly via filesystem glob (never opens or writes serial ports)
    dev_dir = Path("/dev")
    usb_modems = sorted(str(p.name) for p in dev_dir.glob("cu.usbmodem*")) if dev_dir.exists() else []
    usb_serials = sorted(str(p.name) for p in dev_dir.glob("cu.usbserial*")) if dev_dir.exists() else []

    allow_cam = bool(probe_webcam_hardware or os.environ.get("PRIME_ALLOW_WEBCAM") == "1")
    cam_avail = False
    cam_backend = "opt_in_disabled_by_default"
    if allow_cam:
        try:
            import cv2  # type: ignore

            cap = cv2.VideoCapture(0)
            cam_avail = bool(cap.isOpened())
            cap.release()
            cam_backend = "opencv_avfoundation" if cam_avail else "opencv_not_opened"
        except Exception:
            cam_backend = "opencv_not_installed"

    return {
        "read_only_inventory": True,
        "serial_ports_opened": False,
        "raw_media_saved_to_disk": False,
        "native_os_telemetry": {
            "available": True,
            "loadavg_1m": round(float(os.getloadavg()[0]), 3),
        },
        "corewlan_wifi": {
            "available": rf_sample is not None,
            "complex_csi_available": False,
            "sample": rf_sample.to_dict() if rf_sample is not None else None,
        },
        "optical_webcam": {
            "available": cam_avail,
            "hardware_probed": bool(allow_cam),
            "backend": cam_backend,
        },
        "usb_external_boards": {
            "usbmodem_ports": usb_modems,
            "usbserial_ports": usb_serials,
            "pot_rp2350_or_esp32_attached": len(usb_modems) + len(usb_serials) > 0,
            "esp32_s3_csi_attached": False,
            "uwb_dev_board_attached": False,
            "mmwave_60ghz_attached": False,
        },
        "optional_rf_adapter_catalog": [
            OptionalRFAdapterSpec.macbook_corewlan_rssi().to_dict(),
            OptionalRFAdapterSpec.esp32_s3_csi().to_dict(),
            OptionalRFAdapterSpec.uwb_dwm3000().to_dict(),
            OptionalRFAdapterSpec.mmwave_60ghz().to_dict(),
        ],
    }
