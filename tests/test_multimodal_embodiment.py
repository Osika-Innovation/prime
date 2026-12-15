"""Tests for multimodal, RF/biofeedback, and Moving Observer channel skipping in `prime.native`."""

from __future__ import annotations

import math
import sys

import numpy as np
import pytest

from prime.native import (
    ChannelSpec,
    EpistemicClass,
    HumanBiofeedbackRecord,
    InferredGeometryEstimate,
    MacBookCoreWLANAdapter,
    MultimodalMovingObserverScheduler,
    OptionalRFAdapterSpec,
    RawRFMeasurement,
    infer_coarse_presence_from_rf,
    inventory_local_sensors,
    rayleigh_half_lambda_cm,
)


def test_01_rayleigh_half_lambda_physics_bounds() -> None:
    assert rayleigh_half_lambda_cm(2.4) == pytest.approx(6.2457, abs=1e-2)
    assert rayleigh_half_lambda_cm(5.0) == pytest.approx(2.9979, abs=1e-2)
    assert rayleigh_half_lambda_cm(60.0) == pytest.approx(0.2498, abs=1e-2)


def test_02_raw_rf_forbids_covert_or_3d_photograph_claims() -> None:
    with pytest.raises(PermissionError):
        RawRFMeasurement(
            adapter_kind="esp32_s3_csi",
            carrier_ghz=2.4,
            bandwidth_mhz=40.0,
            rayleigh_half_lambda_cm=6.25,
            rssi_dbm=-55.0,
            noise_dbm=-92.0,
            snr_db=37.0,
            tx_rate_mbps=72.0,
            complex_csi_available=True,
            complex_subcarrier_count=52,
            interface_name="ttyUSB0",
            covert_or_through_wall=True,
        )
    with pytest.raises(ValueError):
        RawRFMeasurement(
            adapter_kind="macbook_corewlan_rssi",
            carrier_ghz=5.0,
            bandwidth_mhz=80.0,
            rayleigh_half_lambda_cm=3.0,
            rssi_dbm=-62.0,
            noise_dbm=-94.0,
            snr_db=32.0,
            tx_rate_mbps=585.0,
            complex_csi_available=False,
            complex_subcarrier_count=0,
            interface_name="en0",
            raw_rf_is_not_3d_photograph=False,
        )


def test_03_inferred_geometry_strictly_separated_from_raw_rf() -> None:
    raw = RawRFMeasurement(
        adapter_kind="macbook_corewlan_rssi",
        carrier_ghz=5.0,
        bandwidth_mhz=80.0,
        rayleigh_half_lambda_cm=rayleigh_half_lambda_cm(5.0),
        rssi_dbm=-65.0,
        noise_dbm=-94.0,
        snr_db=29.0,
        tx_rate_mbps=585.0,
        complex_csi_available=False,
        complex_subcarrier_count=0,
        interface_name="en0",
    )
    est = infer_coarse_presence_from_rf(raw, baseline_snr_db=24.0)
    assert isinstance(est, InferredGeometryEstimate)
    assert est.source_measurement_sha256 == raw.digest_sha256()
    assert est.is_model_inference is True
    assert est.is_direct_measurement is False
    assert raw.epistemic_class == EpistemicClass.MEASURED_EXTERNAL.value


def test_04_optional_rf_adapter_catalog_specs_consistent() -> None:
    specs = [
        OptionalRFAdapterSpec.macbook_corewlan_rssi(),
        OptionalRFAdapterSpec.esp32_s3_csi(),
        OptionalRFAdapterSpec.uwb_dwm3000(),
        OptionalRFAdapterSpec.mmwave_60ghz(),
    ]
    assert specs[0].complex_csi_available is False
    assert specs[1].complex_subcarrier_count == 52
    assert specs[3].rayleigh_half_lambda_cm < 0.30
    assert all(s.consented_lab_only and (not s.covert_or_through_wall) for s in specs)


def test_05_oracle_crystal_harmony_biofeedback_firewalls() -> None:
    rec = HumanBiofeedbackRecord(channel="breath_rate_hz", value=0.12, subjective_confidence_c_subj=0.65)
    assert rec.epistemic_class == EpistemicClass.MEASURED_EXTERNAL.value
    assert rec.subjective_report_epistemic_class == EpistemicClass.SUBJECTIVE_REPORT.value
    assert rec.subjective_allowed_to_mutate_truth is False
    assert rec.no_flashing_or_active_em is True
    assert rec.airgapped_from_crypto_and_trading is True

    with pytest.raises(ValueError):
        HumanBiofeedbackRecord(channel="hrv_rr_ms", value=820.0, subjective_allowed_to_mutate_truth=True)
    with pytest.raises(ValueError):
        HumanBiofeedbackRecord(channel="room_elf_rm3100_ut", value=42.0, no_flashing_or_active_em=False)


def test_06_read_only_sensor_inventory_never_opens_usb_or_saves_media() -> None:
    inv = inventory_local_sensors()
    assert inv["read_only_inventory"] is True
    assert inv["serial_ports_opened"] is False
    assert inv["raw_media_saved_to_disk"] is False
    assert inv["native_os_telemetry"]["available"] is True
    assert len(inv["optional_rf_adapter_catalog"]) == 4


@pytest.mark.skipif(sys.platform != "darwin", reason="MacBook CoreWLAN adapter requires macOS")
def test_07_live_macbook_corewlan_adapter_reads_cleanly_on_darwin() -> None:
    cw = MacBookCoreWLANAdapter()
    rf = cw.read()
    assert rf is not None
    assert rf.complex_csi_available is False
    assert rf.raw_rf_is_not_3d_photograph is True


def test_08_moving_observer_reduces_expensive_wakes_and_skips_quiet_intervals() -> None:
    specs = [
        ChannelSpec("native_telemetry", "os_telemetry", sensor_read_energy_uj=15.0, always_on_tier=True, quiet_delta_eps=0.005),
        ChannelSpec("rf_corewlan", "rf_rssi", sensor_read_energy_uj=25.0, always_on_tier=True, quiet_delta_eps=0.005),
        ChannelSpec("optical_webcam", "optical_luma", sensor_read_energy_uj=4200.0, always_on_tier=False, quiet_delta_eps=0.005),
    ]
    T = 96
    t_arr = np.full(T, 0.25, dtype=np.float64)
    r_arr = np.full(T, 0.40, dtype=np.float64)
    o_arr = np.full(T, 0.50, dtype=np.float64)
    labels = [False] * T
    # Inject 2 cross-modal spikes (detected via cheap tier waking optical)
    for k in (35, 72):
        t_arr[k] += 1.5
        r_arr[k] += 1.2
        o_arr[k] += 1.4
        labels[k] = True

    s_all = MultimodalMovingObserverScheduler(specs, heartbeat_every=8)
    s_dyn = MultimodalMovingObserverScheduler(specs, heartbeat_every=8)
    for idx in range(T):
        rd = {"native_telemetry": t_arr[idx], "rf_corewlan": r_arr[idx], "optical_webcam": o_arr[idx]}
        s_all.step_tick(rd, policy="always_on_all_channels", ground_truth_event=labels[idx])
        s_dyn.step_tick(rd, policy="moving_observer_dynamic", ground_truth_event=labels[idx])

    sum_all = s_all.summary()
    sum_dyn = s_dyn.summary()
    assert sum_dyn["wake_counts"]["optical_webcam"] < 0.35 * sum_all["wake_counts"]["optical_webcam"]
    assert sum_dyn["total_certified_skips"] > 100
    assert sum_dyn["total_system_energy_mj"] < 0.50 * sum_all["total_system_energy_mj"]
    assert sum_dyn["event_detection_audit"]["tp"] == 2
    assert sum_dyn["event_detection_audit"]["fn"] == 0


def test_09_moving_observer_honestly_reports_inter_heartbeat_optical_only_misses() -> None:
    specs = [
        ChannelSpec("native_telemetry", "os_telemetry", sensor_read_energy_uj=15.0, always_on_tier=True, quiet_delta_eps=0.005),
        ChannelSpec("optical_webcam", "optical_luma", sensor_read_energy_uj=4200.0, always_on_tier=False, quiet_delta_eps=0.005),
    ]
    T = 64
    t_arr = np.array([0.2 * math.sin(0.2 * k) for k in range(T)], dtype=np.float64)
    o_arr = np.array([0.2 * math.cos(0.2 * k) for k in range(T)], dtype=np.float64)
    labels = [False] * T
    # Inject optical-only event strictly BETWEEN heartbeat ticks (16..24, idx 19)
    o_arr[19] += 2.5
    labels[19] = True

    s_dyn = MultimodalMovingObserverScheduler(specs, heartbeat_every=8)
    for idx in range(T):
        s_dyn.step_tick({"native_telemetry": t_arr[idx], "optical_webcam": o_arr[idx]}, policy="moving_observer_dynamic", ground_truth_event=labels[idx])
    ev = s_dyn.summary()["event_detection_audit"]
    # Honest: skipping optical between heartbeats misses isolated optical-only spike -> FN >= 1
    assert ev["fn"] >= 1


def test_10_scheduler_audit_enforces_non_reasoning_epistemic_lock() -> None:
    specs = [ChannelSpec("native_telemetry", "os_telemetry", sensor_read_energy_uj=10.0)]
    sched = MultimodalMovingObserverScheduler(specs)
    out = sched.step_tick({"native_telemetry": 0.1})
    assert out["sensory_predictability_is_not_general_reasoning"] is True
    assert sched.summary()["coherence_equals_truth"] is False
    assert sched.summary()["p_vs_np_claim"] == "NONE"


def test_11_scheduler_blocks_unauthorized_acoustic_channel() -> None:
    specs = [ChannelSpec("passive_mic", "acoustic_open_loop", sensor_read_energy_uj=500.0, always_on_tier=True)]
    sched = MultimodalMovingObserverScheduler(specs)
    with pytest.raises(PermissionError):
        sched.step_tick({"passive_mic": 0.05}, policy="always_on_all_channels")


def test_12_inferred_geometry_rejects_flag_tampering() -> None:
    with pytest.raises(ValueError):
        InferredGeometryEstimate(
            source_measurement_sha256="0" * 64,
            adapter_kind="esp32_s3_csi",
            diffraction_resolution_floor_cm=6.25,
            confidence=0.5,
            estimate_summary="test",
            is_direct_measurement=True,
        )
