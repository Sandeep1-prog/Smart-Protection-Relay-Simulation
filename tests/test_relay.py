"""Unit tests for Smart Overcurrent & Voltage Protection Relay."""

from __future__ import annotations

import numpy as np

from src.relay import RelaySettings, SmartProtectionRelay, simulate_feeder


def test_idmt_inverse_time_monotonicity() -> None:
    """Higher fault current must yield strictly shorter IDMT trip time."""
    relay = SmartProtectionRelay(RelaySettings())
    assert relay.idmt_trip_time_s(10.0) == float("inf")
    t_18 = relay.idmt_trip_time_s(18.0)
    t_24 = relay.idmt_trip_time_s(24.0)
    t_40 = relay.idmt_trip_time_s(40.0)
    assert t_18 > t_24 > t_40 > 0.0


def test_inrush_ride_through_does_not_trip() -> None:
    """Brief 22 A startup inrush (0.12 s) must not false-trip the breaker."""
    settings = RelaySettings()
    n = int(round(1.0 * settings.fs_hz))
    t = np.arange(n, dtype=float) / settings.fs_hz
    v_prof = np.full(n, settings.v_nominal_rms)
    i_prof = np.full(n, 10.0)
    i_prof[(t >= 0.2) & (t < 0.32)] = 22.0

    _, _, _, closed, relay = simulate_feeder(v_prof, i_prof, settings)
    assert relay.tripped is False
    assert np.all(closed == 1.0)


def test_overload_and_short_circuit_trips() -> None:
    """Overload (24 A) trips via IDMT (~0.5 s); short circuit (65 A) trips instantaneously."""
    settings = RelaySettings()
    n = int(round(1.2 * settings.fs_hz))
    t = np.arange(n, dtype=float) / settings.fs_hz
    v_prof = np.full(n, settings.v_nominal_rms)

    i_ov = np.full(n, 10.0)
    i_ov[t >= 0.2] = 24.0
    _, _, i_ov_act, _, r_ov = simulate_feeder(v_prof, i_ov, settings)
    assert r_ov.tripped is True
    assert "IDMT" in r_ov.trip_reason
    assert 0.60 <= r_ov.trip_time_s <= 0.85
    assert np.all(i_ov_act[-100:] == 0.0)

    i_sc = np.full(n, 10.0)
    i_sc[t >= 0.2] = 65.0
    _, _, i_sc_act, _, r_sc = simulate_feeder(v_prof, i_sc, settings)
    assert r_sc.tripped is True
    assert "Instantaneous" in r_sc.trip_reason
    assert r_sc.trip_time_s <= 0.23
    assert np.all(i_sc_act[-100:] == 0.0)


def test_under_and_over_voltage_trips() -> None:
    """Under-voltage (185 V) and over-voltage (265 V) trip after ~0.10 s debounce."""
    settings = RelaySettings()
    n = int(round(1.0 * settings.fs_hz))
    t = np.arange(n, dtype=float) / settings.fs_hz
    i_prof = np.full(n, 10.0)

    v_under = np.full(n, settings.v_nominal_rms)
    v_under[t >= 0.25] = 185.0
    _, _, _, _, r_u = simulate_feeder(v_under, i_prof, settings)
    assert r_u.tripped is True
    assert "Under-Voltage" in r_u.trip_reason
    assert 0.33 <= r_u.trip_time_s <= 0.38

    v_over = np.full(n, settings.v_nominal_rms)
    v_over[t >= 0.25] = 265.0
    _, _, _, _, r_o = simulate_feeder(v_over, i_prof, settings)
    assert r_o.tripped is True
    assert "Over-Voltage" in r_o.trip_reason
    assert 0.33 <= r_o.trip_time_s <= 0.38
