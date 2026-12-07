"""Digital overcurrent (ANSI 50/51 IDMT) and voltage (ANSI 27/59) protection relay."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class RelaySettings:
    """Protection pickup thresholds and timers for a 230 V, 10 A feeder."""

    v_nominal_rms: float = 230.0
    v_under_rms: float = 207.0        # -10% under-voltage threshold (ANSI 27)
    v_over_rms: float = 253.0         # +10% over-voltage threshold (ANSI 59)
    voltage_delay_s: float = 0.10     # Debounce timer before voltage trip

    i_pickup_a: float = 12.0          # 120% overload pickup (ANSI 51)
    i_instant_a: float = 50.0         # Instantaneous short-circuit trip (ANSI 50)
    tms: float = 0.05                 # Time Multiplier Setting for IEC Normal Inverse
    freq_hz: float = 50.0
    fs_hz: float = 5000.0


class SmartProtectionRelay:
    """Microcontroller-style digital relay with IDMT accumulation and voltage timers."""

    def __init__(self, settings: RelaySettings | None = None) -> None:
        self.settings = settings or RelaySettings()
        self.tripped: bool = False
        self.trip_reason: str = "None"
        self.trip_time_s: float | None = None
        self._idmt_integral: float = 0.0
        self._volt_timer_s: float = 0.0

    def reset(self) -> None:
        """Reset breaker state and internal protection timers."""
        self.tripped = False
        self.trip_reason = "None"
        self.trip_time_s = None
        self._idmt_integral = 0.0
        self._volt_timer_s = 0.0

    def idmt_trip_time_s(self, i_rms: float) -> float:
        """Return IEC 60255 Normal Inverse trip time for RMS current i_rms."""
        s = self.settings
        if i_rms <= s.i_pickup_a:
            return float("inf")
        multiple = i_rms / s.i_pickup_a
        return s.tms * (0.14 / ((multiple ** 0.02) - 1.0))

    def step(self, t_s: float, v_rms: float, i_rms: float, dt_s: float) -> bool:
        """Evaluate one protection step; returns True if breaker is CLOSED."""
        if self.tripped:
            return False

        s = self.settings

        # 1. Instantaneous Short-Circuit Trip (ANSI 50)
        if i_rms >= s.i_instant_a:
            self._trip(t_s, "Instantaneous Overcurrent (ANSI 50)")
            return False

        # 2. Inverse Definite Minimum Time Overcurrent (ANSI 51)
        if i_rms > s.i_pickup_a:
            t_op = self.idmt_trip_time_s(i_rms)
            self._idmt_integral += dt_s / t_op
            if self._idmt_integral >= 1.0:
                self._trip(t_s, "IDMT Overcurrent (ANSI 51)")
                return False
        else:
            # Gradual reset when current returns to normal (models thermal cooling)
            self._idmt_integral = max(0.0, self._idmt_integral - dt_s / 0.5)

        # 3. Over-Voltage / Under-Voltage Protection (ANSI 59 / 27)
        if v_rms > s.v_over_rms:
            self._volt_timer_s += dt_s
            if self._volt_timer_s >= s.voltage_delay_s:
                self._trip(t_s, "Over-Voltage (ANSI 59)")
                return False
        elif v_rms < s.v_under_rms:
            self._volt_timer_s += dt_s
            if self._volt_timer_s >= s.voltage_delay_s:
                self._trip(t_s, "Under-Voltage (ANSI 27)")
                return False
        else:
            self._volt_timer_s = 0.0

        return True

    def _trip(self, t_s: float, reason: str) -> None:
        self.tripped = True
        self.trip_reason = reason
        self.trip_time_s = round(float(t_s), 4)


def compute_sliding_rms(
    x: np.ndarray,
    fs_hz: float,
    freq_hz: float = 50.0,
) -> np.ndarray:
    """Compute 1-cycle (20 ms) sliding RMS with clean periodic edge padding."""
    win = max(1, int(round(fs_hz / freq_hz)))
    sq = x ** 2
    left = win // 2
    right = win - 1 - left
    if len(sq) >= win:
        pad_l = sq[win - left : win] if left > 0 else np.empty(0, dtype=float)
        pad_r = sq[-win : -win + right] if right > 0 else np.empty(0, dtype=float)
        padded = np.concatenate([pad_l, sq, pad_r])
        return np.sqrt(np.convolve(padded, np.ones(win, dtype=float) / win, mode="valid"))
    return np.sqrt(np.convolve(sq, np.ones(win, dtype=float) / win, mode="same"))


def simulate_feeder(
    v_rms_profile: np.ndarray,
    i_rms_profile: np.ndarray,
    settings: RelaySettings | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, SmartProtectionRelay]:
    """Run instantaneous 50 Hz waveform simulation with live relay breaker action."""
    settings = settings or RelaySettings()
    relay = SmartProtectionRelay(settings)

    n = len(v_rms_profile)
    dt = 1.0 / settings.fs_hz
    t = np.arange(n, dtype=float) * dt
    w = 2.0 * np.pi * settings.freq_hz

    v_wave = v_rms_profile * np.sqrt(2.0) * np.sin(w * t)
    i_fault_wave = i_rms_profile * np.sqrt(2.0) * np.sin(w * t)

    v_meas_rms = compute_sliding_rms(v_wave, settings.fs_hz, settings.freq_hz)
    i_meas_rms = compute_sliding_rms(i_fault_wave, settings.fs_hz, settings.freq_hz)

    breaker_closed = np.ones(n, dtype=float)
    i_actual_wave = np.zeros(n, dtype=float)

    for idx in range(n):
        closed = relay.step(float(t[idx]), float(v_meas_rms[idx]), float(i_meas_rms[idx]), dt)
        breaker_closed[idx] = 1.0 if closed else 0.0
        i_actual_wave[idx] = i_fault_wave[idx] if closed else 0.0

    return t, v_wave, i_actual_wave, breaker_closed, relay
