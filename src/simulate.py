"""Scenario runner and plotting for Smart Protection Relay simulation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.relay import RelaySettings, SmartProtectionRelay, compute_sliding_rms, simulate_feeder


def run_all(out_dir: Path | None = None) -> Dict[str, object]:
    """Simulate all overcurrent and voltage protection scenarios and save plots."""
    out_dir = out_dir or Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3, "font.size": 10})

    settings = RelaySettings()
    duration_s = 1.2
    n = int(round(duration_s * settings.fs_hz))
    t = np.arange(n, dtype=float) / settings.fs_hz
    nominal_v = np.full(n, settings.v_nominal_rms)

    # Scenario 1: Motor Startup Inrush (22 A for 0.12 s, then normal 10 A) -> NO TRIP
    i_inrush = np.full(n, 10.0)
    i_inrush[(t >= 0.20) & (t < 0.32)] = 22.0
    t1, _, i1_act, b1, r1 = simulate_feeder(nominal_v, i_inrush, settings)

    # Scenario 2: Sustained Overload (24 A starting at t = 0.20 s) -> IDMT TRIP
    i_overload = np.full(n, 10.0)
    i_overload[t >= 0.20] = 24.0
    t2, _, i2_act, b2, r2 = simulate_feeder(nominal_v, i_overload, settings)

    # Scenario 3: Severe Short-Circuit (65 A starting at t = 0.20 s) -> INSTANTANEOUS TRIP
    i_short = np.full(n, 10.0)
    i_short[t >= 0.20] = 65.0
    t3, _, i3_act, b3, r3 = simulate_feeder(nominal_v, i_short, settings)

    # Scenario 4a: Grid Under-Voltage (185 V starting at t = 0.25 s) -> ANSI 27 TRIP
    v_under = np.full(n, settings.v_nominal_rms)
    v_under[t >= 0.25] = 185.0
    t4u, v4u_wave, _, b4u, r4u = simulate_feeder(v_under, np.full(n, 10.0), settings)
    v4u_rms = compute_sliding_rms(v4u_wave, settings.fs_hz, settings.freq_hz)

    # Scenario 4b: Grid Over-Voltage (265 V starting at t = 0.25 s) -> ANSI 59 TRIP
    v_over = np.full(n, settings.v_nominal_rms)
    v_over[t >= 0.25] = 265.0
    t4o, v4o_wave, _, b4o, r4o = simulate_feeder(v_over, np.full(n, 10.0), settings)
    v4o_rms = compute_sliding_rms(v4o_wave, settings.fs_hz, settings.freq_hz)

    # Plot 1: IEC Normal Inverse IDMT Characteristic Curve
    relay_ref = SmartProtectionRelay(settings)
    currents = np.linspace(12.5, 70.0, 300)
    trip_times = [
        0.02 if c >= settings.i_instant_a else relay_ref.idmt_trip_time_s(float(c))
        for c in currents
    ]
    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    ax.plot(currents, trip_times, color="#2980b9", lw=2.3, label="IEC Normal Inverse IDMT (TMS = 0.05) + ANSI 50 Cutoff")
    ax.axvline(settings.i_pickup_a, color="#27ae60", ls="--", lw=1.4, label=f"Overload Pickup ({settings.i_pickup_a} A)")
    ax.axvline(settings.i_instant_a, color="#c0392b", ls="--", lw=1.4, label=f"Instantaneous Trip ({settings.i_instant_a} A)")
    ax.scatter([24.0, 65.0], [relay_ref.idmt_trip_time_s(24.0), 0.02], color="#c0392b", zorder=5, s=60)
    ax.annotate(f"Overload (24 A)\nTrip = {relay_ref.idmt_trip_time_s(24.0):.2f} s", xy=(24.0, relay_ref.idmt_trip_time_s(24.0)), xytext=(26.5, 0.72), arrowprops={"arrowstyle": "->"})
    ax.annotate("Short Circuit (65 A)\nInstant Trip (~0.02 s)", xy=(65.0, 0.02), xytext=(49.0, 0.35), arrowprops={"arrowstyle": "->"})
    ax.set_title("Digital Relay Overcurrent Characteristic (IEC 60255 Normal Inverse + ANSI 50)")
    ax.set_xlabel("Fault / Load Current (A RMS)")
    ax.set_ylabel("Operating Time (s)")
    ax.set_ylim(0.0, 1.8)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_dir / "idmt_trip_curve.png", dpi=180)
    plt.close(fig)

    # Plot 2: Overcurrent Scenarios (Inrush Ride-Through vs. Overload vs. Short Circuit)
    fig, axes = plt.subplots(3, 1, figsize=(10, 8.0), sharex=True)
    cases = [
        (axes[0], t1, i1_act, b1, f"Inrush Ride-Through (22 A for 0.12 s): Tripped = {r1.tripped}"),
        (axes[1], t2, i2_act, b2, f"Sustained Overload (24 A at t = 0.20 s): {r2.trip_reason} at t = {r2.trip_time_s} s"),
        (axes[2], t3, i3_act, b3, f"Short-Circuit Fault (65 A at t = 0.20 s): {r3.trip_reason} at t = {r3.trip_time_s} s"),
    ]
    for ax, tx, ix, bx, title in cases:
        ax_b = ax.twinx()
        ax.plot(tx, ix, color="#2c3e50", lw=1.0, label="Feeder Current (A)")
        ax_b.step(tx, bx, where="post", color="#c0392b", lw=2.0, label="Breaker (1=Closed, 0=Tripped)")
        ax.set_title(title)
        ax.set_ylabel("Current (A)")
        ax_b.set_ylabel("Breaker State", color="#c0392b")
        ax_b.set_ylim(-0.15, 1.25)
        ax_b.set_yticks([0, 1])
    axes[-1].set_xlabel("Time (s)")
    axes[-1].set_xlim(0.0, duration_s)
    fig.tight_layout()
    fig.savefig(out_dir / "overcurrent_inrush_vs_fault.png", dpi=180)
    plt.close(fig)

    # Plot 3: Under-Voltage & Over-Voltage Protection Trips
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
    ax1_b = ax1.twinx()
    ax1.plot(t4u, v4u_rms, color="#2980b9", lw=2.0, label="Measured RMS Voltage (V)")
    ax1.axhline(settings.v_under_rms, color="#e67e22", ls="--", lw=1.3, label="Under-Voltage Limit (207 V)")
    ax1_b.step(t4u, b4u, where="post", color="#c0392b", lw=2.0, label="Breaker State")
    ax1.set_title(f"Under-Voltage Protection (185 V Sag at t = 0.25 s): {r4u.trip_reason} at t = {r4u.trip_time_s} s")
    ax1.set_ylabel("Voltage (V RMS)")
    ax1.set_ylim(165, 250)
    ax1_b.set_ylabel("Breaker State", color="#c0392b")
    ax1_b.set_ylim(-0.15, 1.25)
    ax1_b.set_yticks([0, 1])
    ax1.legend(loc="lower left")

    ax2_b = ax2.twinx()
    ax2.plot(t4o, v4o_rms, color="#8e44ad", lw=2.0, label="Measured RMS Voltage (V)")
    ax2.axhline(settings.v_over_rms, color="#e67e22", ls="--", lw=1.3, label="Over-Voltage Limit (253 V)")
    ax2_b.step(t4o, b4o, where="post", color="#c0392b", lw=2.0, label="Breaker State")
    ax2.set_title(f"Over-Voltage Protection (265 V Swell at t = 0.25 s): {r4o.trip_reason} at t = {r4o.trip_time_s} s")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Voltage (V RMS)")
    ax2.set_ylim(215, 280)
    ax2.set_xlim(0.0, duration_s)
    ax2_b.set_ylabel("Breaker State", color="#c0392b")
    ax2_b.set_ylim(-0.15, 1.25)
    ax2_b.set_yticks([0, 1])
    ax2.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out_dir / "voltage_protection_trip.png", dpi=180)
    plt.close(fig)

    summary = {
        "relay_settings": {
            "v_nominal_rms": settings.v_nominal_rms,
            "v_safe_band_rms": [settings.v_under_rms, settings.v_over_rms],
            "voltage_delay_s": settings.voltage_delay_s,
            "i_pickup_a": settings.i_pickup_a,
            "i_instant_a": settings.i_instant_a,
            "tms": settings.tms,
        },
        "scenarios": {
            "inrush_ride_through": {"tripped": r1.tripped, "reason": r1.trip_reason, "trip_time_s": r1.trip_time_s},
            "sustained_overload_24a": {"tripped": r2.tripped, "reason": r2.trip_reason, "trip_time_s": r2.trip_time_s},
            "short_circuit_65a": {"tripped": r3.tripped, "reason": r3.trip_reason, "trip_time_s": r3.trip_time_s},
            "under_voltage_185v": {"tripped": r4u.tripped, "reason": r4u.trip_reason, "trip_time_s": r4u.trip_time_s},
            "over_voltage_265v": {"tripped": r4o.tripped, "reason": r4o.trip_reason, "trip_time_s": r4o.trip_time_s},
        },
    }
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    return summary


if __name__ == "__main__":
    summary = run_all(Path("results"))
    print(json.dumps(summary, indent=2))
