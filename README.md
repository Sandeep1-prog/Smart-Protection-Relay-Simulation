# Smart Overcurrent & Voltage Protection Relay Simulation

Digital protection relay simulation implementing **IEC 60255 IDMT Overcurrent (ANSI 51)**, **Instantaneous Short-Circuit (ANSI 50)**, and **Under/Over-Voltage (ANSI 27/59)** protection for a **230 V, 50 Hz, 10 A industrial feeder**, built in Python (`NumPy`, `Matplotlib`).

---

## Protection Logic (Easy 3-Rule Design)

1. **1-Cycle RMS Measurement:** Samples instantaneous 50 Hz voltage and current at `5000 Hz` (`100` samples/cycle) and computes sliding 1-cycle (`20 ms`) RMS values.
2. **Overcurrent Protection (`ANSI 50 / 51`):**
   - **Instantaneous Trip (`I >= 50 A`):** Trips immediately during severe short circuits.
   - **IDMT Overload (`I > 12 A`):** Integrates the IEC Normal Inverse curve:
     $$t_{\text{trip}} = \text{TMS} \cdot \frac{0.14}{(I / I_p)^{0.02} - 1}, \quad \text{TMS} = 0.05,\ I_p = 12\text{ A}$$
     This automatically rides through brief motor startup inrush currents while tripping sustained overloads faster as fault severity grows.
3. **Voltage Window Protection (`ANSI 27 / 59`):**
   - Trips if $V_{\text{rms}} < 207\text{ V}$ (`-10%`) or $V_{\text{rms}} > 253\text{ V}$ (`+10%`) continuously for `0.10 s` (debounce timer prevents nuisance trips on transient spikes).

---

## Verified Simulation Results

| Scenario | Fault Onset | Relay Action | Trip Time (s) | Clearing Time (s) |
| :--- | :---: | :--- | :---: | :---: |
| **Motor Startup Inrush (`22 A` for `0.12 s`)** | `0.20 s` | **No Trip (Ride-Through)** | `—` | `—` |
| **Sustained Overload (`24 A`)** | `0.20 s` | **IDMT Overcurrent (ANSI 51)** | `0.7004 s` | `0.5004 s` |
| **Short-Circuit Fault (`65 A`)** | `0.20 s` | **Instantaneous (ANSI 50)** | `0.2034 s` | `0.0034 s` |
| **Under-Voltage Sag (`185 V`)** | `0.25 s` | **Under-Voltage (ANSI 27)** | `0.3524 s` | `0.1024 s` |
| **Over-Voltage Swell (`265 V`)** | `0.25 s` | **Over-Voltage (ANSI 59)** | `0.3538 s` | `0.1038 s` |

---

## Visualizations

### 1. IEC 60255 Normal Inverse IDMT Curve
![IDMT Curve](results/idmt_trip_curve.png)

### 2. Overcurrent Scenarios (Inrush Ride-Through vs. Overload vs. Short Circuit)
![Overcurrent Scenarios](results/overcurrent_inrush_vs_fault.png)

### 3. Under-Voltage & Over-Voltage Protection Trips
![Voltage Protection](results/voltage_protection_trip.png)

---

## Project Structure

```
Smart-Protection-Relay-Simulation/
├── src/
│   ├── __init__.py
│   ├── relay.py          # Digital relay (ANSI 50/51 IDMT + 27/59), RMS & feeder simulator
│   └── simulate.py       # 5 protection scenarios, metrics.json & plots
├── tests/
│   └── test_relay.py     # Unit tests (pytest)
├── results/
│   ├── idmt_trip_curve.png
│   ├── overcurrent_inrush_vs_fault.png
│   ├── voltage_protection_trip.png
│   └── metrics.json
├── requirements.txt
└── README.md
```

---

## How to Run

```bash
pip install -r requirements.txt
python -m src.simulate
python -m pytest -v
```
