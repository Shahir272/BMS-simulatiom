"""
Battery Management System (BMS) Simulation
==========================================
Implements:
  - SOC (State of Charge) via Coulomb Counting + OCV correction
  - SOH (State of Health) via capacity fade & impedance rise model
  - Thermal Management: lumped thermal model with active cooling
  - Cell balancing (passive resistive)
  - Fault detection (overvoltage, undervoltage, overtemp, overcurrent)
  - Equivalent Circuit Model (ECM): R0 + RC branch (Thevenin 1st order)
"""

import numpy as np
import json
from dataclasses import dataclass, field, asdict
from typing import List, Optional
import math

# ─── Constants ─────────────────────────────────────────────────────────────────
FARADAY = 96485          # C/mol
R_GAS   = 8.3145         # J/(mol·K)
T_REF   = 298.15         # K (25 °C)

# ─── Battery Cell Parameters (LFP 3.2V / 50Ah representative) ──────────────────
@dataclass
class CellParameters:
    nominal_voltage: float = 3.2        # V
    nominal_capacity: float = 50.0      # Ah
    v_max: float = 3.65                 # V  (fully charged)
    v_min: float = 2.50                 # V  (fully discharged)
    r0: float = 0.002                   # Ω  (internal ohmic resistance)
    r1: float = 0.001                   # Ω  (RC polarisation resistance)
    c1: float = 2000.0                  # F  (RC capacitance)
    mass: float = 0.92                  # kg
    cp: float = 1050.0                  # J/(kg·K) specific heat
    h_conv: float = 8.0                 # W/(K·m²) convection coefficient
    area: float = 0.04                  # m²  surface area
    i_max: float = 150.0               # A   max continuous current
    i_min: float = -200.0              # A   max regen current (negative=charging)
    cycle_fade_rate: float = 0.00005   # capacity loss per cycle (0.005%/cycle)
    calendar_fade_rate: float = 2e-8   # capacity loss per second at 25°C

# ─── OCV–SOC Look-up Table (LFP chemistry) ────────────────────────────────────
SOC_POINTS = np.array([0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50,
                        0.60, 0.70, 0.80, 0.90, 0.95, 1.00])
OCV_POINTS = np.array([2.50, 2.82, 3.00, 3.15, 3.20, 3.22, 3.24,
                        3.26, 3.28, 3.30, 3.35, 3.50, 3.65])

def ocv_from_soc(soc: float) -> float:
    """Interpolate OCV from SOC (0–1)."""
    return float(np.interp(np.clip(soc, 0, 1), SOC_POINTS, OCV_POINTS))

def soc_from_ocv(ocv: float) -> float:
    """Inverse OCV→SOC (monotone, so invertible)."""
    return float(np.interp(np.clip(ocv, OCV_POINTS[0], OCV_POINTS[-1]),
                            OCV_POINTS, SOC_POINTS))

# ─── Single Cell State ─────────────────────────────────────────────────────────
@dataclass
class CellState:
    soc: float = 0.80          # 0–1
    temperature: float = 298.15  # K
    v_rc: float = 0.0           # RC polarisation voltage (V)
    soh_capacity: float = 1.0   # 1.0 = brand new
    soh_resistance: float = 1.0 # 1.0 = brand new (>1 = degraded)
    cycles: float = 0.0         # equivalent full cycles
    age_seconds: float = 0.0    # calendar age

    @property
    def capacity_ah(self) -> float:
        return CellParameters().nominal_capacity * self.soh_capacity

    @property
    def terminal_voltage(self) -> float:
        return ocv_from_soc(self.soc)

# ─── Cell Simulation Step ──────────────────────────────────────────────────────
class CellSimulator:
    def __init__(self, params: CellParameters = None):
        self.p = params or CellParameters()

    def step(self, state: CellState, current_A: float, dt: float,
             t_ambient_K: float = 298.15, cooling_power_W: float = 0.0) -> CellState:
        """
        Advance cell state by dt seconds.
        current_A > 0 → discharging, < 0 → charging
        """
        p = self.p
        s = state

        # ── 1. Effective capacity (SOH-derated) ──────────────────────────────
        cap_ah = p.nominal_capacity * s.soh_capacity
        cap_as = cap_ah * 3600.0

        # ── 2. RC branch (Thevenin ECM) ──────────────────────────────────────
        tau1   = p.r1 * p.c1
        alpha  = math.exp(-dt / tau1)
        v_rc_new = alpha * s.v_rc + p.r1 * (1 - alpha) * current_A

        # ── 3. Terminal voltage ───────────────────────────────────────────────
        r0_eff = p.r0 * s.soh_resistance
        ocv    = ocv_from_soc(s.soc)
        v_term = ocv - r0_eff * current_A - v_rc_new

        # ── 4. Coulomb counting → SOC ────────────────────────────────────────
        dsoc   = -current_A * dt / cap_as
        soc_cc = s.soc + dsoc
        # Soft correction toward OCV-based SOC when current ≈ 0
        if abs(current_A) < 0.5:
            soc_ocv = soc_from_ocv(ocv)
            soc_cc  = 0.98 * soc_cc + 0.02 * soc_ocv
        soc_new = float(np.clip(soc_cc, 0.0, 1.0))

        # ── 5. Thermal model (lumped) ─────────────────────────────────────────
        q_ohmic   = r0_eff * current_A**2
        q_rc      = (v_rc_new**2) / p.r1 if p.r1 > 0 else 0.0
        q_conv    = p.h_conv * p.area * (s.temperature - t_ambient_K)
        q_cool    = cooling_power_W
        dT        = (q_ohmic + q_rc - q_conv - q_cool) / (p.mass * p.cp)
        t_new     = s.temperature + dT * dt
        t_new     = float(np.clip(t_new, 233.15, 353.15))  # –40°C to +80°C

        # ── 6. SOH degradation ────────────────────────────────────────────────
        # Cycle counting: half-cycle throughput method
        d_cycles = abs(current_A * dt) / (2.0 * cap_as)
        # Temperature-accelerated degradation (Arrhenius factor)
        ea_cap = 31500.0   # J/mol activation energy for capacity fade
        arr    = math.exp(-ea_cap / R_GAS * (1/t_new - 1/T_REF))
        soh_cap_new = s.soh_capacity - (p.cycle_fade_rate * d_cycles
                                         + p.calendar_fade_rate * dt * (1 + arr))
        soh_cap_new = float(np.clip(soh_cap_new, 0.60, 1.0))

        # Resistance growth (empirical power law)
        soh_res_new = 1.0 + (1.0 - soh_cap_new) * 0.8  # simplified
        age_new     = s.age_seconds + dt
        cycles_new  = s.cycles + d_cycles

        return CellState(
            soc=soc_new,
            temperature=t_new,
            v_rc=v_rc_new,
            soh_capacity=soh_cap_new,
            soh_resistance=soh_res_new,
            cycles=cycles_new,
            age_seconds=age_new,
        ), v_term

# ─── Fault Detection ──────────────────────────────────────────────────────────
@dataclass
class FaultFlags:
    overvoltage: bool = False
    undervoltage: bool = False
    overtemperature: bool = False
    undertemperature: bool = False
    overcurrent: bool = False
    soh_critical: bool = False

def check_faults(state: CellState, v_term: float,
                 current_A: float, params: CellParameters) -> FaultFlags:
    return FaultFlags(
        overvoltage       = v_term > params.v_max,
        undervoltage      = v_term < params.v_min,
        overtemperature   = state.temperature > 318.15,   # 45°C
        undertemperature  = state.temperature < 268.15,   # –5°C
        overcurrent       = abs(current_A) > params.i_max,
        soh_critical      = state.soh_capacity < 0.80,
    )

# ─── Thermal Management Controller ────────────────────────────────────────────
class ThermalController:
    """Simple ON/OFF cooling controller + PID option."""
    def __init__(self, t_target_K: float = 298.15, max_cooling_W: float = 50.0):
        self.t_target = t_target_K
        self.max_cooling = max_cooling_W
        self._integral = 0.0
        self._kp, self._ki = 5.0, 0.1

    def compute(self, t_current_K: float, dt: float) -> float:
        err = t_current_K - self.t_target
        self._integral += err * dt
        u = self._kp * err + self._ki * self._integral
        return float(np.clip(u, 0, self.max_cooling))

# ─── Pack-level BMS (N cells in series) ───────────────────────────────────────
class BatteryPack:
    def __init__(self, n_cells: int = 16, params: CellParameters = None):
        self.n = n_cells
        self.p = params or CellParameters()
        self.cells = [CellState(soc=0.80 + np.random.uniform(-0.02, 0.02))
                      for _ in range(n_cells)]
        self.sim   = CellSimulator(self.p)
        self.thermal_ctrl = ThermalController()
        self.history: List[dict] = []
        self.time_s: float = 0.0

    @property
    def pack_voltage(self) -> float:
        return sum(ocv_from_soc(c.soc) for c in self.cells)

    @property
    def pack_soc(self) -> float:
        return float(np.mean([c.soc for c in self.cells]))

    @property
    def pack_soh(self) -> float:
        return float(np.mean([c.soh_capacity for c in self.cells]))

    @property
    def max_temperature_C(self) -> float:
        return max(c.temperature for c in self.cells) - 273.15

    @property
    def min_temperature_C(self) -> float:
        return min(c.temperature for c in self.cells) - 273.15

    @property
    def soc_imbalance(self) -> float:
        socs = [c.soc for c in self.cells]
        return float(max(socs) - min(socs))

    def passive_balance(self, dt: float):
        """Bleed energy from high-SOC cells toward pack mean."""
        mean_soc = self.pack_soc
        balance_current = 0.5   # A bleed current
        for c in self.cells:
            if c.soc > mean_soc + 0.005:
                # Drain slightly (simulate bypass resistor)
                c.soc -= balance_current * dt / (c.capacity_ah * 3600)
                c.soc  = max(0.0, c.soc)

    def step(self, current_A: float, dt: float = 1.0,
             t_ambient_C: float = 25.0) -> dict:
        """Advance pack by dt seconds under pack current_A."""
        t_amb_K = t_ambient_C + 273.15
        new_cells, voltages, faults_list = [], [], []

        for cell in self.cells:
            cooling = self.thermal_ctrl.compute(cell.temperature, dt)
            new_state, v = self.sim.step(cell, current_A, dt, t_amb_K, cooling)
            faults = check_faults(new_state, v, current_A, self.p)
            new_cells.append(new_state)
            voltages.append(v)
            faults_list.append(faults)

        self.cells = new_cells
        self.passive_balance(dt)
        self.time_s += dt

        any_fault = FaultFlags(
            overvoltage     = any(f.overvoltage for f in faults_list),
            undervoltage    = any(f.undervoltage for f in faults_list),
            overtemperature = any(f.overtemperature for f in faults_list),
            undertemperature= any(f.undertemperature for f in faults_list),
            overcurrent     = any(f.overcurrent for f in faults_list),
            soh_critical    = any(f.soh_critical for f in faults_list),
        )

        snapshot = {
            "time_s"         : round(self.time_s, 1),
            "current_A"      : round(current_A, 3),
            "pack_voltage_V" : round(self.pack_voltage, 3),
            "pack_soc_pct"   : round(self.pack_soc * 100, 2),
            "pack_soh_pct"   : round(self.pack_soh * 100, 4),
            "max_temp_C"     : round(self.max_temperature_C, 2),
            "min_temp_C"     : round(self.min_temperature_C, 2),
            "soc_imbalance"  : round(self.soc_imbalance * 100, 3),
            "power_W"        : round(self.pack_voltage * current_A, 2),
            "faults"         : asdict(any_fault),
            "cell_socs"      : [round(c.soc * 100, 2) for c in self.cells],
            "cell_temps_C"   : [round(c.temperature - 273.15, 2) for c in self.cells],
            "cell_soh"       : [round(c.soh_capacity * 100, 2) for c in self.cells],
        }
        self.history.append(snapshot)
        return snapshot


# ─── Drive Cycle Profiles ──────────────────────────────────────────────────────
def generate_drive_cycle(profile: str, duration_s: int, dt: float = 1.0) -> List[float]:
    """Return list of pack current [A] for given profile."""
    t = np.arange(0, duration_s, dt)
    if profile == "urban":
        # Frequent start-stop, some regen
        base = 20 * np.sin(2 * np.pi * t / 60)
        regen = np.where(np.sin(2 * np.pi * t / 90) < -0.7, -15, 0)
        return list(base + regen + np.random.normal(0, 2, len(t)))
    elif profile == "highway":
        # Steady high discharge
        return list(60 + 10 * np.sin(2 * np.pi * t / 300)
                    + np.random.normal(0, 3, len(t)))
    elif profile == "charge":
        # CC-CV charging (constant current then taper)
        cc = np.full(int(len(t) * 0.7), -40.0)
        cv_len = len(t) - len(cc)
        cv = -40 * np.exp(-np.arange(cv_len) / (cv_len * 0.3))
        return list(np.concatenate([cc, cv]))
    elif profile == "idle":
        return list(np.random.normal(0, 0.1, len(t)))
    else:
        return [0.0] * len(t)


# ─── Full Simulation Runner ────────────────────────────────────────────────────
def run_simulation(profiles: List[tuple] = None, n_cells: int = 16) -> dict:
    """
    profiles: list of (profile_name, duration_s, ambient_C)
    Returns dict with summary + full history
    """
    if profiles is None:
        profiles = [
            ("urban",   600, 25),
            ("charge",  900, 30),
            ("highway", 1200, 35),
            ("urban",   600, 28),
            ("idle",    300, 25),
        ]

    pack = BatteryPack(n_cells=n_cells)
    all_history = []
    profile_markers = []

    for prof_name, dur, t_amb in profiles:
        currents = generate_drive_cycle(prof_name, dur)
        t_start = pack.time_s
        for I in currents:
            snap = pack.step(I, dt=1.0, t_ambient_C=t_amb)
            all_history.append(snap)
            # Stop on critical fault
            if snap["faults"]["undervoltage"] or snap["faults"]["overtemperature"]:
                break
        profile_markers.append({
            "profile": prof_name,
            "t_start": t_start,
            "t_end"  : pack.time_s,
            "ambient_C": t_amb,
        })

    # Compute summary statistics
    soc_vals = [h["pack_soc_pct"] for h in all_history]
    temp_vals= [h["max_temp_C"]  for h in all_history]
    soh_vals = [h["pack_soh_pct"] for h in all_history]

    summary = {
        "total_time_s"     : pack.time_s,
        "final_soc_pct"    : round(pack.pack_soc * 100, 2),
        "final_soh_pct"    : round(pack.pack_soh * 100, 4),
        "min_soc_pct"      : round(min(soc_vals), 2),
        "max_temp_C"       : round(max(temp_vals), 2),
        "soh_loss_pct"     : round(100 - pack.pack_soh * 100, 4),
        "total_cycles"     : round(sum(c.cycles for c in pack.cells) / n_cells, 4),
        "final_pack_voltage": round(pack.pack_voltage, 3),
        "final_imbalance"  : round(pack.soc_imbalance * 100, 3),
        "profile_markers"  : profile_markers,
        "n_cells"          : n_cells,
        "fault_events"     : sum(
            1 for h in all_history
            if any(v for v in h["faults"].values())
        ),
    }

    return {
        "summary": summary,
        "history": all_history,
    }


if __name__ == "__main__":
    print("Running BMS Simulation...")
    print("=" * 60)
    result = run_simulation()
    s = result["summary"]
    print(f"  Total simulation time : {s['total_time_s']/60:.1f} min")
    print(f"  Final SOC             : {s['final_soc_pct']:.2f}%")
    print(f"  Final SOH             : {s['final_soh_pct']:.4f}%")
    print(f"  SOH degradation       : {s['soh_loss_pct']:.4f}%")
    print(f"  Peak temperature      : {s['max_temp_C']:.1f}°C")
    print(f"  SOC imbalance         : {s['final_imbalance']:.3f}%")
    print(f"  Equivalent cycles     : {s['total_cycles']:.4f}")
    print(f"  Fault events          : {s['fault_events']}")
    print(f"  Final pack voltage    : {s['final_pack_voltage']:.3f} V")
    print("=" * 60)
    print("Simulation complete. Use the dashboard (bms_dashboard.py) for visualization.")
    # Save to JSON for dashboard
    with open("/home/claude/bms_results.json", "w") as f:
        json.dump(result, f)
    print("Results saved to bms_results.json")
