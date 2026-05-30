"""
BMS Dashboard — Matplotlib multi-panel visualization
Generates a publication-quality PDF dashboard from simulation results.
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.lines import Line2D
import matplotlib.ticker as ticker

# ── Load simulation results ────────────────────────────────────────────────────
with open("/home/claude/bms_results.json") as f:
    data = json.load(f)

history  = data["history"]
summary  = data["summary"]
markers  = summary["profile_markers"]

# Extract time series
t       = np.array([h["time_s"]         for h in history]) / 60  # minutes
soc     = np.array([h["pack_soc_pct"]   for h in history])
soh     = np.array([h["pack_soh_pct"]   for h in history])
temp    = np.array([h["max_temp_C"]     for h in history])
temp_mn = np.array([h["min_temp_C"]     for h in history])
volt    = np.array([h["pack_voltage_V"] for h in history])
curr    = np.array([h["current_A"]      for h in history])
power   = np.array([h["power_W"]        for h in history])
imbal   = np.array([h["soc_imbalance"]  for h in history])

# Cell-level data (last snapshot)
last    = history[-1]
n_cells = summary["n_cells"]
cell_socs  = last["cell_socs"]
cell_temps = last["cell_temps_C"]
cell_soh   = last["cell_soh"]

# Fault events
fault_times = [h["time_s"]/60 for h in history if any(h["faults"].values())]

# ── Color palette ──────────────────────────────────────────────────────────────
BG       = "#0d1117"
PANEL    = "#161b22"
BORDER   = "#30363d"
GREEN    = "#3fb950"
CYAN     = "#58a6ff"
ORANGE   = "#e3b341"
RED      = "#f85149"
MAGENTA  = "#bc8cff"
DIMTEXT  = "#8b949e"
TEXT     = "#e6edf3"

PROFILE_COLORS = {
    "urban"  : "#58a6ff",
    "charge" : "#3fb950",
    "highway": "#e3b341",
    "idle"   : "#8b949e",
}

matplotlib.rcParams.update({
    "figure.facecolor"  : BG,
    "axes.facecolor"    : PANEL,
    "axes.edgecolor"    : BORDER,
    "axes.labelcolor"   : TEXT,
    "text.color"        : TEXT,
    "xtick.color"       : DIMTEXT,
    "ytick.color"       : DIMTEXT,
    "grid.color"        : BORDER,
    "grid.linewidth"    : 0.5,
    "grid.alpha"        : 1.0,
    "font.family"       : "monospace",
    "axes.titlesize"    : 10,
    "axes.labelsize"    : 9,
    "xtick.labelsize"   : 8,
    "ytick.labelsize"   : 8,
    "lines.linewidth"   : 1.6,
})

# ── Layout ─────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(22, 26), facecolor=BG)
fig.patch.set_facecolor(BG)

gs_top  = gridspec.GridSpec(1, 1, figure=fig,
                             top=0.97, bottom=0.90, left=0.03, right=0.97)
gs_main = gridspec.GridSpec(4, 3, figure=fig,
                             top=0.88, bottom=0.38, left=0.05, right=0.97,
                             hspace=0.45, wspace=0.35)
gs_bot  = gridspec.GridSpec(2, 3, figure=fig,
                             top=0.35, bottom=0.04, left=0.05, right=0.97,
                             hspace=0.50, wspace=0.35)

# ── Header KPI bar ─────────────────────────────────────────────────────────────
ax_hdr = fig.add_subplot(gs_top[0])
ax_hdr.set_facecolor(PANEL)
for sp in ax_hdr.spines.values(): sp.set_color(BORDER)
ax_hdr.set_xlim(0, 1); ax_hdr.set_ylim(0, 1)
ax_hdr.set_xticks([]); ax_hdr.set_yticks([])

# Title
ax_hdr.text(0.01, 0.75, "⚡ BATTERY MANAGEMENT SYSTEM — SIMULATION DASHBOARD",
            fontsize=16, fontweight="bold", color=GREEN, va="center",
            fontfamily="monospace")
ax_hdr.text(0.01, 0.25, f"LFP Pack  ·  {n_cells} cells in series  ·  "
            f"Nominal {n_cells*3.2:.1f}V / 50Ah  ·  "
            f"Simulation duration {summary['total_time_s']/60:.0f} min",
            fontsize=9, color=DIMTEXT, va="center")

kpis = [
    ("FINAL SOC",       f"{summary['final_soc_pct']:.1f}%",       CYAN),
    ("FINAL SOH",       f"{summary['final_soh_pct']:.3f}%",       GREEN),
    ("SOH LOSS",        f"{summary['soh_loss_pct']:.4f}%",        ORANGE),
    ("PEAK TEMP",       f"{summary['max_temp_C']:.1f}°C",         RED),
    ("IMBALANCE",       f"{summary['final_imbalance']:.2f}%",     MAGENTA),
    ("EQ. CYCLES",      f"{summary['total_cycles']:.4f}",         CYAN),
    ("PACK VOLTAGE",    f"{summary['final_pack_voltage']:.1f}V",  GREEN),
    ("FAULT EVENTS",    f"{summary['fault_events']}",             RED if summary['fault_events'] else GREEN),
]
for i, (label, val, col) in enumerate(kpis):
    x = 0.38 + i * 0.078
    ax_hdr.text(x, 0.75, val, fontsize=12, fontweight="bold", color=col,
                ha="center", va="center")
    ax_hdr.text(x, 0.22, label, fontsize=7, color=DIMTEXT,
                ha="center", va="center")
    if i < len(kpis)-1:
        ax_hdr.axvline(x + 0.038, 0.1, 0.9, color=BORDER, linewidth=0.8)

# ── Helper: add profile background bands ──────────────────────────────────────
def add_profile_bands(ax, ymin, ymax):
    for m in markers:
        t0 = m["t_start"]/60
        t1 = m["t_end"]/60
        col = PROFILE_COLORS.get(m["profile"], "#444")
        ax.axvspan(t0, t1, alpha=0.08, color=col, zorder=0)

def add_profile_legend(ax):
    handles = [Line2D([0], [0], color=PROFILE_COLORS[p], linewidth=6, alpha=0.5, label=p.capitalize())
               for p in ["urban", "charge", "highway", "idle"]]
    ax.legend(handles=handles, loc="upper right", fontsize=7,
              facecolor=PANEL, edgecolor=BORDER, labelcolor=TEXT)

# ── Plot 1: SOC over time ──────────────────────────────────────────────────────
ax1 = fig.add_subplot(gs_main[0, :2])
add_profile_bands(ax1, 0, 100)
ax1.plot(t, soc, color=CYAN, linewidth=2.0, label="Pack SOC")
ax1.fill_between(t, soc, alpha=0.15, color=CYAN)
ax1.axhline(20, color=RED, linestyle="--", linewidth=1, alpha=0.7, label="Low SOC (20%)")
ax1.axhline(80, color=ORANGE, linestyle="--", linewidth=1, alpha=0.7, label="Target (80%)")
for m in markers:
    ax1.axvline(m["t_start"]/60, color=BORDER, linewidth=1, linestyle=":")
ax1.set_ylabel("SOC (%)")
ax1.set_title("STATE OF CHARGE  ·  Coulomb Counting + OCV Correction", color=CYAN)
ax1.set_ylim(0, 105); ax1.grid(True, axis="y")
ax1.legend(fontsize=7, facecolor=PANEL, edgecolor=BORDER, labelcolor=TEXT)
add_profile_legend(ax1)

# ── Plot 2: SOH over time ──────────────────────────────────────────────────────
ax2 = fig.add_subplot(gs_main[0, 2])
ax2.plot(t, soh, color=GREEN, linewidth=1.8)
ax2.fill_between(t, soh, min(soh)-0.001, alpha=0.2, color=GREEN)
ax2.axhline(80, color=RED, linestyle="--", linewidth=1, alpha=0.7, label="EOL (80%)")
ax2.set_ylabel("SOH (%)")
ax2.set_title("STATE OF HEALTH\n(Capacity Fade Model)", color=GREEN)
ax2.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.3f"))
ax2.grid(True)
ax2.legend(fontsize=7, facecolor=PANEL, edgecolor=BORDER, labelcolor=TEXT)

# ── Plot 3: Temperature ────────────────────────────────────────────────────────
ax3 = fig.add_subplot(gs_main[1, :2])
add_profile_bands(ax3, 0, 100)
ax3.plot(t, temp, color=RED, linewidth=2.0, label="Max temp")
ax3.plot(t, temp_mn, color=CYAN, linewidth=1.2, alpha=0.7, label="Min temp")
ax3.fill_between(t, temp, temp_mn, alpha=0.1, color=ORANGE)
ax3.axhline(45, color=RED, linestyle="--", linewidth=1, alpha=0.8, label="Overtemp limit (45°C)")
ax3.axhline(25, color=DIMTEXT, linestyle=":", linewidth=1, alpha=0.6, label="Ambient (25°C)")
ax3.set_ylabel("Temperature (°C)")
ax3.set_title("THERMAL MODEL  ·  Lumped Thermal + Active Cooling (PID)", color=RED)
ax3.grid(True, axis="y")
ax3.legend(fontsize=7, facecolor=PANEL, edgecolor=BORDER, labelcolor=TEXT, ncol=2)

# ── Plot 4: Voltage ────────────────────────────────────────────────────────────
ax4 = fig.add_subplot(gs_main[1, 2])
ax4.plot(t, volt, color=MAGENTA, linewidth=1.8)
ax4.axhline(n_cells * 3.65, color=RED,   linestyle="--", linewidth=1, label=f"Max ({n_cells*3.65:.1f}V)")
ax4.axhline(n_cells * 2.50, color=ORANGE,linestyle="--", linewidth=1, label=f"Min ({n_cells*2.5:.1f}V)")
ax4.set_ylabel("Pack Voltage (V)")
ax4.set_title("PACK VOLTAGE\n(Thevenin ECM)", color=MAGENTA)
ax4.grid(True)
ax4.legend(fontsize=7, facecolor=PANEL, edgecolor=BORDER, labelcolor=TEXT)

# ── Plot 5: Current profile ────────────────────────────────────────────────────
ax5 = fig.add_subplot(gs_main[2, :2])
add_profile_bands(ax5, -1, 1)
pos = np.where(curr >= 0, curr, 0)
neg = np.where(curr < 0, curr, 0)
ax5.fill_between(t, pos, alpha=0.7, color=ORANGE, label="Discharge (>0)")
ax5.fill_between(t, neg, alpha=0.7, color=GREEN,  label="Charge / Regen (<0)")
ax5.plot(t, curr, color=TEXT, linewidth=0.5, alpha=0.4)
ax5.axhline(0, color=BORDER, linewidth=1)
ax5.set_ylabel("Current (A)")
ax5.set_title("CURRENT PROFILE  ·  Drive Cycles (Urban / Highway / Charge)", color=ORANGE)
ax5.grid(True, axis="y")
ax5.legend(fontsize=7, facecolor=PANEL, edgecolor=BORDER, labelcolor=TEXT)

# ── Plot 6: Power ──────────────────────────────────────────────────────────────
ax6 = fig.add_subplot(gs_main[2, 2])
pp = np.where(power >= 0, power, 0)
pn = np.where(power < 0, power, 0)
ax6.fill_between(t, pp/1000, alpha=0.7, color=ORANGE, label="Discharge")
ax6.fill_between(t, pn/1000, alpha=0.7, color=GREEN,  label="Regen")
ax6.set_ylabel("Power (kW)")
ax6.set_title("PACK POWER\n(V × I)", color=ORANGE)
ax6.grid(True)
ax6.legend(fontsize=7, facecolor=PANEL, edgecolor=BORDER, labelcolor=TEXT)

# ── Plot 7: SOC Imbalance ──────────────────────────────────────────────────────
ax7 = fig.add_subplot(gs_main[3, :2])
ax7.plot(t, imbal, color=MAGENTA, linewidth=1.6)
ax7.fill_between(t, imbal, alpha=0.15, color=MAGENTA)
ax7.axhline(2.0, color=ORANGE, linestyle="--", linewidth=1, label="Warning threshold (2%)")
ax7.axhline(5.0, color=RED,    linestyle="--", linewidth=1, label="Critical threshold (5%)")
ax7.set_ylabel("Δ SOC (%)")
ax7.set_xlabel("Time (min)")
ax7.set_title("CELL IMBALANCE  ·  Passive Balancing Active", color=MAGENTA)
ax7.grid(True, axis="y")
ax7.legend(fontsize=7, facecolor=PANEL, edgecolor=BORDER, labelcolor=TEXT)

# ── Plot 8: Fault timeline ─────────────────────────────────────────────────────
ax8 = fig.add_subplot(gs_main[3, 2])
fault_names = ["overvoltage","undervoltage","overtemperature","undertemperature","overcurrent","soh_critical"]
fault_colors = [RED, ORANGE, RED, CYAN, MAGENTA, ORANGE]
for i, (fn, fc) in enumerate(zip(fault_names, fault_colors)):
    ftimes = [h["time_s"]/60 for h in history if h["faults"].get(fn)]
    if ftimes:
        ax8.scatter(ftimes, [i]*len(ftimes), color=fc, s=8, alpha=0.6, label=fn, marker="|")
ax8.set_yticks(range(len(fault_names)))
ax8.set_yticklabels([f.replace("_"," ").upper() for f in fault_names], fontsize=6)
ax8.set_xlabel("Time (min)")
ax8.set_title("FAULT EVENTS\nTimeline", color=RED)
ax8.grid(True, axis="x")

# ── Bottom row: cell-level analysis ───────────────────────────────────────────
cell_ids = np.arange(1, n_cells+1)

# Plot 9: Cell SOC bar chart
ax9 = fig.add_subplot(gs_bot[0, 0])
soc_colors = [GREEN if s > 50 else ORANGE if s > 20 else RED for s in cell_socs]
bars = ax9.bar(cell_ids, cell_socs, color=soc_colors, width=0.7, edgecolor=BORDER, linewidth=0.5)
ax9.axhline(np.mean(cell_socs), color=TEXT, linestyle="--", linewidth=1.2, label=f"Mean {np.mean(cell_socs):.1f}%")
ax9.set_xlabel("Cell #"); ax9.set_ylabel("SOC (%)")
ax9.set_title("CELL SOC DISTRIBUTION\n(Final Snapshot)", color=CYAN)
ax9.set_ylim(0, 100); ax9.set_xticks(cell_ids)
ax9.legend(fontsize=7, facecolor=PANEL, edgecolor=BORDER, labelcolor=TEXT)
ax9.grid(True, axis="y", alpha=0.5)

# Plot 10: Cell temperature bar chart
ax10 = fig.add_subplot(gs_bot[0, 1])
temp_colors = [RED if t > 40 else ORANGE if t > 35 else CYAN for t in cell_temps]
ax10.bar(cell_ids, cell_temps, color=temp_colors, width=0.7, edgecolor=BORDER, linewidth=0.5)
ax10.axhline(np.mean(cell_temps), color=TEXT, linestyle="--", linewidth=1.2, label=f"Mean {np.mean(cell_temps):.1f}°C")
ax10.axhline(45, color=RED, linestyle=":", linewidth=1, label="Limit 45°C")
ax10.set_xlabel("Cell #"); ax10.set_ylabel("Temperature (°C)")
ax10.set_title("CELL TEMPERATURE\n(Final Snapshot)", color=RED)
ax10.set_xticks(cell_ids)
ax10.legend(fontsize=7, facecolor=PANEL, edgecolor=BORDER, labelcolor=TEXT)
ax10.grid(True, axis="y", alpha=0.5)

# Plot 11: Cell SOH bar chart
ax11 = fig.add_subplot(gs_bot[0, 2])
soh_colors = [GREEN if s > 90 else ORANGE if s > 80 else RED for s in cell_soh]
ax11.bar(cell_ids, cell_soh, color=soh_colors, width=0.7, edgecolor=BORDER, linewidth=0.5)
ax11.axhline(np.mean(cell_soh), color=TEXT, linestyle="--", linewidth=1.2, label=f"Mean {np.mean(cell_soh):.3f}%")
ax11.axhline(80, color=RED, linestyle=":", linewidth=1, label="EOL 80%")
ax11.set_xlabel("Cell #"); ax11.set_ylabel("SOH (%)")
ax11.set_title("CELL STATE OF HEALTH\n(Capacity Fade)", color=GREEN)
ax11.set_xticks(cell_ids)
ax11.legend(fontsize=7, facecolor=PANEL, edgecolor=BORDER, labelcolor=TEXT)
ax11.grid(True, axis="y", alpha=0.5)

# Plot 12: SOC histogram
ax12 = fig.add_subplot(gs_bot[1, 0])
ax12.hist(soc, bins=40, color=CYAN, alpha=0.8, edgecolor=BORDER, linewidth=0.4)
ax12.set_xlabel("SOC (%)"); ax12.set_ylabel("Count")
ax12.set_title("SOC FREQUENCY\nDistribution", color=CYAN)
ax12.grid(True, axis="y", alpha=0.5)

# Plot 13: Temperature histogram
ax13 = fig.add_subplot(gs_bot[1, 1])
ax13.hist(temp, bins=40, color=ORANGE, alpha=0.8, edgecolor=BORDER, linewidth=0.4)
ax13.set_xlabel("Temperature (°C)"); ax13.set_ylabel("Count")
ax13.set_title("TEMPERATURE FREQUENCY\nDistribution", color=ORANGE)
ax13.grid(True, axis="y", alpha=0.5)

# Plot 14: SOC vs Voltage scatter
ax14 = fig.add_subplot(gs_bot[1, 2])
sc = ax14.scatter(soc, volt, c=temp, cmap="plasma", s=2, alpha=0.4)
cbar = plt.colorbar(sc, ax=ax14)
cbar.set_label("Temp (°C)", fontsize=7)
cbar.ax.yaxis.set_tick_params(labelsize=7, colors=DIMTEXT)
ax14.set_xlabel("SOC (%)"); ax14.set_ylabel("Pack Voltage (V)")
ax14.set_title("SOC vs. VOLTAGE\n(colored by temp)", color=MAGENTA)
ax14.grid(True, alpha=0.4)

# ── Final touches ──────────────────────────────────────────────────────────────
for ax in fig.get_axes():
    ax.tick_params(colors=DIMTEXT, which="both")
    for sp in ax.spines.values():
        sp.set_color(BORDER)

plt.savefig("/mnt/user-data/outputs/bms_dashboard.png",
            dpi=160, bbox_inches="tight",
            facecolor=BG, edgecolor="none")
print("Dashboard saved: bms_dashboard.png")
