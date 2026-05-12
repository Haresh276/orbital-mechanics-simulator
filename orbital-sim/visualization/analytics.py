"""
visualization/analytics.py — Scientific Analysis Dashboard
===========================================================

Generates a multi-panel Matplotlib figure covering:

  Panel 1  Energy components (KE, PE, E_total) vs time
  Panel 2  Relative energy error  |ΔE/E₀|  (log scale) — integrator quality
  Panel 3  Angular momentum conservation
  Panel 4  Orbital paths (x-y plane)
  Panel 5  Kepler's 3rd Law verification  T² vs a³
  Panel 6  Speed history per body

Press 'A' in the simulation window to open this dashboard.
The figure is also saved as  analytics_dashboard.png  in the working directory.
"""

from __future__ import annotations
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from simulation.simulator import Simulator

# Use a non-blocking backend so the pygame window keeps running
try:
    matplotlib.use("TkAgg")
except Exception:
    try:
        matplotlib.use("Qt5Agg")
    except Exception:
        pass  # fall back to default

from core.physics import orbital_elements


# ── Aesthetic constants ───────────────────────────────────────────────────────
FIG_BG    = "#080810"
AX_BG     = "#0d0d22"
TEXT_CLR  = "#c8dcf0"
SPINE_CLR = "#2a3a5a"
GRID_CLR  = "#1a2540"

PALETTE = [
    "#ff7040", "#40aaff", "#50e882", "#ffd040",
    "#e850e8", "#40e8e8", "#ff4060", "#a0ff60",
]


def _style_axes(ax, title: str, xlabel: str, ylabel: str) -> None:
    """Apply dark theme to a single Axes."""
    ax.set_facecolor(AX_BG)
    ax.set_title(title, color=TEXT_CLR, fontsize=9, pad=4)
    ax.set_xlabel(xlabel, color=TEXT_CLR, fontsize=8)
    ax.set_ylabel(ylabel, color=TEXT_CLR, fontsize=8)
    ax.tick_params(colors=TEXT_CLR, labelsize=7)
    for sp in ax.spines.values():
        sp.set_edgecolor(SPINE_CLR)
    ax.grid(True, color=GRID_CLR, linewidth=0.5, alpha=0.8)


# ═══════════════════════════════════════════════════════════════════════════════
class AnalyticsEngine:
    """Produces the scientific analysis dashboard from Simulator data."""

    def show(self, sim: "Simulator") -> None:
        """Build and display the full dashboard. Non-blocking."""
        if len(sim.energy_history) < 2:
            print("  [Analytics] Not enough data — run the simulation longer.")
            return

        fig = plt.figure(figsize=(17, 10), facecolor=FIG_BG)
        scenario = sim.current_scenario.replace("_", " ").title()
        fig.suptitle(
            f"Orbital Mechanics — Physics Analysis Dashboard\n"
            f"Scenario: {scenario}   |   Integrator: {sim.integrator_name.upper()}"
            f"   |   T = {sim.time:.4f} yr   |   N = {sum(1 for b in sim.bodies if not b.is_absorbed)} bodies",
            color=TEXT_CLR, fontsize=11, y=0.98,
        )

        gs = gridspec.GridSpec(
            3, 3, figure=fig,
            hspace=0.52, wspace=0.38,
            left=0.06, right=0.97, top=0.91, bottom=0.07,
        )

        ax_energy   = fig.add_subplot(gs[0, :2])   # wide: energy over time
        ax_err      = fig.add_subplot(gs[0, 2])    # energy error
        ax_L        = fig.add_subplot(gs[1, 0])    # angular momentum
        ax_orbit    = fig.add_subplot(gs[1, 1])    # orbital paths
        ax_kepler   = fig.add_subplot(gs[1, 2])    # Kepler's 3rd law
        ax_speed    = fig.add_subplot(gs[2, :])    # speed history (full width)

        self._plot_energy(ax_energy, sim)
        self._plot_energy_error(ax_err, sim)
        self._plot_angular_momentum(ax_L, sim)
        self._plot_orbits(ax_orbit, sim)
        self._plot_kepler(ax_kepler, sim)
        self._plot_speed(ax_speed, sim)

        out = "analytics_dashboard.png"
        plt.savefig(out, dpi=130, bbox_inches="tight", facecolor=FIG_BG)
        print(f"  [Analytics] Dashboard saved → {out}")
        plt.show(block=False)

    # ── Panel 1 — Energy components ───────────────────────────────────────────
    def _plot_energy(self, ax, sim: "Simulator") -> None:
        t   = [e[0] for e in sim.energy_history]
        KEs = [e[1] for e in sim.energy_history]
        PEs = [e[2] for e in sim.energy_history]
        Es  = [e[3] for e in sim.energy_history]

        ax.plot(t, KEs, color=PALETTE[0], lw=1.6, label="Kinetic Energy  KE")
        ax.plot(t, PEs, color=PALETTE[1], lw=1.6, label="Potential Energy  PE")
        ax.plot(t, Es,  color=PALETTE[2], lw=2.0, ls="--", label="Total Energy  E = KE + PE")

        if Es:
            ax.axhline(Es[0], color="white", lw=0.8, ls=":", alpha=0.4, label=f"E₀ = {Es[0]:.4f}")

        _style_axes(ax, "Mechanical Energy Conservation",
                    "Time  (years)", "Energy  (M☉ · AU² · yr⁻²)")
        leg = ax.legend(fontsize=7.5, facecolor="#121228", labelcolor=TEXT_CLR,
                        edgecolor=SPINE_CLR, framealpha=0.9)

    # ── Panel 2 — Relative energy error ──────────────────────────────────────
    def _plot_energy_error(self, ax, sim: "Simulator") -> None:
        if not sim.energy_err_hist:
            ax.text(0.3, 0.5, "No data", color=TEXT_CLR,
                    transform=ax.transAxes, fontsize=9)
            return

        t   = [e[0] for e in sim.energy_err_hist]
        err = [max(e[1], 1e-14) for e in sim.energy_err_hist]

        ax.semilogy(t, err, color=PALETTE[3], lw=1.5)
        ax.axhline(1e-4,  color=PALETTE[2], ls="--", lw=1, alpha=0.7, label="10⁻⁴ threshold")
        ax.axhline(1e-2,  color=PALETTE[0], ls="--", lw=1, alpha=0.7, label="10⁻² threshold")
        ax.fill_between(t, err, 1e-14, alpha=0.15, color=PALETTE[3])

        _style_axes(ax, "Relative Energy Error  |ΔE/E₀|",
                    "Time  (years)", "|ΔE / E₀|  (log scale)")
        leg = ax.legend(fontsize=7, facecolor="#121228", labelcolor=TEXT_CLR,
                        edgecolor=SPINE_CLR, framealpha=0.9)

        # Annotation: integrator quality verdict
        final_err = err[-1]
        if   final_err < 1e-5:  verdict, color = "EXCELLENT", "#50e882"
        elif final_err < 1e-3:  verdict, color = "GOOD",      "#ffd040"
        elif final_err < 1e-1:  verdict, color = "DEGRADED",  "#ff8030"
        else:                   verdict, color = "POOR",       "#ff4060"
        ax.text(0.97, 0.05, verdict, transform=ax.transAxes,
                color=color, fontsize=9, fontweight="bold",
                ha="right", va="bottom")

    # ── Panel 3 — Angular momentum ────────────────────────────────────────────
    def _plot_angular_momentum(self, ax, sim: "Simulator") -> None:
        if not sim.L_history:
            return
        t  = [e[0] for e in sim.L_history]
        Ls = [e[1] for e in sim.L_history]

        ax.plot(t, Ls, color=PALETTE[4], lw=1.5, label="L(t)")
        if Ls:
            L0 = Ls[0]
            ax.axhline(L0, color="white", lw=0.8, ls=":", alpha=0.4,
                       label=f"L₀ = {L0:.5f}")
            # Shade the deviation band
            L_arr = np.array(Ls)
            ax.fill_between(t, L_arr, L0, alpha=0.2, color=PALETTE[4])

        _style_axes(ax, "Angular Momentum Conservation",
                    "Time  (years)", "L  (M☉ · AU² · yr⁻¹)")
        ax.legend(fontsize=7, facecolor="#121228", labelcolor=TEXT_CLR,
                  edgecolor=SPINE_CLR, framealpha=0.9)

    # ── Panel 4 — Orbital paths ───────────────────────────────────────────────
    def _plot_orbits(self, ax, sim: "Simulator") -> None:
        plotted = 0
        for i, body in enumerate(sim.bodies):
            if body.is_absorbed or len(body.trail) < 3:
                continue
            xs = [p[0] for p in body.trail]
            ys = [p[1] for p in body.trail]
            c  = PALETTE[i % len(PALETTE)]
            ax.plot(xs, ys, color=c, lw=0.8, alpha=0.85, label=body.name)
            ax.plot(xs[-1], ys[-1], "o", color=c, ms=4)
            plotted += 1
            if plotted >= 8:
                break

        _style_axes(ax, "Orbital Paths  (x–y plane)",
                    "x  (AU)", "y  (AU)")
        ax.set_aspect("equal", adjustable="datalim")
        ax.legend(fontsize=7, facecolor="#121228", labelcolor=TEXT_CLR,
                  edgecolor=SPINE_CLR, framealpha=0.9)

    # ── Panel 5 — Kepler's 3rd Law ────────────────────────────────────────────
    def _plot_kepler(self, ax, sim: "Simulator") -> None:
        """
        Verify T² = a³  for all bound orbiting bodies.
        Points should lie on the line T = a^(3/2) if the simulation
        is physically correct.  Deviation = numerical error.
        """
        active = [b for b in sim.bodies if not b.is_absorbed]
        if len(active) < 2:
            ax.text(0.2, 0.5, "Need ≥ 2 bodies", color=TEXT_CLR,
                    transform=ax.transAxes, fontsize=8)
            return

        central = max(active, key=lambda b: b.mass)
        orbiters = [
            b for b in active
            if b.id != central.id and b.mass < central.mass * 0.1
        ]

        a_vals, T_vals, names = [], [], []
        for body in orbiters:
            elems = orbital_elements(body, central, sim.G)
            if elems is None:
                continue
            a = elems["semi_major_axis"]
            T = elems["period"]
            if np.isfinite(a) and np.isfinite(T) and 0 < a < 100 and 0 < T < 5000:
                a_vals.append(a)
                T_vals.append(T)
                names.append(body.name)

        if not a_vals:
            ax.text(0.1, 0.5, "Computing orbits…\nRun longer",
                    color=TEXT_CLR, transform=ax.transAxes, fontsize=8)
            _style_axes(ax, "Kepler's 3rd Law  T² = a³", "a  (AU)", "T  (yr)")
            return

        # Theoretical curve
        a_range  = np.linspace(min(a_vals) * 0.3, max(a_vals) * 1.5, 200)
        T_theory = a_range ** 1.5

        ax.loglog(a_range, T_theory,
                  color="white", ls="--", lw=1.4, alpha=0.6,
                  label="Kepler:  T = a^(3/2)")

        for a, T, name, c in zip(a_vals, T_vals, names,
                                  [PALETTE[i % len(PALETTE)] for i in range(len(a_vals))]):
            ax.scatter(a, T, color=c, s=55, zorder=5)
            ax.annotate(name, (a, T), textcoords="offset points",
                        xytext=(5, 4), fontsize=6.5, color="#99ccee")

        _style_axes(ax, "Kepler's 3rd Law  T² = a³",
                    "Semi-major axis  a  (AU, log)", "Period  T  (yr, log)")
        ax.legend(fontsize=7, facecolor="#121228", labelcolor=TEXT_CLR,
                  edgecolor=SPINE_CLR, framealpha=0.9)

    # ── Panel 6 — Speed history ────────────────────────────────────────────────
    def _plot_speed(self, ax, sim: "Simulator") -> None:
        plotted = 0
        for i, body in enumerate(sim.bodies):
            if body.is_absorbed:
                continue
            hist = body.history
            if not hist["time"]:
                continue
            ax.plot(hist["time"], hist["speed"],
                    color=PALETTE[i % len(PALETTE)],
                    lw=1.3, label=body.name, alpha=0.9)
            plotted += 1
            if plotted >= 8:
                break

        _style_axes(ax, "Speed vs. Time for Each Body",
                    "Time  (years)", "Speed  (AU · yr⁻¹)")
        ax.legend(fontsize=8, facecolor="#121228", labelcolor=TEXT_CLR,
                  edgecolor=SPINE_CLR, framealpha=0.9,
                  ncol=min(plotted, 4), loc="upper right")

    # ── Standalone: integrator comparison ────────────────────────────────────
    @staticmethod
    def compare_integrators(scenario_fn, dt: float = 0.001,
                             n_steps: int = 5000) -> None:
        """
        Run the same scenario with Euler, Verlet, and RK4 and plot
        their energy errors side by side.  Useful for the README demo.
        """
        from simulation.simulator import Simulator

        fig, axes = plt.subplots(1, 3, figsize=(14, 4), facecolor=FIG_BG)
        fig.suptitle("Integrator Comparison — Relative Energy Error",
                     color=TEXT_CLR, fontsize=11)

        for ax, name in zip(axes, ["euler", "verlet", "rk4"]):
            sim = Simulator(integrator=name, dt=dt)
            sim.load_bodies(scenario_fn())

            for _ in range(n_steps):
                sim.step()

            t   = [e[0] for e in sim.energy_err_hist]
            err = [max(e[1], 1e-14) for e in sim.energy_err_hist]

            ax.semilogy(t, err, color=PALETTE[["euler","verlet","rk4"].index(name)], lw=1.5)
            _style_axes(ax, f"{name.upper()}",
                        "Time (yr)", "|ΔE/E₀|")

        plt.tight_layout()
        plt.savefig("integrator_comparison.png", dpi=130,
                    bbox_inches="tight", facecolor=FIG_BG)
        print("  Saved → integrator_comparison.png")
        plt.show(block=False)
