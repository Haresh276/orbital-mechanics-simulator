#!/usr/bin/env python3
"""
demo_headless.py — Run simulation without a display window
===========================================================

Useful for:
  • CI/CD testing
  • Generating analytics plots on headless servers
  • Quick physics verification without Pygame

Usage:
    python demo_headless.py
    python demo_headless.py --scenario binary_star --steps 10000
    python demo_headless.py --compare-integrators
"""

import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")   # no display required
import matplotlib.pyplot as plt

from simulation.simulator import Simulator
from simulation.scenarios import ScenarioManager
from visualization.analytics import AnalyticsEngine
from core.physics import orbital_elements, lyapunov_exponent


def run_demo(scenario: str, integrator: str, steps: int, dt: float) -> None:
    print(f"\nRunning: {scenario}  [{integrator.upper()}]  {steps} steps  dt={dt} yr")

    mgr = ScenarioManager()
    sim = Simulator(integrator=integrator, dt=dt)
    bodies = mgr.load(scenario)
    sim.load_bodies(bodies)
    sim.current_scenario = scenario

    for i in range(steps):
        sim.step()
        if i % (steps // 5) == 0:
            s = sim.stats()
            print(f"  t={s['time']:.3f} yr   E={s['E_total']:.6f}   "
                  f"ΔE/E₀={s['energy_error']:.2e}   L={s['L']:.6f}")

    print(f"\n  Final energy error : {sim.stats()['energy_error']:.2e}")
    print(f"  Steps completed    : {sim.step_count}")

    # Verify Kepler's 3rd law
    print("\n  Kepler's 3rd Law verification:")
    print(f"  {'Body':<12} {'a (AU)':>10} {'T (yr)':>10} {'T_theory':>10} {'error':>8}")
    print("  " + "-" * 54)
    active  = [b for b in sim.bodies if not b.is_absorbed]
    central = max(active, key=lambda b: b.mass)
    for body in active:
        if body.id == central.id or body.mass > central.mass * 0.1:
            continue
        elems = orbital_elements(body, central, sim.G)
        if elems and np.isfinite(elems["semi_major_axis"]):
            a      = elems["semi_major_axis"]
            T_sim  = elems["period"]
            T_kep  = a ** 1.5                 # Kepler: T = a^(3/2) for M_c=1
            err_pct = abs(T_sim - T_kep) / T_kep * 100 if T_kep > 0 else float("nan")
            print(f"  {body.name:<12} {a:>10.4f} {T_sim:>10.4f} {T_kep:>10.4f} {err_pct:>7.3f}%")

    # Analytics
    ae = AnalyticsEngine()
    ae.show(sim)
    sim.export_csv(f"data_{scenario}_{integrator}.csv")


def compare_integrators(scenario: str, steps: int, dt: float) -> None:
    """
    Run the same scenario with all three integrators and compare energy drift.
    """
    print(f"\nIntegrator comparison: {scenario}  |  {steps} steps  |  dt={dt} yr\n")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5),
                              facecolor="#080810", sharey=True)
    fig.suptitle(
        f"Integrator Comparison — Relative Energy Error\n"
        f"Scenario: {scenario}   dt = {dt} yr   {steps} steps",
        color="#c8dcf0", fontsize=11,
    )

    colors = ["#ff7040", "#50e882", "#40aaff"]
    mgr = ScenarioManager()

    for ax, integ, color in zip(axes, ["euler", "verlet", "rk4"], colors):
        sim = Simulator(integrator=integ, dt=dt)
        sim.load_bodies(mgr.load(scenario))
        sim.current_scenario = scenario

        for _ in range(steps):
            sim.step()

        t   = [e[0] for e in sim.energy_err_hist]
        err = [max(e[1], 1e-14) for e in sim.energy_err_hist]

        ax.semilogy(t, err, color=color, lw=1.6)
        ax.fill_between(t, err, 1e-14, alpha=0.12, color=color)
        ax.axhline(1e-4, color="white", ls="--", lw=0.8, alpha=0.5)

        ax.set_facecolor("#0d0d22")
        ax.set_title(integ.upper(), color="#c8dcf0", fontsize=11, pad=4)
        ax.set_xlabel("Time (years)", color="#c8dcf0", fontsize=9)
        ax.tick_params(colors="#c8dcf0", labelsize=8)
        for sp in ax.spines.values():
            sp.set_edgecolor("#2a3a5a")
        ax.grid(True, color="#1a2540", lw=0.5)

        final = err[-1] if err else 0
        verdict = ("EXCELLENT" if final < 1e-5 else "GOOD" if final < 1e-3
                   else "DEGRADED" if final < 0.1 else "POOR")
        ax.text(0.96, 0.06, verdict, transform=ax.transAxes,
                color=color, fontsize=9, fontweight="bold", ha="right")
        print(f"  {integ.upper():<8} final ΔE/E₀ = {final:.2e}  [{verdict}]")

    axes[0].set_ylabel("|ΔE / E₀|  (log scale)", color="#c8dcf0", fontsize=9)
    plt.tight_layout()
    out = f"integrator_comparison_{scenario}.png"
    plt.savefig(out, dpi=130, bbox_inches="tight", facecolor="#080810")
    print(f"\n  Saved → {out}")


def main() -> None:
    p = argparse.ArgumentParser(description="Headless orbital mechanics demo")
    p.add_argument("--scenario",  default="solar_system",
                   choices=ScenarioManager.CATALOGUE)
    p.add_argument("--integrator", default="rk4",
                   choices=["euler", "verlet", "rk4"])
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--dt",    type=float, default=0.001)
    p.add_argument("--compare-integrators", action="store_true",
                   help="Run all 3 integrators and plot comparison")
    args = p.parse_args()

    if args.compare_integrators:
        compare_integrators(args.scenario, args.steps, args.dt)
    else:
        run_demo(args.scenario, args.integrator, args.steps, args.dt)


if __name__ == "__main__":
    main()
