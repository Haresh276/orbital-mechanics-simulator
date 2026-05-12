"""
simulation/simulator.py — N-Body Simulation Engine
===================================================

The Simulator class is the core runtime:
    •  Advances the system by dt each step using the chosen integrator
    •  Applies adaptive timestep during close encounters
    •  Runs collision detection after every integration step
    •  Monitors conservation laws (energy, angular momentum, momentum)
    •  Records history at configurable intervals for analytics
    •  Provides CSV export for external analysis

Design: the Simulator owns no rendering logic — it is purely a physics
engine. Rendering and UI are handled by visualization/renderer.py.
"""

from __future__ import annotations
import csv
import copy
import numpy as np
from typing import List, Optional

from core.body        import CelestialBody
from core.physics     import (
    system_energy, angular_momentum, linear_momentum,
    center_of_mass, orbital_elements,
)
from core.integrators import INTEGRATORS, INTEGRATOR_CYCLE
from simulation.collision import CollisionHandler


class Simulator:
    """
    N-Body gravitational simulation engine.

    Args:
        integrator : One of 'euler', 'verlet', 'rk4'
        dt         : Base timestep in years
        G          : Gravitational constant (default 4π² for AU/M_sun/yr)
        softening  : Plummer softening length in AU
    """

    def __init__(
        self,
        integrator: str   = "rk4",
        dt:         float = 0.001,
        G:          float = 4.0 * np.pi**2,
        softening:  float = 1e-3,
    ) -> None:
        self.G          = G
        self.base_dt    = dt
        self.dt         = dt
        self.softening  = softening
        self.time       = 0.0
        self.step_count = 0

        self.integrator_name = integrator
        self._integrator_fn  = INTEGRATORS[integrator]

        self.bodies:            List[CelestialBody] = []
        self.collision_handler: CollisionHandler    = CollisionHandler()
        self.current_scenario:  str                 = "solar_system"

        # Conservation law time series  [(t, value), …]
        self.energy_history:   List[tuple] = []    # (t, KE, PE, E)
        self.L_history:        List[tuple] = []    # (t, L)
        self.p_history:        List[tuple] = []    # (t, |p|)
        self.energy_err_hist:  List[tuple] = []    # (t, |ΔE/E₀|)

        self._E0: Optional[float] = None   # initial total energy
        self._L0: Optional[float] = None   # initial angular momentum

        self.record_every = 10       # record conservation every N steps
        self.max_hist     = 8000     # max points before trimming

    # ── Body loading ──────────────────────────────────────────────────────────
    def load_bodies(self, bodies: List[CelestialBody]) -> None:
        """Replace current bodies, reset clocks and history."""
        self.bodies     = bodies
        self.time       = 0.0
        self.step_count = 0

        self.energy_history.clear()
        self.L_history.clear()
        self.p_history.clear()
        self.energy_err_hist.clear()

        # Baseline conservation values
        KE, PE, E0 = system_energy(self.bodies, self.G)
        self._E0   = E0
        self._L0   = angular_momentum(self.bodies)

    # ── Main step ─────────────────────────────────────────────────────────────
    def step(self) -> None:
        """Advance the simulation by one (possibly adaptive) timestep."""
        if not self.bodies:
            return

        # Adaptive timestep: shrink dt near close encounters
        eff_dt = self._adaptive_dt()

        # Integrate equations of motion
        self._integrator_fn(self.bodies, self.G, eff_dt, self.softening)

        # Resolve collisions
        self.collision_handler.process(self.bodies)

        # Update per-body trails and history
        for body in self.bodies:
            if not body.is_absorbed:
                body.update_trail()
                if self.step_count % self.record_every == 0:
                    body.record_history(self.time)
                    body.trim_history(self.max_hist)

        self.time       += eff_dt
        self.step_count += 1

        # Record conservation quantities
        if self.step_count % self.record_every == 0:
            self._record_conservation()

    # ── Adaptive timestep ─────────────────────────────────────────────────────
    def _adaptive_dt(self) -> float:
        """
        Reduce dt proportionally when two bodies are closer than 0.2 AU.
        Prevents energy blow-up during hyperbolic close encounters.

        Minimum dt is 1 % of base_dt.
        """
        active = [b for b in self.bodies if not b.is_absorbed]
        if len(active) < 2:
            return self.base_dt

        min_dist = min(
            active[i].distance_to(active[j])
            for i in range(len(active))
            for j in range(i + 1, len(active))
        )

        threshold = 0.2  # AU
        if min_dist < threshold:
            factor = max(min_dist / threshold, 0.01)
            return self.base_dt * factor
        return self.base_dt

    # ── Conservation recording ────────────────────────────────────────────────
    def _record_conservation(self) -> None:
        KE, PE, E = system_energy(self.bodies, self.G)
        L         = angular_momentum(self.bodies)
        p         = linear_momentum(self.bodies)

        self.energy_history.append((self.time, KE, PE, E))
        self.L_history.append((self.time, L))
        self.p_history.append((self.time, float(np.linalg.norm(p))))

        if self._E0 is not None and abs(self._E0) > 1e-12:
            rel_err = abs((E - self._E0) / self._E0)
        else:
            rel_err = 0.0
        self.energy_err_hist.append((self.time, rel_err))

        # Trim to prevent unbounded memory growth
        for lst in (self.energy_history, self.L_history,
                    self.p_history, self.energy_err_hist):
            if len(lst) > self.max_hist:
                del lst[:self.max_hist // 2]

    # ── Integrator switching ──────────────────────────────────────────────────
    def cycle_integrator(self) -> None:
        """Cycle Euler → Verlet → RK4 → Euler …"""
        idx                  = INTEGRATOR_CYCLE.index(self.integrator_name)
        self.integrator_name = INTEGRATOR_CYCLE[(idx + 1) % len(INTEGRATOR_CYCLE)]
        self._integrator_fn  = INTEGRATORS[self.integrator_name]

    # ── Interactive body addition ─────────────────────────────────────────────
    def add_body_at(
        self,
        world_pos: np.ndarray,
        mass:      float = 1e-4,
        velocity:  Optional[np.ndarray] = None,
    ) -> CelestialBody:
        """Spawn a new body at the given world position."""
        if velocity is None:
            velocity = np.zeros(2)
        body = CelestialBody(
            name     = f"Custom-{len(self.bodies) + 1}",
            mass     = mass,
            position = world_pos.copy(),
            velocity = velocity,
            color    = (180, 140, 255),
            radius   = 0.015,
        )
        self.bodies.append(body)
        return body

    # ── System statistics ─────────────────────────────────────────────────────
    def stats(self) -> dict:
        """Return a snapshot of all physical observables."""
        KE, PE, E = system_energy(self.bodies, self.G)
        L         = angular_momentum(self.bodies)
        p         = linear_momentum(self.bodies)
        r_cm, _   = center_of_mass(self.bodies)
        active    = [b for b in self.bodies if not b.is_absorbed]

        rel_E_err = (
            abs((E - self._E0) / self._E0)
            if self._E0 and abs(self._E0) > 1e-12 else 0.0
        )
        rel_L_err = (
            abs((L - self._L0) / self._L0)
            if self._L0 and abs(self._L0) > 1e-12 else 0.0
        )

        return {
            "time":            self.time,
            "n_bodies":        len(active),
            "KE":              KE,
            "PE":              PE,
            "E_total":         E,
            "L":               L,
            "p_mag":           float(np.linalg.norm(p)),
            "r_cm":            r_cm,
            "integrator":      self.integrator_name,
            "dt":              self.base_dt,
            "energy_error":    rel_E_err,
            "L_error":         rel_L_err,
            "step":            self.step_count,
        }

    # ── Orbital info for a body ───────────────────────────────────────────────
    def orbital_info(self, body: CelestialBody) -> Optional[dict]:
        """Compute Keplerian elements for body relative to most massive body."""
        active = [b for b in self.bodies if not b.is_absorbed and b.id != body.id]
        if not active:
            return None
        central = max(active, key=lambda b: b.mass)
        return orbital_elements(body, central, self.G)

    # ── CSV export ────────────────────────────────────────────────────────────
    def export_csv(self, path: str = "simulation_data.csv") -> None:
        """
        Export conservation law history to CSV.
        Columns: time, KE, PE, E_total, L, |p|, |ΔE/E₀|
        """
        rows = zip(
            self.energy_history,
            self.L_history,
            self.p_history,
            self.energy_err_hist,
        )
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time_yr", "KE", "PE", "E_total",
                        "angular_momentum", "p_magnitude", "rel_energy_error"])
            for (t, ke, pe, e), (_, L), (_, p), (_, err) in rows:
                w.writerow([t, ke, pe, e, L, p, err])
        print(f"  Exported {len(self.energy_history)} records → {path}")
