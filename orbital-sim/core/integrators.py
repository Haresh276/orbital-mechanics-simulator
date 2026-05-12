"""
core/integrators.py — Numerical Integration Methods
====================================================

Three integrators are implemented, ordered by increasing accuracy
and computational cost per step:

┌─────────────────┬───────┬───────────────┬──────────────────────────────┐
│ Method          │ Order │ Force evals/  │ Properties                   │
│                 │       │ step          │                               │
├─────────────────┼───────┼───────────────┼──────────────────────────────┤
│ Euler           │   1   │      1        │ Simple; energy drift O(dt)   │
│ Velocity Verlet │   2   │      2        │ Symplectic; energy conserved │
│ RK4             │   4   │      4        │ Highest accuracy; non-sympl. │
└─────────────────┴───────┴───────────────┴──────────────────────────────┘

Symplectic integrators (Verlet) preserve a *modified* Hamiltonian exactly,
which prevents the secular energy growth seen with Euler and RK4.
For long-duration orbital simulations Verlet is often preferred;
for short high-precision manoeuvres (rocket burns, close flybys) RK4 wins.

Switching between integrators mid-simulation is intentionally supported
so users can compare energy conservation quality in real time.
"""

from __future__ import annotations
import numpy as np
from typing import List, TYPE_CHECKING

if TYPE_CHECKING:
    from core.body import CelestialBody

from core.physics import acceleration


# ═══════════════════════════════════════════════════════════════════════════════
#  EULER  (1st order, explicit)
# ═══════════════════════════════════════════════════════════════════════════════

def euler_step(
    bodies:    List["CelestialBody"],
    G:         float,
    dt:        float,
    softening: float = 1e-3,
) -> None:
    """
    Explicit Euler integration.

        x(t+dt)  =  x(t) + v(t) dt
        v(t+dt)  =  v(t) + a(t) dt

    Local error O(dt²), global error O(dt).
    Energy grows linearly with time — unsuitable for long runs.
    """
    active = [b for b in bodies if not b.is_absorbed and not b.fixed]

    # Single force evaluation at current state
    accels = {b.id: acceleration(b, bodies, G, softening) for b in active}

    for b in active:
        b.position += b.velocity * dt
        b.velocity += accels[b.id] * dt


# ═══════════════════════════════════════════════════════════════════════════════
#  VELOCITY VERLET  (2nd order, symplectic)
# ═══════════════════════════════════════════════════════════════════════════════

def velocity_verlet_step(
    bodies:    List["CelestialBody"],
    G:         float,
    dt:        float,
    softening: float = 1e-3,
) -> None:
    """
    Velocity Verlet (Störmer–Verlet) symplectic integrator.

        x(t+dt)  =  x(t) + v(t) dt + ½ a(t) dt²
        v(t+dt)  =  v(t) + ½ [a(t) + a(t+dt)] dt

    Local error O(dt³), global error O(dt²).
    Symplectic → phase-space volume is conserved (Liouville's theorem).
    Long-term energy error oscillates but does NOT drift secularly.
    This is the integrator used in most molecular dynamics codes.
    """
    active = [b for b in bodies if not b.is_absorbed and not b.fixed]

    # Step 1 — acceleration at current positions
    a_old = {b.id: acceleration(b, bodies, G, softening) for b in active}

    # Step 2 — advance positions (half-kick already in a_old)
    for b in active:
        b.position += b.velocity * dt + 0.5 * a_old[b.id] * dt**2

    # Step 3 — acceleration at new positions
    a_new = {b.id: acceleration(b, bodies, G, softening) for b in active}

    # Step 4 — advance velocities using average acceleration
    for b in active:
        b.velocity += 0.5 * (a_old[b.id] + a_new[b.id]) * dt


# ═══════════════════════════════════════════════════════════════════════════════
#  RUNGE-KUTTA 4  (4th order, non-symplectic)
# ═══════════════════════════════════════════════════════════════════════════════

def rk4_step(
    bodies:    List["CelestialBody"],
    G:         float,
    dt:        float,
    softening: float = 1e-3,
) -> None:
    """
    Classical 4th-order Runge-Kutta integration.

    The state vector y = (x₁, v₁, x₂, v₂, …) evolves as:
        ẏ = f(y)  where  ẋ_i = v_i,  v̇_i = a_i(y)

    RK4 update:
        k1 = f(y)
        k2 = f(y + dt/2 · k1)
        k3 = f(y + dt/2 · k2)
        k4 = f(y + dt   · k3)
        y(t+dt) = y(t) + dt/6 · (k1 + 2k2 + 2k3 + k4)

    Local error O(dt⁵), global error O(dt⁴).
    Not symplectic — shows slow secular energy drift over many orbits,
    but is more accurate per step than Verlet for the same dt.
    """
    active = [b for b in bodies if not b.is_absorbed and not b.fixed]
    if not active:
        return

    # Save original state so intermediate stages don't corrupt each other
    x0 = {b.id: b.position.copy() for b in active}
    v0 = {b.id: b.velocity.copy() for b in active}

    def derivatives() -> dict:
        """Return {id: (dx/dt, dv/dt)} = {id: (velocity, acceleration)}."""
        return {
            b.id: (b.velocity.copy(), acceleration(b, bodies, G, softening))
            for b in active
        }

    # ── k1 at (x0, v0) ───────────────────────────────────────────────────────
    k1 = derivatives()

    # ── k2 at (x0 + dt/2·k1_x,  v0 + dt/2·k1_v) ────────────────────────────
    for b in active:
        b.position = x0[b.id] + 0.5 * dt * k1[b.id][0]
        b.velocity = v0[b.id] + 0.5 * dt * k1[b.id][1]
    k2 = derivatives()

    # ── k3 at (x0 + dt/2·k2_x,  v0 + dt/2·k2_v) ────────────────────────────
    for b in active:
        b.position = x0[b.id] + 0.5 * dt * k2[b.id][0]
        b.velocity = v0[b.id] + 0.5 * dt * k2[b.id][1]
    k3 = derivatives()

    # ── k4 at (x0 + dt·k3_x,  v0 + dt·k3_v) ────────────────────────────────
    for b in active:
        b.position = x0[b.id] + dt * k3[b.id][0]
        b.velocity = v0[b.id] + dt * k3[b.id][1]
    k4 = derivatives()

    # ── Final weighted average ────────────────────────────────────────────────
    for b in active:
        dx = k1[b.id][0] + 2*k2[b.id][0] + 2*k3[b.id][0] + k4[b.id][0]
        dv = k1[b.id][1] + 2*k2[b.id][1] + 2*k3[b.id][1] + k4[b.id][1]
        b.position = x0[b.id] + (dt / 6.0) * dx
        b.velocity = v0[b.id] + (dt / 6.0) * dv


# ── Registry ──────────────────────────────────────────────────────────────────
INTEGRATORS = {
    "euler":  euler_step,
    "verlet": velocity_verlet_step,
    "rk4":    rk4_step,
}

INTEGRATOR_CYCLE = ["euler", "verlet", "rk4"]   # order for key cycling
