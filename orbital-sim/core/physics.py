"""
core/physics.py — Gravitational Physics Engine
===============================================

Implements:
    • N-body gravitational force computation  F = G m₁ m₂ / r² r̂
    • Gravitational softening to avoid singularities
    • System energy (kinetic + potential)
    • Linear and angular momentum
    • Center of mass
    • Keplerian orbital element extraction (a, e, T, ω)
    • Lyapunov exponent estimation (chaos detection)

All quantities in the AU / M_sun / yr unit system unless noted.
G = 4π²  in these units (exact from Kepler's 3rd law for Earth's orbit).
"""

from __future__ import annotations
import copy
import numpy as np
from typing import List, Optional, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from core.body import CelestialBody

# ── Gravitational constant ────────────────────────────────────────────────────
G_SI           = 6.674e-11          # m³ kg⁻¹ s⁻²
G_AU_MSUN_YR2  = 4.0 * np.pi**2    # AU³ M_sun⁻¹ yr⁻²  ← simulation default


# ═══════════════════════════════════════════════════════════════════════════════
#  FORCE & ACCELERATION
# ═══════════════════════════════════════════════════════════════════════════════

def gravitational_force(
    body_a: "CelestialBody",
    body_b: "CelestialBody",
    G: float,
    softening: float = 1e-3,
) -> np.ndarray:
    """
    Force on body_a due to body_b.

        F = G m_a m_b / (r² + ε²)  ·  r̂

    The softening length ε prevents numerical blow-up when r → 0
    (Plummer softening). For ε=0 this reduces to Newton's law.

    Args:
        softening: ε in AU (default 0.001 AU ≈ 150 000 km)
    Returns:
        Force vector [Fx, Fy] on body_a in M_sun·AU·yr⁻²
    """
    r_vec = body_b.position - body_a.position
    r_sq  = float(np.dot(r_vec, r_vec)) + softening**2
    r_mag = np.sqrt(r_sq)
    return (G * body_a.mass * body_b.mass / r_sq) * (r_vec / r_mag)


def acceleration(
    body:      "CelestialBody",
    all_bodies: List["CelestialBody"],
    G:         float,
    softening: float = 1e-3,
) -> np.ndarray:
    """
    Total gravitational acceleration on `body` from all others.
        a = ΣF / m
    """
    F = np.zeros(2, dtype=np.float64)
    for other in all_bodies:
        if other.id != body.id and not other.is_absorbed:
            F += gravitational_force(body, other, G, softening)
    return F / body.mass


# ═══════════════════════════════════════════════════════════════════════════════
#  CONSERVATION QUANTITIES
# ═══════════════════════════════════════════════════════════════════════════════

def system_energy(
    bodies: List["CelestialBody"], G: float
) -> Tuple[float, float, float]:
    """
    Total mechanical energy of the N-body system.

        E = KE + PE
        KE = Σ ½ m_i v_i²
        PE = Σ_{i<j}  −G m_i m_j / r_ij

    Returns:
        (KE, PE, E_total) in M_sun·AU²·yr⁻²
    """
    active = [b for b in bodies if not b.is_absorbed]

    KE = sum(b.kinetic_energy for b in active)

    PE = 0.0
    for i, bi in enumerate(active):
        for bj in active[i + 1:]:
            r = float(np.linalg.norm(bj.position - bi.position))
            if r > 1e-10:
                PE -= G * bi.mass * bj.mass / r

    return KE, PE, KE + PE


def center_of_mass(
    bodies: List["CelestialBody"],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    CoM position and velocity.
        r_cm = Σ m_i r_i / M
        v_cm = Σ m_i v_i / M
    """
    active = [b for b in bodies if not b.is_absorbed]
    M = sum(b.mass for b in active)
    if M < 1e-30:
        return np.zeros(2), np.zeros(2)
    r_cm = sum(b.mass * b.position for b in active) / M
    v_cm = sum(b.mass * b.velocity for b in active) / M
    return r_cm, v_cm


def angular_momentum(
    bodies: List["CelestialBody"],
    origin: Optional[np.ndarray] = None,
) -> float:
    """
    Total angular momentum (scalar z-component in 2-D).
        L = Σ m_i (r_i × v_i)_z
    Conserved when no external torques act on the system.
    """
    if origin is None:
        origin, _ = center_of_mass(bodies)
    return sum(
        b.angular_momentum_about(origin)
        for b in bodies
        if not b.is_absorbed
    )


def linear_momentum(bodies: List["CelestialBody"]) -> np.ndarray:
    """
    Total linear momentum p = Σ m_i v_i.
    Conserved in a closed system (no external forces).
    """
    active = [b for b in bodies if not b.is_absorbed]
    return sum(b.momentum for b in active) if active else np.zeros(2)


# ═══════════════════════════════════════════════════════════════════════════════
#  KEPLERIAN ORBITAL ELEMENTS
# ═══════════════════════════════════════════════════════════════════════════════

def orbital_elements(
    body:         "CelestialBody",
    central:      "CelestialBody",
    G:            float,
) -> Optional[dict]:
    """
    Extract Keplerian orbital elements for `body` orbiting `central`.

    Uses the vis-viva equation and eccentricity vector:
        E_spec = ½ v² − μ/r       (specific orbital energy)
        a      = −μ / (2 E_spec)  (semi-major axis)
        e      = |e⃗|              (eccentricity)
        T      = 2π √(a³/μ)       (period, Kepler's 3rd law)
        v_esc  = √(2μ/r)          (escape velocity at current r)

    Returns None if the orbit cannot be computed (e.g. r ≈ 0).
    """
    mu    = G * (body.mass + central.mass)      # gravitational parameter
    r_vec = body.position - central.position
    v_vec = body.velocity - central.velocity
    r     = float(np.linalg.norm(r_vec))
    v     = float(np.linalg.norm(v_vec))

    if r < 1e-10 or mu < 1e-30:
        return None

    # Specific orbital energy (vis-viva equation)
    E_spec = 0.5 * v**2 - mu / r

    # Semi-major axis
    if abs(E_spec) < 1e-12:
        a = np.inf                              # parabolic
    else:
        a = -mu / (2.0 * E_spec)

    # Specific angular momentum (z-component)
    h = float(r_vec[0] * v_vec[1] - r_vec[1] * v_vec[0])

    # Eccentricity vector: e⃗ = (v⃗ × h⃗)/μ − r̂
    v_cross_h = np.array([v_vec[1] * h, -v_vec[0] * h])
    e_vec     = v_cross_h / mu - r_vec / r
    e         = float(np.linalg.norm(e_vec))

    # Orbital period (Kepler's 3rd law)
    if np.isfinite(a) and a > 0:
        T = 2.0 * np.pi * np.sqrt(a**3 / mu)
    else:
        T = np.inf

    # Periapsis / apoapsis
    r_peri = a * (1 - e) if np.isfinite(a) and e < 1 else None
    r_apo  = a * (1 + e) if np.isfinite(a) and e < 1 else None

    if e < 0.01:
        orbit_type = "circular"
    elif e < 1.0:
        orbit_type = "elliptical"
    elif abs(e - 1.0) < 0.01:
        orbit_type = "parabolic"
    else:
        orbit_type = "hyperbolic"

    return {
        "semi_major_axis":    a,
        "eccentricity":       e,
        "period":             T,
        "specific_energy":    E_spec,
        "angular_momentum":   h,
        "escape_velocity":    np.sqrt(2.0 * mu / r),
        "periapsis":          r_peri,
        "apoapsis":           r_apo,
        "orbit_type":         orbit_type,
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  CHAOS ANALYSIS — LYAPUNOV EXPONENT
# ═══════════════════════════════════════════════════════════════════════════════

def lyapunov_exponent(
    simulator,
    perturbation: float = 1e-8,
    steps:        int   = 2000,
) -> float:
    """
    Estimate the maximum Lyapunov exponent λ of the trajectory.

    Method:
        1. Clone the simulator, perturb one body's position by δ₀.
        2. Evolve both reference and perturbed systems in parallel.
        3. After each step, measure the phase-space separation δ(t).
        4. Accumulate  ln(δ/δ₀) and renormalise to avoid overflow.
        5. λ ≈ (1/T) Σ ln(δᵢ / δ₀)

    Interpretation:
        λ > 0  →  chaotic (exponential divergence)
        λ ≈ 0  →  marginally stable
        λ < 0  →  stable attractor

    Args:
        simulator   : The running Simulator instance
        perturbation: Initial phase-space displacement δ₀
        steps       : Number of integration steps to average over

    Returns:
        Estimated λ  (yr⁻¹)
    """
    sim_ref  = simulator
    sim_pert = copy.deepcopy(simulator)

    # Perturb position of first active body
    active_pert = [b for b in sim_pert.bodies if not b.is_absorbed]
    if not active_pert:
        return 0.0
    active_pert[0].position[0] += perturbation

    d0          = perturbation
    lyap_sum    = 0.0

    for _ in range(steps):
        sim_ref.step()
        sim_pert.step()

        # Phase-space distance (position + velocity)
        d_sq = 0.0
        ref_active  = [b for b in sim_ref.bodies  if not b.is_absorbed]
        pert_active = [b for b in sim_pert.bodies if not b.is_absorbed]

        for br, bp in zip(ref_active, pert_active):
            d_sq += float(np.sum((bp.position - br.position)**2))
            d_sq += float(np.sum((bp.velocity - br.velocity)**2))

        d = np.sqrt(max(d_sq, 1e-30))

        if d > 0:
            lyap_sum += np.log(d / d0)
            # Renormalise perturbation back to δ₀
            scale = d0 / d
            for br, bp in zip(ref_active, pert_active):
                bp.position = br.position + (bp.position - br.position) * scale
                bp.velocity = br.velocity + (bp.velocity - br.velocity) * scale

    total_time = steps * simulator.dt
    return lyap_sum / total_time if total_time > 0 else 0.0
