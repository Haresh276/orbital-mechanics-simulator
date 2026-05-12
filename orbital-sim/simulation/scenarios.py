"""
simulation/scenarios.py — Preset Simulation Scenarios
======================================================

Each scenario demonstrates a different regime of gravitational physics:

  solar_system    — Realistic inner solar system with actual orbital data
  binary_star     — Equal-mass binary + circumbinary planet
  figure_eight    — Choreographic 3-body solution (Moore/Chenciner-Montgomery)
  slingshot       — Gravity-assist manoeuvre (probe gains speed near Jupiter)
  galaxy_collision— Two mini-galaxies on collision course
  three_body_chaos— Random 3-body: demonstrates chaos & Lyapunov divergence
  lagrange_points — Sun-Earth L4/L5 Trojan stability

All initial conditions are in the AU / M_sun / yr coordinate system.
G = 4π² in these units.
"""

from __future__ import annotations
import numpy as np
from core.body import CelestialBody

_G = 4.0 * np.pi**2   # gravitational constant in AU/M_sun/yr units


def _v_circ(M_central: float, r: float) -> float:
    """Circular orbital speed: v = √(GM/r)."""
    return np.sqrt(_G * M_central / r)


# ═══════════════════════════════════════════════════════════════════════════════
class ScenarioManager:
    """
    Manages the catalogue of preset scenarios and supports cycling through them.
    """

    CATALOGUE = [
        "solar_system",
        "binary_star",
        "figure_eight",
        "slingshot",
        "galaxy_collision",
        "three_body_chaos",
        "lagrange_points",
    ]

    def __init__(self) -> None:
        self._idx    = 0
        self.current = self.CATALOGUE[0]

    # ── Public ────────────────────────────────────────────────────────────────
    def load(self, name: str) -> list:
        """Load and return the body list for the named scenario."""
        if name in self.CATALOGUE:
            self._idx    = self.CATALOGUE.index(name)
            self.current = name
        fn = getattr(self, f"_{name}", self._solar_system)
        return fn()

    def next(self) -> str:
        """Advance to the next scenario and return its name."""
        self._idx    = (self._idx + 1) % len(self.CATALOGUE)
        self.current = self.CATALOGUE[self._idx]
        return self.current

    # ═══════════════════════════════════════════════════════════════════════════
    #  SCENARIO IMPLEMENTATIONS
    # ═══════════════════════════════════════════════════════════════════════════

    # ── 1. Inner Solar System ─────────────────────────────────────────────────
    def _solar_system(self) -> list:
        """
        Sun + Mercury through Jupiter with realistic eccentricities.
        Planets start at perihelion; velocity set by vis-viva equation:
            v_peri = √(GM/a · (1+e)/(1−e))
        """
        bodies = [
            CelestialBody("Sun",     mass=1.0,
                          position=[0, 0], velocity=[0, 0],
                          radius=0.06, color=(255, 220, 50)),
        ]

        # name, a (AU), eccentricity e, mass (M_sun), color
        planets = [
            ("Mercury", 0.387, 0.206, 1.66e-7,  (190, 190, 190)),
            ("Venus",   0.723, 0.007, 2.45e-6,  (230, 185, 90)),
            ("Earth",   1.000, 0.017, 3.00e-6,  (65, 135, 235)),
            ("Mars",    1.524, 0.093, 3.23e-7,  (210, 80,  55)),
            ("Jupiter", 5.203, 0.049, 9.55e-4,  (220, 185, 135)),
        ]

        for name, a, e, M, color in planets:
            r = a * (1 - e)                          # perihelion distance
            v = np.sqrt(_G / a * (1 + e) / (1 - e)) # perihelion speed
            bodies.append(CelestialBody(
                name=name, mass=M,
                position=[r, 0.0], velocity=[0.0, v],
                radius=0.012, color=color,
            ))
        return bodies

    # ── 2. Binary Star + Planet ───────────────────────────────────────────────
    def _binary_star(self) -> list:
        """
        Two equal-mass stars in a circular orbit around their CoM,
        plus a circumbinary planet at a safe outer orbit.
        Demonstrates: Roche lobe physics, binary period, planetary stability.
        """
        M     = 0.5      # each star (total = 1 M_sun)
        sep   = 1.0      # separation in AU
        T_bin = 2 * np.pi * np.sqrt((sep/2)**3 / (_G * M))
        v     = np.pi * sep / T_bin   # orbital speed of each star

        r_planet  = 4.0
        v_planet  = _v_circ(2 * M, r_planet)

        return [
            CelestialBody("Star-A", mass=M,
                          position=[-sep/2, 0], velocity=[0, -v],
                          radius=0.045, color=(255, 140, 40)),
            CelestialBody("Star-B", mass=M,
                          position=[ sep/2, 0], velocity=[0,  v],
                          radius=0.045, color=(100, 180, 255)),
            CelestialBody("Planet", mass=1e-5,
                          position=[r_planet, 0], velocity=[0, v_planet],
                          radius=0.014, color=(80, 210, 120)),
        ]

    # ── 3. Figure-Eight Three-Body ────────────────────────────────────────────
    def _figure_eight(self) -> list:
        """
        The famous figure-8 choreographic solution of the three-body problem.
        Discovered numerically by Cris Moore (1993), proved by Chenciner &
        Montgomery (2000).

        Three equal masses chase each other along the same figure-8 orbit.
        This is one of only ~3000 known stable periodic three-body orbits.

        Original IC from Chenciner & Montgomery (G=1, m=1).
        We scale to G=4π² by adjusting mass: m = 1/(4π²).
        """
        m  = 1.0 / _G    # mass so that effective G·m = 1

        # Chenciner-Montgomery initial conditions
        x1 = 0.97000436;  y1 = -0.24308753
        vx3 = -0.93240737; vy3 = -0.86473146

        return [
            CelestialBody("A", mass=m,
                          position=[ x1,  y1],
                          velocity=[-vx3/2, -vy3/2],
                          radius=0.035, color=(255,  80,  80)),
            CelestialBody("B", mass=m,
                          position=[-x1, -y1],
                          velocity=[-vx3/2, -vy3/2],
                          radius=0.035, color=( 80, 255,  80)),
            CelestialBody("C", mass=m,
                          position=[0.0, 0.0],
                          velocity=[vx3, vy3],
                          radius=0.035, color=( 80,  80, 255)),
        ]

    # ── 4. Gravitational Slingshot ────────────────────────────────────────────
    def _slingshot(self) -> list:
        """
        Gravity-assist (slingshot) manoeuvre.

        A lightweight probe approaches Jupiter from the inner solar system.
        In Jupiter's rest frame the probe's speed is unchanged (elastic
        scattering); in the Sun's frame it gains energy.

        This is how Voyager 1/2, New Horizons, and Cassini achieved
        escape velocity from the Solar System.
        """
        v_jup = _v_circ(1.0, 5.2)

        return [
            CelestialBody("Sun",     mass=1.0,
                          position=[0, 0], velocity=[0, 0],
                          radius=0.06, color=(255, 220, 50), fixed=True),
            CelestialBody("Jupiter", mass=9.55e-4,
                          position=[5.2, 0], velocity=[0, v_jup],
                          radius=0.04, color=(210, 170, 110)),
            # Probe: launched from near Earth, aimed at Jupiter flyby
            CelestialBody("Probe",   mass=1e-14,
                          position=[-1.5, -2.0], velocity=[2.2, 1.5],
                          radius=0.009, color=(220,  60, 220)),
        ]

    # ── 5. Galaxy Collision ───────────────────────────────────────────────────
    def _galaxy_collision(self) -> list:
        """
        Two mini-galaxies (1 central star + 4 orbiting stars) on a
        collision course. Demonstrates tidal disruption and star capture.
        Analogous to the Milky Way – Andromeda merger in ~4.5 Gyr.
        """
        bodies = []

        def make_galaxy(cx, cy, vx, vy, color_star, color_planet, n_planets=4):
            M_star = 1.0
            bodies.append(CelestialBody(
                f"Star@({cx:.0f},{cy:.0f})", mass=M_star,
                position=[cx, cy], velocity=[vx, vy],
                radius=0.05, color=color_star,
            ))
            for i in range(n_planets):
                angle = 2 * np.pi * i / n_planets
                r     = 0.6 + 0.3 * (i % 2)
                v_orb = _v_circ(M_star, r)
                bodies.append(CelestialBody(
                    f"Star{i}@({cx:.0f},{cy:.0f})", mass=5e-4,
                    position=[cx + r*np.cos(angle), cy + r*np.sin(angle)],
                    velocity=[vx - v_orb*np.sin(angle), vy + v_orb*np.cos(angle)],
                    radius=0.018, color=color_planet,
                ))

        make_galaxy(-4, 0.5,  0.7,  0.0, (255, 200,  80), (255, 160,  60))
        make_galaxy( 4, -0.5, -0.7,  0.0, ( 80, 160, 255), ( 80, 200, 240))
        return bodies

    # ── 6. Three-Body Chaos ───────────────────────────────────────────────────
    def _three_body_chaos(self) -> list:
        """
        Three equal-mass bodies with random initial conditions.

        The three-body problem is generically chaotic (Poincaré, 1890):
        nearby trajectories diverge exponentially, characterised by a
        positive Lyapunov exponent.  Press 'L' to compute it.
        """
        rng = np.random.default_rng(seed=137)  # reproducible chaos
        m   = 1.0 / _G
        colors = [(255, 80, 80), (80, 255, 80), (80, 80, 255)]
        bodies = []
        total_v = np.zeros(2)

        for i in range(3):
            pos = rng.uniform(-1.5, 1.5, 2)
            vel = rng.uniform(-0.8, 0.8, 2)
            total_v += m * vel
            bodies.append(CelestialBody(
                f"Body-{i+1}", mass=m,
                position=pos, velocity=vel,
                radius=0.035, color=colors[i],
            ))

        # Remove centre-of-mass drift
        v_cm = total_v / (3 * m)
        for b in bodies:
            b.velocity -= v_cm

        return bodies

    # ── 7. Lagrange Points ────────────────────────────────────────────────────
    def _lagrange_points(self) -> list:
        """
        Sun-Earth system with test particles placed at the five Lagrange points.

        L1 (between Sun-Earth)  : unstable saddle — used by SOHO, JWST
        L2 (behind Earth)       : unstable saddle — used by Herschel, Planck
        L3 (opposite Earth)     : unstable — no practical missions
        L4 (60° ahead of Earth) : stable — Greek Trojans (Jupiter), Theia hypothesis
        L5 (60° behind Earth)   : stable — Trojan Trojans

        Stability condition: m_small / m_large < 0.0385 (√(27) criterion).
        For Sun-Earth: m_Earth/m_Sun ≈ 3×10⁻⁶ ≪ 0.0385  →  L4, L5 stable.
        """
        M_sun   = 1.0
        M_earth = 3.0e-6
        a       = 1.0
        v_e     = _v_circ(M_sun, a)

        # L1 — between Sun and Earth (approx r_L1 ≈ a(1 - (M_e/3M_s)^(1/3)))
        r_L1 = a * (1 - (M_earth / (3 * M_sun)) ** (1.0/3.0))

        # L2 — behind Earth
        r_L2 = a * (1 + (M_earth / (3 * M_sun)) ** (1.0/3.0))

        # L3 — opposite side (≈ a but slightly less)
        r_L3 = a * (1 - 7/12 * M_earth / M_sun)

        bodies = [
            CelestialBody("Sun",   mass=M_sun,   position=[0, 0],  velocity=[0, 0],
                          radius=0.06, color=(255, 220, 50)),
            CelestialBody("Earth", mass=M_earth, position=[a, 0],  velocity=[0, v_e],
                          radius=0.014, color=(65, 135, 235)),

            # L4 — 60° ahead: stable
            CelestialBody("L4★",  mass=1e-12,
                          position=[a*np.cos(np.pi/3), a*np.sin(np.pi/3)],
                          velocity=[-v_e*np.sin(np.pi/3), v_e*np.cos(np.pi/3)],
                          radius=0.008, color=(255, 215, 0)),

            # L5 — 60° behind: stable
            CelestialBody("L5★",  mass=1e-12,
                          position=[a*np.cos(-np.pi/3), a*np.sin(-np.pi/3)],
                          velocity=[-v_e*np.sin(-np.pi/3), v_e*np.cos(-np.pi/3)],
                          radius=0.008, color=(50, 255, 180)),

            # L1 — unstable
            CelestialBody("L1",   mass=1e-12,
                          position=[r_L1, 0],
                          velocity=[0, _v_circ(M_sun, r_L1)],
                          radius=0.007, color=(255, 80, 80)),

            # L2 — unstable
            CelestialBody("L2",   mass=1e-12,
                          position=[r_L2, 0],
                          velocity=[0, _v_circ(M_sun, r_L2)],
                          radius=0.007, color=(255, 120, 80)),
        ]
        return bodies
