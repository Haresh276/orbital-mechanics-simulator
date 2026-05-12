"""
core/body.py — Celestial Body Representation
=============================================

Stores the physical state of a gravitating body in the simulation.

Units (default AU / M_sun / year system):
    position  : AU (1 AU = 1.496 × 10¹¹ m)
    velocity  : AU yr⁻¹
    mass      : M_sun (1 M_sun = 1.989 × 10³⁰ kg)
    radius    : AU (used for collision detection and rendering)

In this unit system, the gravitational constant is exactly:
    G = 4π² AU³ M_sun⁻¹ yr⁻²   (derived from Kepler's 3rd law)
"""

import uuid
import numpy as np
from dataclasses import dataclass, field
from typing import Tuple, List, Optional


@dataclass
class CelestialBody:
    """
    Represents a gravitating point-mass body in the N-body simulation.

    Attributes:
        name     : Human-readable label
        mass     : Mass in solar masses (M_sun)
        position : 2D position vector [x, y] in AU
        velocity : 2D velocity vector [vx, vy] in AU/yr
        radius   : Physical radius in AU (for collision detection)
        color    : RGB tuple for rendering
        fixed    : If True, body is treated as immovable (e.g., background star)
        max_trail: Maximum number of trail positions to keep in memory
    """
    name:      str
    mass:      float
    position:  np.ndarray
    velocity:  np.ndarray
    radius:    float                 = 0.02
    color:     Tuple[int, int, int]  = (255, 255, 255)
    fixed:     bool                  = False
    max_trail: int                   = 600

    # ── Initialisation ───────────────────────────────────────────────────────
    def __post_init__(self):
        self.position   = np.array(self.position,  dtype=np.float64)
        self.velocity   = np.array(self.velocity,  dtype=np.float64)
        self.id         = str(uuid.uuid4())[:8]
        self.is_absorbed = False

        # Positional trail (list of np.ndarray) for rendering
        self.trail: List[np.ndarray] = []

        # Per-body time-series data for analytics
        self.history: dict = {
            "time":   [],
            "speed":  [],
            "KE":     [],
            "x":      [],
            "y":      [],
            "vx":     [],
            "vy":     [],
        }

    # ── Properties ───────────────────────────────────────────────────────────
    @property
    def speed(self) -> float:
        """Scalar speed |v| in AU/yr."""
        return float(np.linalg.norm(self.velocity))

    @property
    def kinetic_energy(self) -> float:
        """KE = ½ m v²  (M_sun · AU² · yr⁻²)."""
        return 0.5 * self.mass * float(np.dot(self.velocity, self.velocity))

    @property
    def momentum(self) -> np.ndarray:
        """Linear momentum p = mv."""
        return self.mass * self.velocity

    # ── Methods ──────────────────────────────────────────────────────────────
    def angular_momentum_about(self, origin: np.ndarray) -> float:
        """
        Scalar angular momentum (z-component) about a given origin.
            L = m (r × v)_z  =  m (r_x v_y − r_y v_x)
        """
        r = self.position - origin
        return self.mass * (r[0] * self.velocity[1] - r[1] * self.velocity[0])

    def distance_to(self, other: "CelestialBody") -> float:
        """Euclidean distance to another body (AU)."""
        return float(np.linalg.norm(other.position - self.position))

    def update_trail(self) -> None:
        """Append current position to trail; evict oldest point if at capacity."""
        if not self.is_absorbed:
            self.trail.append(self.position.copy())
            if len(self.trail) > self.max_trail:
                self.trail.pop(0)

    def record_history(self, t: float) -> None:
        """Snapshot current state into history buffers."""
        self.history["time"].append(t)
        self.history["speed"].append(self.speed)
        self.history["KE"].append(self.kinetic_energy)
        self.history["x"].append(float(self.position[0]))
        self.history["y"].append(float(self.position[1]))
        self.history["vx"].append(float(self.velocity[0]))
        self.history["vy"].append(float(self.velocity[1]))

    def trim_history(self, max_len: int = 5000) -> None:
        """Keep history within memory bounds."""
        for k in self.history:
            if len(self.history[k]) > max_len:
                self.history[k] = self.history[k][max_len // 2:]

    def __repr__(self) -> str:
        return (
            f"CelestialBody(name='{self.name}', "
            f"mass={self.mass:.3e} M☉, "
            f"pos=[{self.position[0]:.3f}, {self.position[1]:.3f}] AU, "
            f"speed={self.speed:.4f} AU/yr)"
        )
