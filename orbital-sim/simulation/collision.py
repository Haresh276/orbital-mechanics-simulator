"""
simulation/collision.py — Collision Detection & Resolution
===========================================================

Detection:
    Sphere overlap test: collision when |r_i − r_j| < R_i + R_j

Two resolution models:

1. Perfectly inelastic merger (default when mass ratio > threshold)
   •  Bodies merge into one larger body
   •  Conserves: linear momentum  p = m₁v₁ + m₂v₂
   •  New radius: volume-conserving  R = (R₁³ + R₂³)^(1/3)
   •  Kinetic energy is NOT conserved (lost as heat/light)

2. Partially elastic bounce (similar-mass bodies)
   •  Uses coefficient of restitution  e ∈ [0, 1]
   •  Impulse along collision normal:  J = (1+e) v_rel·n̂ / (1/m₁ + 1/m₂)
   •  e = 1 → perfectly elastic (KE conserved)
   •  e = 0 → perfectly inelastic (same as merger)
"""

from __future__ import annotations
import numpy as np
from typing import List, TYPE_CHECKING

if TYPE_CHECKING:
    from core.body import CelestialBody


class CollisionHandler:
    """
    Detects and resolves pairwise collisions each simulation step.

    Args:
        merge_mass_ratio   : If m_large / m_small > this, smaller is absorbed.
        restitution        : Coefficient e for elastic collisions (0–1).
    """

    def __init__(
        self,
        merge_mass_ratio: float = 5.0,
        restitution:      float = 0.8,
    ) -> None:
        self.merge_mass_ratio = merge_mass_ratio
        self.e                = restitution
        self.collision_log: List[dict] = []   # audit trail for analytics

    # ── Public API ────────────────────────────────────────────────────────────
    def process(self, bodies: List["CelestialBody"]) -> None:
        """Check all O(n²) pairs and resolve any overlapping bodies."""
        active = [b for b in bodies if not b.is_absorbed]

        for i in range(len(active)):
            for j in range(i + 1, len(active)):
                bi, bj = active[i], active[j]
                if bi.is_absorbed or bj.is_absorbed:
                    continue
                dist = bi.distance_to(bj)
                if dist < (bi.radius + bj.radius):
                    self._resolve(bi, bj, dist)

    # ── Internal resolution ───────────────────────────────────────────────────
    def _resolve(
        self,
        bi: "CelestialBody",
        bj: "CelestialBody",
        dist: float,
    ) -> None:
        ratio = max(bi.mass, bj.mass) / max(min(bi.mass, bj.mass), 1e-30)
        if ratio >= self.merge_mass_ratio:
            self._merge(bi, bj)
        else:
            self._elastic_bounce(bi, bj, dist)

    def _merge(
        self,
        bi: "CelestialBody",
        bj: "CelestialBody",
    ) -> None:
        """
        Inelastic merger — small body absorbed into large.

        Conservation of momentum:
            M_new V_new = m₁ v₁ + m₂ v₂
        Conservation of volume (spherical):
            R_new = (R₁³ + R₂³)^(1/3)
        """
        larger, smaller = (bi, bj) if bi.mass >= bj.mass else (bj, bi)

        p_total       = bi.mass * bi.velocity + bj.mass * bj.velocity
        new_mass      = bi.mass + bj.mass

        larger.velocity = p_total / new_mass
        larger.mass     = new_mass
        larger.radius   = (bi.radius**3 + bj.radius**3) ** (1.0 / 3.0)

        smaller.is_absorbed = True

        self.collision_log.append({
            "type":     "merge",
            "survivor": larger.name,
            "absorbed": smaller.name,
            "new_mass": new_mass,
        })

    def _elastic_bounce(
        self,
        bi: "CelestialBody",
        bj: "CelestialBody",
        dist: float,
    ) -> None:
        """
        Partially elastic collision using impulse mechanics.

        Impulse magnitude along collision normal n̂:
            J = (1 + e) (v_rel · n̂) / (1/m₁ + 1/m₂)

        Velocity updates:
            v₁' = v₁ − (J/m₁) n̂
            v₂' = v₂ + (J/m₂) n̂
        """
        n = bj.position - bi.position
        n_norm = np.linalg.norm(n)
        if n_norm < 1e-12:
            return
        n = n / n_norm

        v_rel   = bi.velocity - bj.velocity
        v_rel_n = float(np.dot(v_rel, n))

        # Only resolve if bodies are approaching
        if v_rel_n <= 0:
            return

        J = (1.0 + self.e) * v_rel_n / (1.0 / bi.mass + 1.0 / bj.mass)

        bi.velocity -= (J / bi.mass) * n
        bj.velocity += (J / bj.mass) * n

        # Push bodies apart so they no longer overlap
        overlap = (bi.radius + bj.radius) - n_norm + 1e-6
        if overlap > 0:
            bi.position -= 0.5 * overlap * n
            bj.position += 0.5 * overlap * n

        self.collision_log.append({
            "type": "bounce",
            "body_a": bi.name,
            "body_b": bj.name,
        })
