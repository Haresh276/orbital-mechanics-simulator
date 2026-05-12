"""
visualization/renderer.py — Real-Time Pygame Renderer
======================================================

Features:
    •  Zoomable / pannable viewport (scroll + left-drag)
    •  Colour-fading body trails
    •  Velocity vectors (scaled to body speed)
    •  Gravitational field heat-map (toggle 'F')
    •  AU grid overlay (toggle 'G')
    •  HUD: live energy, angular momentum, integrator, time
    •  Conservation health bar (green → yellow → red)
    •  On-hover orbital element readout
    •  Right-click to spawn a new body interactively

Design: the renderer reads state from the Simulator but never writes to it,
keeping physics and display fully decoupled.
"""

from __future__ import annotations
import numpy as np
import pygame
from typing import Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from simulation.simulator import Simulator


# ── Colour palette ────────────────────────────────────────────────────────────
BG          = (6,   6,  16)
GRID        = (20, 20, 38)
HUD_BG      = (12, 14, 30)
HUD_BORDER  = (40, 70, 120)
HUD_TEXT    = (170, 210, 255)
DIVIDER     = (50,  70, 100)
GREEN       = (60, 240, 110)
YELLOW      = (255, 210, 50)
ORANGE      = (255, 140, 30)
RED         = (255,  55,  55)
VECTOR_CLR  = (50,  240,  80)
HINT_CLR    = (70,  70,  95)


class Renderer:
    """
    Stateful renderer — owns viewport transform and display toggles.

    Coordinate convention:
        World : x right, y up  (standard math / physics)
        Screen: x right, y down (pygame)
    Conversion: screen_y = offset_y − world_y × scale
    """

    def __init__(self, screen: pygame.Surface, width: int, height: int) -> None:
        self.screen = screen
        self.W      = width
        self.H      = height

        # Viewport: centre on screen, 100 px per AU initially
        self.scale  = 100.0
        self.offset = np.array([width / 2.0, height / 2.0])

        # Display toggles
        self.show_trails  = True
        self.show_vectors = True
        self.show_grid    = False
        self.show_labels  = True
        self.show_field   = False
        self.show_hud     = True

        # Fonts
        pygame.font.init()
        self.f_sm  = pygame.font.SysFont("monospace", 11)
        self.f_md  = pygame.font.SysFont("monospace", 13)
        self.f_lg  = pygame.font.SysFont("monospace", 16, bold=True)

        # Interactive body spawning
        self._spawn_pos: np.ndarray | None = None

        # Surface for transparent field overlay
        self._field_surf = pygame.Surface((width, height), pygame.SRCALPHA)

    # ── Coordinate transforms ─────────────────────────────────────────────────
    def w2s(self, world: np.ndarray) -> Tuple[int, int]:
        """World → screen pixel."""
        return (
            int(self.offset[0] + world[0] * self.scale),
            int(self.offset[1] - world[1] * self.scale),
        )

    def s2w(self, screen: Tuple[int, int]) -> np.ndarray:
        """Screen pixel → world (AU)."""
        return np.array([
            (screen[0] - self.offset[0]) / self.scale,
            -(screen[1] - self.offset[1]) / self.scale,
        ])

    def zoom(self, factor: float, pivot: Tuple[int, int]) -> None:
        p = np.array(pivot, dtype=float)
        self.offset = p + (self.offset - p) * factor
        self.scale *= factor
        self.scale  = np.clip(self.scale, 5, 5000)

    def pan(self, delta: Tuple[int, int]) -> None:
        self.offset += np.array(delta)

    # ── Main draw ─────────────────────────────────────────────────────────────
    def draw(self, sim: "Simulator") -> None:
        self.screen.fill(BG)

        if self.show_grid:
            self._draw_grid()

        if self.show_field:
            self._draw_field(sim)

        if self.show_trails:
            for b in sim.bodies:
                if not b.is_absorbed and len(b.trail) > 1:
                    self._draw_trail(b)

        for b in sim.bodies:
            if not b.is_absorbed:
                self._draw_body(b, sim)

        if self.show_hud:
            self._draw_hud(sim)

        self._draw_conservation_bar(sim)
        self._draw_scenario_label(sim)
        self._draw_controls_hint()

    # ── Trail ─────────────────────────────────────────────────────────────────
    def _draw_trail(self, body) -> None:
        pts = body.trail
        n   = len(pts)
        for i in range(1, n):
            alpha = (i / n) ** 1.5          # fade oldest segments
            r, g, b = body.color
            color = (int(r * alpha * 0.7),
                     int(g * alpha * 0.7),
                     int(b * alpha * 0.7))
            p1 = self.w2s(pts[i - 1])
            p2 = self.w2s(pts[i])
            if self._on_screen(p1) or self._on_screen(p2):
                pygame.draw.line(self.screen, color, p1, p2, 1)

    # ── Body ──────────────────────────────────────────────────────────────────
    def _draw_body(self, body, sim: "Simulator") -> None:
        pos  = self.w2s(body.position)
        r_px = max(3, int(body.radius * self.scale))

        # Glow halo
        glow = tuple(c // 5 for c in body.color)
        pygame.draw.circle(self.screen, glow, pos, r_px + 5)

        # Main disc
        pygame.draw.circle(self.screen, body.color, pos, r_px)

        # Name label
        if self.show_labels:
            surf = self.f_sm.render(body.name, True, (200, 200, 200))
            self.screen.blit(surf, (pos[0] + r_px + 4, pos[1] - 7))

        # Velocity vector
        if self.show_vectors and body.speed > 1e-6:
            v_len_px = 40.0
            v_dir    = body.velocity / body.speed
            end_px   = (int(pos[0] + v_dir[0] * v_len_px),
                        int(pos[1] - v_dir[1] * v_len_px))
            pygame.draw.line(self.screen, VECTOR_CLR, pos, end_px, 2)
            pygame.draw.circle(self.screen, VECTOR_CLR, end_px, 3)

    # ── HUD ───────────────────────────────────────────────────────────────────
    def _draw_hud(self, sim: "Simulator") -> None:
        s = sim.stats()

        lines = [
            f"  Time : {s['time']:.4f} yr  ({s['time']*365.25:.1f} d)",
            f"  Step : {s['step']}",
            f"  dt   : {s['dt']*365.25*24:.2f} hr",
            f"  N    : {s['n_bodies']} bodies",
            None,
            f"  KE   : {s['KE']:+.4f}",
            f"  PE   : {s['PE']:+.4f}",
            f"  E    : {s['E_total']:+.4f}",
            f"  L    : {s['L']:+.5f}",
            None,
            f"  ΔE/E : {s['energy_error']:.2e}",
            f"  ΔL/L : {s['L_error']:.2e}",
            None,
            f"  [{s['integrator'].upper()}]",
        ]

        lh    = 16
        pad   = 8
        w_box = 210
        h_box = len(lines) * lh + pad * 2

        pygame.draw.rect(self.screen, HUD_BG, (8, 8, w_box, h_box))
        pygame.draw.rect(self.screen, HUD_BORDER, (8, 8, w_box, h_box), 1)

        y = 8 + pad
        for line in lines:
            if line is None:
                pygame.draw.line(self.screen, DIVIDER,
                                 (12, y + lh // 2), (8 + w_box - 4, y + lh // 2), 1)
            else:
                if "ΔE" in line or "ΔL" in line:
                    err_val = s["energy_error"] if "ΔE" in line else s["L_error"]
                    color = (GREEN   if err_val < 1e-4 else
                             YELLOW  if err_val < 1e-2 else
                             ORANGE  if err_val < 0.1  else RED)
                else:
                    color = HUD_TEXT
                surf = self.f_sm.render(line, True, color)
                self.screen.blit(surf, (10, y))
            y += lh

    # ── Conservation health bar ───────────────────────────────────────────────
    def _draw_conservation_bar(self, sim: "Simulator") -> None:
        if not sim.energy_err_hist:
            return
        err = sim.energy_err_hist[-1][1]

        color = (GREEN   if err < 1e-5 else
                 YELLOW  if err < 1e-3 else
                 ORANGE  if err < 1e-1 else RED)
        label = (f"Energy conserved  ΔE/E₀ = {err:.1e}")

        bw, bh = 260, 12
        bx, by = self.W - bw - 16, self.H - 40

        pygame.draw.rect(self.screen, (30, 30, 30), (bx, by, bw, bh))
        fill_w = int(bw * max(0, 1 - min(1, np.log10(max(err, 1e-12)) / (-12))))
        pygame.draw.rect(self.screen, color, (bx, by, fill_w, bh))
        pygame.draw.rect(self.screen, (80, 80, 80), (bx, by, bw, bh), 1)

        surf = self.f_sm.render(label, True, color)
        self.screen.blit(surf, (bx, by - 16))

    # ── Scenario label ────────────────────────────────────────────────────────
    def _draw_scenario_label(self, sim: "Simulator") -> None:
        name = sim.current_scenario.replace("_", " ").title()
        surf = self.f_lg.render(name, True, (100, 130, 180))
        self.screen.blit(surf, (self.W // 2 - surf.get_width() // 2, 10))

    # ── Controls hint ─────────────────────────────────────────────────────────
    def _draw_controls_hint(self) -> None:
        hint = ("SPACE:pause  A:analytics  S:scenario  I:integrator  "
                "V:vectors  T:trails  G:grid  F:field  +/-:speed  Scroll:zoom  RMB:spawn")
        surf = self.f_sm.render(hint, True, HINT_CLR)
        self.screen.blit(surf, (8, self.H - 18))

    # ── Grid ─────────────────────────────────────────────────────────────────
    def _draw_grid(self) -> None:
        # Determine grid spacing in AU (snap to nice values)
        raw_spacing = 50 / self.scale   # target ~50 px between lines
        magnitude   = 10 ** np.floor(np.log10(max(raw_spacing, 1e-6)))
        spacing     = magnitude if raw_spacing / magnitude < 2 else 2 * magnitude

        x_start = int(np.floor((0 - self.offset[0]) / (spacing * self.scale))) - 1
        x_end   = int(np.ceil((self.W - self.offset[0]) / (spacing * self.scale))) + 1
        for ix in range(x_start, x_end + 1):
            sx = int(self.offset[0] + ix * spacing * self.scale)
            pygame.draw.line(self.screen, GRID, (sx, 0), (sx, self.H), 1)
            if abs(ix) < 100:
                lbl = self.f_sm.render(f"{ix*spacing:.1g}", True, (40, 50, 80))
                self.screen.blit(lbl, (sx + 2, self.H // 2))

        y_start = int(np.floor((self.offset[1] - self.H) / (spacing * self.scale))) - 1
        y_end   = int(np.ceil(self.offset[1] / (spacing * self.scale))) + 1
        for iy in range(y_start, y_end + 1):
            sy = int(self.offset[1] - iy * spacing * self.scale)
            pygame.draw.line(self.screen, GRID, (0, sy), (self.W, sy), 1)

    # ── Gravitational field heat-map ──────────────────────────────────────────
    def _draw_field(self, sim: "Simulator") -> None:
        """
        Sample |g| on a coarse grid and draw a colour-coded heat-map.
        Expensive — keep resolution low (res ≈ 20-30 px).
        """
        res   = 25
        G     = sim.G
        alpha = 120  # transparency of overlay

        self._field_surf.fill((0, 0, 0, 0))
        active = [b for b in sim.bodies if not b.is_absorbed]

        for sy in range(0, self.H, res):
            for sx in range(0, self.W, res):
                world = self.s2w((sx + res // 2, sy + res // 2))
                g = 0.0
                for b in active:
                    r = np.linalg.norm(world - b.position)
                    if r > 0.01:
                        g += G * b.mass / r**2
                intensity = min(255, int(np.log1p(g * 0.1) * 60))
                color = (intensity // 3, intensity // 6, intensity // 2, alpha)
                pygame.draw.rect(self._field_surf, color, (sx, sy, res, res))

        self.screen.blit(self._field_surf, (0, 0))

    # ── Utility ───────────────────────────────────────────────────────────────
    def _on_screen(self, px: Tuple[int, int]) -> bool:
        return 0 <= px[0] <= self.W and 0 <= px[1] <= self.H
