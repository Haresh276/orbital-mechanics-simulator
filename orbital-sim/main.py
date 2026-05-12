#!/usr/bin/env python3
"""
main.py — Orbital Mechanics & Physics Simulation System
========================================================

Entry point. Parses CLI args, initialises Pygame, and runs the main loop.

Usage:
    python main.py
    python main.py --scenario binary_star --integrator verlet
    python main.py --scenario figure_eight --dt 0.0005
    python main.py --scenario three_body_chaos --integrator euler

Keyboard controls (full list printed at startup):
    SPACE        Pause / Resume
    A            Open Matplotlib analytics dashboard
    S            Cycle to next scenario
    I            Cycle integrator  (Euler → Verlet → RK4)
    + / -        Double / halve simulation speed
    V            Toggle velocity vectors
    T            Toggle body trails
    G            Toggle AU grid
    F            Toggle gravitational field heat-map  (slow)
    L            Estimate Lyapunov exponent (prints to terminal)
    E            Export conservation data to CSV
    R            Reset current scenario
    Scroll       Zoom viewport
    Left-drag    Pan viewport
    Right-click  Spawn a new body at cursor position
    ESC          Quit
"""

import sys
import argparse
import numpy as np
import pygame

from simulation.simulator import Simulator
from simulation.scenarios import ScenarioManager
from visualization.renderer  import Renderer
from visualization.analytics import AnalyticsEngine


# ── CLI ───────────────────────────────────────────────────────────────────────
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="N-Body Orbital Mechanics Simulator",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--scenario",
        choices=ScenarioManager.CATALOGUE,
        default="solar_system",
        metavar="NAME",
        help=f"Initial scenario. Choices: {', '.join(ScenarioManager.CATALOGUE)}",
    )
    p.add_argument(
        "--integrator", choices=["euler", "verlet", "rk4"], default="rk4",
        help="Numerical integration method.",
    )
    p.add_argument(
        "--dt", type=float, default=0.001,
        help="Base timestep in years (0.001 yr ≈ 8.76 hours).",
    )
    p.add_argument(
        "--width",  type=int, default=1400, help="Window width  (px).",
    )
    p.add_argument(
        "--height", type=int, default=900,  help="Window height (px).",
    )
    p.add_argument(
        "--speed", type=int, default=10,
        help="Simulation steps rendered per frame.",
    )
    return p


# ── Startup banner ────────────────────────────────────────────────────────────
def print_banner(args, n_bodies: int) -> None:
    w = 62
    print("\n" + "═" * w)
    print("  ORBITAL MECHANICS & PHYSICS SIMULATION SYSTEM")
    print("  Research-grade N-body gravitational simulator")
    print("═" * w)
    print(f"  Scenario   : {args.scenario}")
    print(f"  Integrator : {args.integrator.upper()}")
    print(f"  Timestep   : {args.dt} yr  ({args.dt * 365.25 * 24:.2f} hours)")
    print(f"  Bodies     : {n_bodies}")
    print(f"  G          : 4π² = {4*np.pi**2:.6f}  (AU³ M☉⁻¹ yr⁻²)")
    print("═" * w)
    print()
    print("  Controls:")
    print("  ─────────────────────────────────────────")
    print("  SPACE   pause / resume")
    print("  A       analytics dashboard (Matplotlib)")
    print("  S       next scenario")
    print("  I       cycle integrator")
    print("  R       reset current scenario")
    print("  +/-     faster / slower simulation")
    print("  V/T/G   toggle vectors / trails / grid")
    print("  F       gravitational field heat-map")
    print("  L       estimate Lyapunov exponent")
    print("  E       export CSV")
    print("  Scroll  zoom   |   Drag  pan")
    print("  RMB     spawn body at cursor")
    print("  ESC     quit")
    print()


# ── Main loop ─────────────────────────────────────────────────────────────────
def main() -> None:
    args = build_parser().parse_args()

    pygame.init()
    screen = pygame.display.set_mode((args.width, args.height))
    pygame.display.set_caption(
        "Orbital Mechanics Simulator  —  N-Body Physics Engine"
    )

    scenario_mgr = ScenarioManager()
    sim          = Simulator(integrator=args.integrator, dt=args.dt)
    renderer     = Renderer(screen, args.width, args.height)
    analytics    = AnalyticsEngine()

    bodies = scenario_mgr.load(args.scenario)
    sim.load_bodies(bodies)
    sim.current_scenario = args.scenario

    print_banner(args, len(bodies))

    clock           = pygame.time.Clock()
    steps_per_frame = args.speed
    paused          = False
    running         = True

    # Track left-mouse drag for panning
    dragging = False
    last_mouse = (0, 0)

    while running:
        clock.tick(60)

        # ── Event handling ────────────────────────────────────────────────────
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:
                key = event.key

                if key == pygame.K_ESCAPE:
                    running = False

                elif key == pygame.K_SPACE:
                    paused = not paused
                    print(f"  {'⏸  Paused' if paused else '▶  Resumed'}")

                elif key == pygame.K_a:
                    print("  Opening analytics dashboard …")
                    analytics.show(sim)

                elif key == pygame.K_s:
                    nxt = scenario_mgr.next()
                    bodies = scenario_mgr.load(nxt)
                    sim.load_bodies(bodies)
                    sim.current_scenario = nxt
                    print(f"  Scenario → {nxt}")

                elif key == pygame.K_r:
                    bodies = scenario_mgr.load(sim.current_scenario)
                    sim.load_bodies(bodies)
                    print(f"  Reset: {sim.current_scenario}")

                elif key == pygame.K_i:
                    sim.cycle_integrator()
                    print(f"  Integrator → {sim.integrator_name.upper()}")

                elif key in (pygame.K_EQUALS, pygame.K_PLUS):
                    steps_per_frame = min(steps_per_frame * 2, 512)
                    print(f"  Speed → {steps_per_frame}× steps/frame")

                elif key == pygame.K_MINUS:
                    steps_per_frame = max(steps_per_frame // 2, 1)
                    print(f"  Speed → {steps_per_frame}× steps/frame")

                elif key == pygame.K_v:
                    renderer.show_vectors = not renderer.show_vectors

                elif key == pygame.K_t:
                    renderer.show_trails = not renderer.show_trails

                elif key == pygame.K_g:
                    renderer.show_grid = not renderer.show_grid

                elif key == pygame.K_f:
                    renderer.show_field = not renderer.show_field
                    print("  Field heat-map:", "ON" if renderer.show_field else "OFF")

                elif key == pygame.K_e:
                    sim.export_csv()

                elif key == pygame.K_l:
                    print("  Computing Lyapunov exponent …  (2000 steps)")
                    from core.physics import lyapunov_exponent
                    lam = lyapunov_exponent(sim, steps=2000)
                    status = "CHAOTIC ⚠" if lam > 0.1 else ("marginal" if lam > 0 else "stable")
                    print(f"  λ_max ≈ {lam:.4f} yr⁻¹   [{status}]")

            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:
                    dragging   = True
                    last_mouse = event.pos
                elif event.button == 3:   # right-click → spawn
                    world_pos = renderer.s2w(event.pos)
                    body      = sim.add_body_at(world_pos)
                    print(f"  Spawned {body.name} at ({world_pos[0]:.2f}, {world_pos[1]:.2f}) AU")
                elif event.button == 4:   # scroll up = zoom in
                    renderer.zoom(1.12, event.pos)
                elif event.button == 5:   # scroll down = zoom out
                    renderer.zoom(0.89, event.pos)

            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 1:
                    dragging = False

            elif event.type == pygame.MOUSEMOTION:
                if dragging:
                    dx = event.pos[0] - last_mouse[0]
                    dy = event.pos[1] - last_mouse[1]
                    renderer.pan((dx, dy))
                    last_mouse = event.pos

        # ── Physics update ────────────────────────────────────────────────────
        if not paused:
            for _ in range(steps_per_frame):
                sim.step()

        # ── Render ────────────────────────────────────────────────────────────
        renderer.draw(sim)
        pygame.display.flip()

    # ── Cleanup ───────────────────────────────────────────────────────────────
    pygame.quit()
    print("\n  Simulation ended.  Goodbye.")
    sys.exit(0)


if __name__ == "__main__":
    main()
