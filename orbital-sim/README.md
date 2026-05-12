# Orbital Mechanics & Physics Simulation System

> A research-grade N-body gravitational simulator with real-time visualization,
> multiple numerical integration methods, conservation law monitoring, and
> scientific analysis tools.

---

## Overview

This project simulates the gravitational dynamics of N interacting bodies
from first principles. It is built entirely in Python using NumPy for
physics computation, Pygame for real-time rendering, and Matplotlib for
scientific analysis.

The simulator goes beyond basic visualization: it tracks energy conservation,
verifies Kepler's laws, detects orbital chaos via Lyapunov exponents, and
lets users switch between three numerical integrators mid-simulation to
observe their physical consequences in real time.

---

## Features

### Physics Engine
- **N-body gravitational simulation** — O(n²) pairwise force computation with Plummer softening
- **Three numerical integrators** — Euler (1st order), Velocity Verlet (2nd order symplectic), Runge-Kutta 4 (4th order)
- **Adaptive timestep** — automatically reduces dt during close encounters to prevent blow-up
- **Collision detection and resolution** — inelastic merger (mass/momentum conserved) and elastic bounce (impulse mechanics)
- **Conservation law monitoring** — tracks total energy E, angular momentum L, and linear momentum p every N steps
- **Keplerian orbital element extraction** — semi-major axis a, eccentricity e, period T, escape velocity
- **Lyapunov exponent estimation** — quantifies chaos in multi-body systems

### Simulation Scenarios

| Scenario | Physics Demonstrated |
|---|---|
| `solar_system` | Realistic inner solar system (Mercury–Jupiter) with actual eccentricities |
| `binary_star` | Equal-mass binary orbit + circumbinary planet; Roche lobe physics |
| `figure_eight` | Chenciner–Montgomery choreographic 3-body solution (1 of ~3000 known stable periodic orbits) |
| `slingshot` | Gravity-assist manoeuvre — probe gains kinetic energy during Jupiter flyby |
| `galaxy_collision` | Two mini-galaxies on collision course; tidal disruption and star capture |
| `three_body_chaos` | Random 3-body initial conditions; Lyapunov exponent > 0 |
| `lagrange_points` | Sun-Earth L1–L5; stability of L4/L5 vs. L1/L2/L3 demonstrated |

### Visualization
- Zoomable, pannable real-time Pygame window
- Colour-fading body trails
- Scaled velocity vectors
- Gravitational field heat-map (toggle `F`)
- Live HUD showing KE, PE, E, L, integrator, time, and relative energy error
- Conservation health bar (green → yellow → red)

### Scientific Analysis (Matplotlib Dashboard)
1. **Energy components** — KE, PE, E_total vs. time
2. **Relative energy error** |ΔE/E₀| on log scale — integrator quality indicator
3. **Angular momentum** conservation
4. **Orbital paths** — x–y plane trajectories
5. **Kepler's 3rd Law** verification — measured (a, T) points vs. theoretical T = a^(3/2)
6. **Speed history** per body

---

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/orbital-mechanics-simulator.git
cd orbital-mechanics-simulator
pip install -r requirements.txt
```

**Requirements:** Python 3.9+

```
numpy>=1.24.0
matplotlib>=3.7.0
pygame>=2.4.0
scipy>=1.10.0
```

---

## Usage

### Interactive Simulation (Pygame window)

```bash
# Default: solar system, RK4 integrator
python main.py

# Specify scenario and integrator
python main.py --scenario figure_eight --integrator verlet

# Adjust timestep (in years; default 0.001 yr ≈ 8.76 hours)
python main.py --scenario three_body_chaos --dt 0.0005

# Full options
python main.py --help
```

### Headless / Analysis Mode (no display required)

```bash
# Run simulation and generate analytics plots
python demo_headless.py --scenario solar_system --steps 10000

# Compare all three integrators side by side
python demo_headless.py --scenario solar_system --compare-integrators
```

---

## Keyboard Controls

| Key | Action |
|---|---|
| `SPACE` | Pause / Resume |
| `A` | Open Matplotlib analytics dashboard |
| `S` | Cycle to next scenario |
| `I` | Cycle integrator (Euler → Verlet → RK4) |
| `R` | Reset current scenario |
| `+` / `-` | Double / halve simulation speed |
| `V` | Toggle velocity vectors |
| `T` | Toggle body trails |
| `G` | Toggle AU grid |
| `F` | Toggle gravitational field heat-map |
| `L` | Estimate Lyapunov exponent (prints to terminal) |
| `E` | Export conservation data to CSV |
| `Scroll` | Zoom viewport |
| `Left-drag` | Pan viewport |
| `Right-click` | Spawn new body at cursor |
| `ESC` | Quit |

---

## Physics & Mathematics

### Units

All internal computation uses the **AU / M_sun / year** unit system:

| Quantity | Unit | SI equivalent |
|---|---|---|
| Distance | AU (astronomical unit) | 1.496 × 10¹¹ m |
| Mass | M_sun (solar mass) | 1.989 × 10³⁰ kg |
| Time | year | 3.156 × 10⁷ s |
| G | 4π² AU³ M_sun⁻¹ yr⁻² | 6.674 × 10⁻¹¹ m³ kg⁻¹ s⁻² |

G = 4π² is exact in these units — it falls directly out of Kepler's third law applied to Earth's orbit (a = 1 AU, T = 1 yr, M = 1 M_sun).

### Gravitational Force (Newton's Law of Gravitation)

```
F = G m₁ m₂ / r²   (scalar magnitude)

F⃗ = G m₁ m₂ / (r² + ε²) · r̂   (with Plummer softening ε)
```

The softening parameter ε prevents numerical singularities when two bodies
pass extremely close together. It is set to ε = 10⁻³ AU by default.

### Numerical Integrators

#### Euler (1st order)
```
x(t + dt) = x(t) + v(t) dt
v(t + dt) = v(t) + a(t) dt
```
Simple, cheap, but energy grows linearly with time. Included for comparison only.

#### Velocity Verlet (2nd order, symplectic)
```
x(t + dt) = x(t) + v(t) dt + ½ a(t) dt²
v(t + dt) = v(t) + ½ [a(t) + a(t + dt)] dt
```
Symplectic integrators preserve the phase-space volume of the Hamiltonian
system (Liouville's theorem). Energy error oscillates but does not drift
secularly — essential for multi-orbit simulations. This is the integrator
used in most molecular dynamics software.

#### Runge-Kutta 4 (4th order, non-symplectic)
```
k₁ = f(t,       y)
k₂ = f(t + h/2, y + h/2 · k₁)
k₃ = f(t + h/2, y + h/2 · k₂)
k₄ = f(t + h,   y + h   · k₃)

y(t + h) = y(t) + h/6 (k₁ + 2k₂ + 2k₃ + k₄)
```
4× more accurate per step than Verlet. Better for short precision-critical
manoeuvres (rocket burns, slingshot). Accumulates slow energy drift over
many orbits due to non-symplectic nature.

### Conservation Laws

**Total mechanical energy** — should be constant in a closed system:
```
E = KE + PE
KE = Σ ½ mᵢ vᵢ²
PE = Σᵢ<ⱼ −G mᵢ mⱼ / rᵢⱼ
```

**Angular momentum** (z-component in 2D) — conserved when no external torques:
```
L = Σ mᵢ (rᵢ × vᵢ)_z = Σ mᵢ (xᵢ vyᵢ − yᵢ vxᵢ)
```

**Linear momentum** — conserved in a closed system:
```
p⃗ = Σ mᵢ v⃗ᵢ
```

### Keplerian Orbital Elements

For a body orbiting a central mass μ = G(m₁ + m₂):

**Vis-viva equation** (specific orbital energy):
```
ε = ½v² − μ/r
```

**Semi-major axis**:
```
a = −μ / (2ε)
```

**Eccentricity** (from eccentricity vector e⃗):
```
e⃗ = (v⃗ × h⃗) / μ − r̂
e = |e⃗|

e = 0       →  circular
0 < e < 1   →  elliptical
e = 1       →  parabolic (escape)
e > 1       →  hyperbolic
```

**Kepler's Third Law**:
```
T² = 4π²a³ / μ     →     T = a^(3/2)  when M_central = 1 M_sun
```

**Escape velocity** at distance r:
```
v_esc = √(2μ / r)
```

### Lyapunov Exponent (Chaos Detection)

The maximum Lyapunov exponent λ measures the rate of divergence of
nearby trajectories in phase space:

```
λ = lim_{t→∞} (1/t) ln(|δ(t)| / |δ(0)|)
```

**Method:** Clone the simulator, apply a tiny phase-space perturbation δ₀,
evolve both systems, and accumulate the logarithmic growth rate. Renormalise
after each step to prevent overflow.

```
λ > 0   →  chaotic  (exponential divergence, sensitive to initial conditions)
λ ≈ 0   →  marginal
λ < 0   →  stable attractor
```

The three-body problem is generically chaotic (Poincaré, 1890). This was the
first mathematical proof that deterministic systems can be unpredictable.

---

## Project Structure

```
orbital-mechanics-simulator/
├── main.py                      # Entry point, event loop, CLI
├── demo_headless.py             # Headless runner + integrator comparison
├── requirements.txt
│
├── core/                        # Pure physics — no rendering
│   ├── body.py                  # CelestialBody dataclass
│   ├── physics.py               # Forces, energy, orbital elements, Lyapunov
│   └── integrators.py           # Euler, Velocity Verlet, RK4
│
├── simulation/
│   ├── simulator.py             # Simulation engine, adaptive dt, history
│   ├── scenarios.py             # 7 preset scenarios
│   └── collision.py             # Collision detection and resolution
│
├── visualization/
│   ├── renderer.py              # Pygame real-time renderer
│   └── analytics.py             # Matplotlib scientific dashboard
│
└── docs/
    └── physics_explanation.md   # Extended physics derivations
```

---

## Integrator Comparison

Running `python demo_headless.py --compare-integrators` produces this chart
showing the relative energy error |ΔE/E₀| over time for each integrator
on the same scenario.

Key observations:
- **Euler**: energy grows monotonically — orbit spirals outward
- **Verlet**: energy oscillates around E₀ but never drifts — stable long-term
- **RK4**: lower error initially, but slow secular drift accumulates

This directly demonstrates why symplectic integrators are preferred in
computational astrophysics for multi-orbit simulations.

---

## Notable Scenarios in Detail

### Figure-Eight Three-Body (Chenciner–Montgomery, 2000)

One of only ~3000 known stable periodic solutions to the three-body problem.
Three equal-mass bodies chase each other along a figure-8 shaped orbit.
Discovered numerically by Cris Moore (1993) and proved to exist by Alain
Chenciner and Richard Montgomery (2000).

Initial conditions (G = 1, m = 1 units):
```
Body A: pos = ( 0.97000436, −0.24308753)   vel = (0.93240737/2,  0.86473146/2)
Body B: pos = (−0.97000436,  0.24308753)   vel = (0.93240737/2,  0.86473146/2)
Body C: pos = (0, 0)                        vel = (−0.93240737,  −0.86473146)
```

### Lagrange Points

The Lagrange points are the five positions where a small body can remain
stationary relative to two large bodies. For the Sun-Earth system:

- **L1, L2, L3** — unstable saddle points (used by SOHO, JWST, Planck)
- **L4, L5** — stable if m_small/m_large < 1/25 (√27 criterion), used by Trojan asteroids

Stability condition: `m_secondary / m_primary < 0.0385`
For Sun-Earth: `3×10⁻⁶ ≪ 0.0385` → L4 and L5 are stable.

---

## Future Improvements

- [ ] Barnes-Hut tree algorithm to reduce force computation from O(n²) to O(n log n)
- [ ] 3D simulation with full orbital inclination (i, Ω, ω elements)
- [ ] Leapfrog / Yoshida 4th-order symplectic integrator
- [ ] General relativistic precession (post-Newtonian correction)
- [ ] Poincaré section plots for chaos analysis
- [ ] GPU acceleration via CuPy or CUDA
- [ ] Real solar system ephemeris data (JPL Horizons API)
- [ ] Rocket burn simulation (impulsive ΔV manoeuvres)

---

## References

1. Murray & Dermott — *Solar System Dynamics* (Cambridge, 1999)
2. Chenciner & Montgomery — *A remarkable periodic solution of the three-body problem* (Annals of Mathematics, 2000)
3. Hairer, Lubich & Wanner — *Geometric Numerical Integration* (Springer, 2006)
4. Poincaré — *Les méthodes nouvelles de la mécanique céleste* (1892)
5. Binney & Tremaine — *Galactic Dynamics* (Princeton, 2008)

---

## License

MIT License — see `LICENSE` for details.
