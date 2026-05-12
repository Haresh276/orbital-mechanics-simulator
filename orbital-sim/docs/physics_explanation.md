# Physics Explanation & Derivations

Extended derivations for all physics implemented in the simulator.

---

## 1. Newton's Law of Universal Gravitation

Every pair of masses attracts each other with a force proportional to
the product of their masses and inversely proportional to the square of
their separation:

```
F = G m₁ m₂ / r²
```

In vector form, the force on body i due to body j:

```
F⃗ᵢⱼ = G mᵢ mⱼ (r⃗ⱼ − r⃗ᵢ) / |r⃗ⱼ − r⃗ᵢ|³
```

The denominator is r³ (not r²) because we divide by r once more to
normalise the direction vector.

### Plummer Softening

To prevent the force from diverging when rᵢⱼ → 0, we add a softening
length ε (Plummer 1911):

```
F⃗ᵢⱼ = G mᵢ mⱼ (r⃗ⱼ − r⃗ᵢ) / (|r⃗ⱼ − r⃗ᵢ|² + ε²)^(3/2)
```

This corresponds to replacing point masses with extended Plummer spheres
of density  ρ(r) ∝ (r² + ε²)^(−5/2).

For ε = 0: exact Newtonian gravity.
For ε > 0: force is bounded at r = 0 with maximum F_max = G m₁ m₂ / ε².

Default in this simulator: ε = 10⁻³ AU ≈ 150 000 km.

---

## 2. The N-Body Problem

For N bodies, the equations of motion form a coupled system of 4N
ordinary differential equations (in 2D):

```
d²r⃗ᵢ/dt² = Σⱼ≠ᵢ  G mⱼ (r⃗ⱼ − r⃗ᵢ) / |r⃗ⱼ − r⃗ᵢ|³     i = 1 … N
```

This is rewritten as 2N first-order ODEs by introducing velocity:

```
dr⃗ᵢ/dt = v⃗ᵢ
dv⃗ᵢ/dt = a⃗ᵢ = Σⱼ≠ᵢ  G mⱼ r⃗ᵢⱼ / rᵢⱼ³
```

The state vector y = (r⃗₁, v⃗₁, r⃗₂, v⃗₂, …) has dimension 4N.
We integrate ẏ = f(y) numerically.

**Why N-body is hard:** For N ≥ 3 there is no general closed-form
solution (Bruns, 1887; Poincaré, 1892). The system is generically
chaotic for N ≥ 3 — small perturbations grow exponentially.

---

## 3. Numerical Integration

### 3.1 Euler Method (1st order)

Truncate the Taylor expansion after the first term:

```
r(t + h) ≈ r(t) + h ṙ(t) = r(t) + h v(t)
v(t + h) ≈ v(t) + h v̇(t) = v(t) + h a(t)
```

Local truncation error: O(h²)
Global error after T/h steps: O(h)

Energy analysis: because the position and velocity are evaluated at
different times (position uses old velocity, then velocity is updated),
energy is systematically injected. The orbit spirals outward indefinitely.

### 3.2 Velocity Verlet (2nd order, symplectic)

Derived by expanding r to 2nd order and using the average of old/new
accelerations for the velocity update:

```
r(t + h) = r(t) + h v(t) + h²/2 a(t)       [uses only old acceleration]
v(t + h) = v(t) + h/2 [a(t) + a(t + h)]    [average of old and new]
```

This requires two force evaluations per step.

**Symplectic property:** A numerical integrator is symplectic if it
preserves the 2-form ω = Σ dpᵢ ∧ dqᵢ of the phase space. Symplectic
integrators conserve a modified Hamiltonian H̃ = H + O(hⁿ) exactly,
which prevents secular energy drift. For Verlet, n = 2.

Practical consequence: energy error is bounded and oscillates, but never
grows. Suitable for simulations lasting millions of orbits.

### 3.3 Runge-Kutta 4 (4th order, non-symplectic)

Sample the derivative at four points within each interval and combine
them in a weighted average:

```
k₁ = f(t,       y)
k₂ = f(t + h/2, y + h k₁/2)
k₃ = f(t + h/2, y + h k₂/2)
k₄ = f(t + h,   y + h k₃)

y(t + h) = y(t) + h/6 (k₁ + 2k₂ + 2k₃ + k₄)
```

Local truncation error: O(h⁵)
Global error: O(h⁴)

RK4 is 4× more expensive per step than Euler (4 force evaluations vs 1)
but is orders of magnitude more accurate. For the same computational
budget, use Verlet for long runs, RK4 for short precision-critical ones.

### 3.4 Adaptive Timestep

When two bodies approach closely, the relevant timescale becomes the
flyby time τ ~ r/v rather than the orbital period. Fixed-step integrators
overshoot unless dt is very small.

This simulator reduces dt proportionally when the closest pair distance
d drops below a threshold d_thresh:

```
dt_eff = dt_base × max(d / d_thresh, 0.01)    if d < d_thresh
dt_eff = dt_base                                otherwise
```

d_thresh = 0.2 AU in the default configuration.

---

## 4. Conservation Laws

### 4.1 Energy

The total mechanical energy of a conservative N-body system:

```
E = KE + PE

KE = Σᵢ ½ mᵢ |v⃗ᵢ|²

PE = Σᵢ<ⱼ −G mᵢ mⱼ / rᵢⱼ
```

PE is negative (gravity is attractive). A bound system has E < 0.
An unbound (escaping) system has E ≥ 0.

The relative energy error is the primary integrator quality metric:
```
ΔE/E₀ = (E(t) − E₀) / |E₀|
```

For RK4 at dt = 0.001 yr on the solar system: ΔE/E₀ ~ 10⁻⁶ after 100 orbits.
For Verlet at the same dt: ΔE/E₀ oscillates around zero at ~10⁻⁵.
For Euler at the same dt: ΔE/E₀ grows to ~10⁻² after 10 orbits.

### 4.2 Angular Momentum

In 2D the angular momentum is a scalar (the z-component of the 3D vector):

```
L = Σᵢ mᵢ (r⃗ᵢ × v⃗ᵢ)_z = Σᵢ mᵢ (xᵢ vyᵢ − yᵢ vxᵢ)
```

L is conserved when no external torques act. Collisions conserve L
(internal forces only); mergers do too (impulse approximation).

### 4.3 Linear Momentum

```
p⃗ = Σᵢ mᵢ v⃗ᵢ
```

In a closed system p⃗ is constant. The centre-of-mass moves at constant
velocity v⃗_cm = p⃗ / M_total. Setting up initial conditions with p⃗ = 0
(zero-momentum frame) prevents the entire simulation from drifting off screen.

---

## 5. Keplerian Orbital Mechanics

### 5.1 Two-Body Problem (exact solution)

Two gravitating bodies reduce to a one-body problem in the centre-of-mass frame.
The reduced mass μ = m₁m₂/(m₁+m₂) orbits a fixed centre with gravitational
parameter GM = G(m₁+m₂).

The orbit is a conic section with semi-latus rectum p = h²/(GM):

```
r(θ) = p / (1 + e cos θ)
```

where h = |r⃗ × v⃗| is the specific angular momentum and e is eccentricity.

### 5.2 Vis-Viva Equation

The specific orbital energy (per unit reduced mass):

```
ε = v²/2 − GM/r = −GM/(2a)
```

The second equality holds for any point on an elliptic orbit. This gives
the semi-major axis directly from position and velocity:

```
a = −GM / (2ε) = GM r / (2GM − v²r)
```

### 5.3 Eccentricity Vector

The eccentricity vector points from the focus toward periapsis:

```
e⃗ = (v⃗ × h⃗) / GM − r̂
```

Its magnitude |e⃗| = e is the orbital eccentricity. This is a conserved
vector (Laplace-Runge-Lenz vector) in the two-body problem.

### 5.4 Kepler's Third Law

```
T² = 4π² a³ / GM
```

In AU/M_sun/yr units (GM = 4π² for M_sun central body):
```
T² = a³    →    T = a^(3/2)
```

Earth: a = 1 AU  →  T = 1 year  ✓
Jupiter: a = 5.203 AU  →  T = 5.203^(3/2) = 11.87 yr  (actual: 11.86 yr)  ✓

This law is verified numerically in the analytics dashboard.

### 5.5 Orbital Velocity Formulas

For a circular orbit of radius r:
```
v_circ = √(GM/r)
```

At periapsis of an ellipse (distance r_p = a(1−e)):
```
v_peri = √(GM/a · (1+e)/(1−e))
```

Escape velocity at distance r:
```
v_esc = √(2GM/r) = √2 · v_circ
```

---

## 6. Gravitational Slingshot (Gravity Assist)

In the reference frame of planet P moving at velocity V⃗:
- The probe arrives with relative velocity u⃗_in = v⃗_probe − V⃗
- Gravity scatters it to u⃗_out with |u⃗_out| = |u⃗_in| (elastic scattering in planet frame)
- Back in the Sun frame: v⃗_probe_out = u⃗_out + V⃗

Energy change in Sun frame:
```
ΔKE = m/2 (|v⃗_out|² − |v⃗_in|²)
    = m V⃗ · (u⃗_out − u⃗_in)
```

Maximum energy gain when u⃗_out is aligned with V⃗:
```
ΔKE_max = m V (|u⃗_in| + |u⃗_in|) = 2m V |u⃗_in|
```

This is how Voyager 1 reached 17 km/s relative to the Sun using Jupiter,
Saturn, Uranus, and Neptune flybys — far more than any rocket could provide.

---

## 7. Collision Physics

### 7.1 Perfectly Inelastic Merger

Momentum is conserved; kinetic energy is not:

```
M V⃗_cm = m₁ v⃗₁ + m₂ v⃗₂

V⃗_cm = (m₁ v⃗₁ + m₂ v⃗₂) / (m₁ + m₂)
```

Energy lost to heat and light:
```
ΔKE = ½ μ_reduced |v⃗₁ − v⃗₂|²    where μ_reduced = m₁m₂/(m₁+m₂)
```

Volume is conserved (incompressible fluid approximation):
```
R_new = (R₁³ + R₂³)^(1/3)
```

### 7.2 Partially Elastic Collision (Impulse Method)

The collision normal is n̂ = (r⃗₂ − r⃗₁)/|r⃗₂ − r⃗₁|.
Only the velocity component along n̂ changes; tangential components are unaffected.

Impulse magnitude with coefficient of restitution e ∈ [0, 1]:
```
J = (1 + e) (v⃗_rel · n̂) / (1/m₁ + 1/m₂)

v⃗₁' = v⃗₁ − (J/m₁) n̂
v⃗₂' = v⃗₂ + (J/m₂) n̂
```

e = 1: perfectly elastic (KE conserved)
e = 0: perfectly inelastic (same result as merger)

---

## 8. Lagrange Points

For two bodies m₁ >> m₂ in circular orbit, there are five equilibrium
points in the co-rotating frame where the effective potential
(gravity + centrifugal) has zero gradient.

Effective potential:
```
Φ_eff = −G m₁/r₁ − G m₂/r₂ − ½ ω² (x² + y²)
```

**L1** (between m₁ and m₂): unstable, distance from m₂:
```
d_L1 ≈ a (m₂ / 3m₁)^(1/3)
```

**L2** (beyond m₂): unstable, same distance d_L1 from m₂

**L3** (opposite side of m₁): unstable

**L4, L5** (±60° from m₂ on its orbit): stable when:
```
(m₁ − m₂) / (m₁ + m₂) > √(23/27) ≈ 0.9615
i.e.  m₂/m₁ < 0.0385
```

For Sun-Earth: m_Earth/m_Sun ≈ 3×10⁻⁶ ≪ 0.0385 → L4, L5 are stable.
This is why Jupiter has 12000+ Trojan asteroids trapped at its L4 and L5 points.

---

## 9. Chaos and the Lyapunov Exponent

The three-body problem is chaotic in the sense of Poincaré: generically,
nearby trajectories diverge exponentially:

```
|δ(t)| ~ |δ(0)| e^(λt)
```

The maximum Lyapunov exponent λ characterises the rate:

```
λ = lim_{t→∞}  lim_{|δ₀|→0}  (1/t) ln(|δ(t)| / |δ₀|)
```

**Practical computation** (Benettin et al., 1980):
1. Evolve reference trajectory y(t)
2. Evolve nearby trajectory y(t) + δ(t), initially |δ| = δ₀ = 10⁻⁸
3. After each step: accumulate ln(|δ|/δ₀), then rescale |δ| back to δ₀
4. Average: λ ≈ (1/T) Σ ln(|δᵢ|/δ₀)

**Interpretation:**
- λ > 0 yr⁻¹: chaotic (typical for 3-body random ICs: λ ~ 1–10 yr⁻¹)
- λ ≈ 0: marginal (figure-eight solution: λ → 0 in the limit)
- λ < 0: stable (2-body Kepler orbit: λ = 0 exactly)

The figure-eight solution has a very small (possibly zero) Lyapunov
exponent, reflecting its exceptional stability as a periodic orbit.

---

## 10. Gravitational Field Visualisation

The magnitude of the gravitational acceleration field:

```
|g⃗(r⃗)| = |Σᵢ G mᵢ (r⃗ᵢ − r⃗) / |r⃗ᵢ − r⃗|³|
```

The simulator samples this on a coarse grid and renders it as a heat-map
with colour intensity ∝ log(1 + |g⃗|). Logarithmic scaling compresses
the large dynamic range (field varies by 6+ orders of magnitude from
far field to near a massive body).
