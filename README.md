# 1D Drift-Diffusion p-n Junction Simulator

A from-scratch Python solver for the standard semiconductor device model (the
van Roosbroeck drift-diffusion equations) applied to a silicon p-n junction. It
computes band diagrams, I-V and C-V curves, and constant-current Vf(T), and it
is validated against textbook analytic results. It can also be checked against
measured capacitance-voltage data.

It is the simulation companion to my Silicon Bandgap Measurement project
(Arduino + Python). That
experiment measures a real junction. This code models what happens inside one.

![band diagram](figures/1_band_diagram_profiles.png)

## Physics

Steady state, 1D, silicon at temperature T:

| Equation | Form |
|---|---|
| Poisson | d/dx(ε dψ/dx) = −q(p − n + N_D − N_A) |
| Electron continuity | dJ_n/dx = qR |
| Hole continuity | dJ_p/dx = −qR |
| Currents | J_n = qμ_n nE + qD_n dn/dx,  J_p = qμ_p pE − qD_p dp/dx |
| Recombination | Shockley-Read-Hall, mid-gap trap: R = (np − n_i²) / (τ_p(n+n_i) + τ_n(p+n_i)) |

Material models (`pnsim/materials.py`):
- Varshni bandgap Eg(T)
- n_i(T) ∝ T^1.5 exp(−Eg/2kT), anchored at n_i(300 K) = 1.0×10¹⁰ cm⁻³
- Caughey-Thomas doping-dependent mobility with power-law T scaling
- Einstein relation D = μkT/q

## Numerical method

- **Box (finite-volume) discretisation** on a non-uniform mesh. A sinh-graded
  mesh puts nodes near the junction (~1 nm spacing) and spaces them out
  towards the contacts.
- **Scharfetter-Gummel** exponential fitting for the current densities. This
  is the standard scheme in commercial TCAD. It stays stable when the potential
  changes by many kT/q between neighbouring nodes.
- **Unknowns ψ, φ_n, φ_p** (potential and the two quasi-Fermi potentials).
  Carrier densities are n = n_i e^{(ψ−φ_n)/V_t} and p = n_i e^{(φ_p−ψ)/V_t}, so
  they stay positive even though they span about 20 orders of magnitude.
- **Fully coupled Newton's method** with an **analytic sparse Jacobian**
  (checked against finite differences in the tests). It uses row equilibration,
  logarithmic damping, and adaptive bias ramping that halves the step if
  Newton fails.
- **Ohmic contacts**: Dirichlet boundary conditions from charge neutrality.
- **Small-signal capacitance**: C = ε·dE/dV, evaluated inside the depleted
  region. There the AC conduction current vanishes, so the displacement
  current equals the terminal current. Integrating charge up to the
  metallurgical junction would be wrong for a p+n diode, because mobile holes
  spill several Debye lengths into the n side.

A full I-V sweep of 600 nodes and 115 bias points runs in a few seconds.

## Validation

Default device: Si p+n, N_A = 10¹⁸, N_D = 10¹⁶ cm⁻³, τ = 100 ns, 300 K.

| Check | Result |
|---|---|
| Built-in potential vs kT/q·ln(N_A N_D/n_i²) | 0.8334 V vs 0.8334 V (exact) |
| Forward J at 0.6 V vs Shockley ideal diode | ratio 1.0003 |
| Minimum ideality factor (diffusion regime) | 1.014 |
| C at −5 V vs depletion approximation | ratio 1.0001 |
| C at −10 / −1 / 0 V | 1.0000 / 1.0038 / 1.020 |
| Mott-Schottky fit to the simulated C-V | recovers N_eff to 0.1 % |
| Mott-Schottky intercept | 0.772 V vs V_bi − 2kT/q = 0.782 V |
| Current continuity, J_n + J_p across all faces | constant to < 10⁻⁶ |
| C-V mesh convergence (300 vs 900 nodes) | < 0.1 % |

![I-V](figures/2_iv_curves.png)

The I-V curve shows the three textbook regimes:
- **n ≈ 2** at low bias, from SRH recombination in the depletion region
- **n ≈ 1** around 0.5–0.6 V, where Shockley diffusion dominates
- **n rising again** above ~0.7 V, from high injection

In reverse bias the leakage is about 10⁴ times the Shockley saturation current.
This is the expected silicon result: depletion-region generation dominates. A
Sah-Noyce-Shockley estimate is overlaid for comparison.

![C-V](figures/3_cv_curves.png)

Near zero bias, the depletion approximation underestimates C in strongly
asymmetric junctions. That's because holes from the p+ side spill into the n
side, where the analytic model assumes only fixed donor charge. The effect is
mesh-converged and grows with N_A/N_D:

| N_A/N_D | C(0 V) vs depletion approx. |
|---|---|
| 1 | +0.0 % |
| 100 | +2 % |
| 1000 | +5 % |
| 5000 | +9 % |

This is one reason the 1/C² intercept from real p+n diodes often falls below
the theoretical V_bi.

## Comparing with your own C-V measurements

```bash
python scripts/compare_cv_measurement.py data/my_diode.csv --area 1e-3 --c-unit pF --parasitic
```

- **Input**: a CSV with two columns, bias [V] and capacitance (e.g. from an
  LCR meter). Add `--reverse-positive` if your meter reports reverse bias as
  positive numbers.
- **Fit**: the script fits the abrupt one-sided junction model to get the
  light-side doping N and a parasitic/package capacitance C_p.
  `--dd-refine` repeats the fit with the full simulator as the model (~1 min).
- **Compare**: it then simulates that diode with drift-diffusion, overlays
  C-V and Mott-Schottky plots, and reports the RMS error.

Measurement tips:
- Use a small AC signal (≤ 50 mV) at 100 kHz–1 MHz.
- Sweep from 0 V to about −10 V in reverse bias.
- Find out the junction area, or the doping comes out wrong. C-V alone only
  fixes N·A².

The file `data/example_cv_SYNTHETIC.csv` is **synthetic**, not a measurement.
It was generated from the analytic formula (N = 2×10¹⁵ cm⁻³, 0.8 pF parasitic,
1 % noise) to test the pipeline. The fit recovers N = 2.09×10¹⁵ cm⁻³ and the
simulation matches with 2.2 % RMS error (1.2 % with `--dd-refine`). The larger
residual near 0 V is the depletion approximation used to make the fake data,
not a simulator error (see above).

![C-V comparison](figures/4_cv_measured_vs_simulated_SYNTHETIC.png)

## Constant-current Vf(T): link to the bandgap experiment

```bash
python scripts/vf_vs_temperature.py --current 1e-3 [--measured my_vf_data.csv]
```

This script simulates Vf from 25 to 80 °C at a fixed current, which is the same
protocol as the Arduino bandgap experiment.

- **Simulated slope**: dVf/dT = −2.14 mV/K, the usual silicon value of about
  −2 mV/K.
- **Straight-line extrapolation to 0 K**: gives 1.26 eV.
- **Why that overshoots**: n_i² ∝ T³ adds a T ln T curvature, which pushes the
  straight-line intercept up.
- **Best a straight line can do**: even a perfect linear method only recovers
  the tangent of Eg(T), 1.20 eV, not Eg(0) = 1.17 eV.
- **With a curvature correction** (fitting Vf + η(kT/q) ln T with η = 3): gives
  1.18 eV.

The simulation therefore shows that the experiment's overestimate is built into
the method, not a measurement error.

![Vf(T)](figures/5_vf_vs_temperature.png)

## Usage

```bash
pip install -r requirements.txt
python scripts/run_simulation.py               # figures 1-3 + results/validation_summary.txt
python scripts/run_simulation.py --NA 1e19 --ND 1e15 --tau 1e-6
python scripts/vf_vs_temperature.py            # figure 5
python scripts/make_example_cv_data.py         # regenerate the synthetic data set
python scripts/compare_cv_measurement.py data/example_cv_SYNTHETIC.csv --area 1e-3 --parasitic
pytest -q                                      # 9 validation tests
```

As a library:

```python
from pnsim import PNDiode, DriftDiffusionSolver, sweep
dev = PNDiode(NA=1e18, ND=1e16, area=1e-3, T=300)
res = sweep(dev, [-5, -1, 0, 0.3, 0.6], capacitance=True)   # J [A/cm^2], I [A], C [F/cm^2]
s = DriftDiffusionSolver(dev).solve(0.6)
profiles = s.profiles()        # x, psi, E, n, p, quasi-Fermi potentials
```

## Repository layout

```
pnsim/materials.py      silicon parameters, Eg(T), ni(T), mobility
pnsim/solver.py         mesh, Scharfetter-Gummel / Newton solver, sweeps, C(V), Vf at fixed I
pnsim/analytic.py       Shockley diode, depletion approximation, Mott-Schottky fit, SNS current
scripts/                run_simulation, compare_cv_measurement, vf_vs_temperature, make_example_cv_data
tests/test_pnsim.py     validation tests (incl. analytic Jacobian vs finite differences)
figures/ results/ data/
```

## Limitations and possible extensions

**Not included:**
- Boltzmann statistics only (no Fermi-Dirac). This matters above ~10¹⁹ cm⁻³.
- No bandgap narrowing or Auger recombination.
- No series resistance from contacts.
- Abrupt doping only. Real rectifiers are often graded junctions (1/C³ behaviour).
- The C-V is quasi-static, so it is valid in reverse and small forward bias.
  Diffusion capacitance at strong forward bias needs a frequency-domain AC
  analysis.

**Natural next steps:**
- Fermi-Dirac statistics and incomplete ionisation, for cryogenic operation
  (relevant to quantum hardware)
- Gaussian or graded doping profiles
- Transient solver (reverse-recovery time)
- Heterojunctions or a Schottky contact
- Small-signal AC analysis

## References

- S. Selberherr, *Analysis and Simulation of Semiconductor Devices*, Springer (1984)
- D. L. Scharfetter and H. K. Gummel, IEEE Trans. Electron Devices 16, 64 (1969)
- S. M. Sze and K. K. Ng, *Physics of Semiconductor Devices*, 3rd ed., Wiley (2007)
- C. T. Sah, R. N. Noyce, W. Shockley, Proc. IRE 45, 1228 (1957)
