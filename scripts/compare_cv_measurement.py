"""Compare a measured diode C-V curve (e.g. from a capacitance meter / LCR meter)
with the drift-diffusion simulator.

Workflow
  1. Load measured (V, C) data.
  2. Fit the one-sided abrupt-junction model C = A sqrt(q eps N / 2(Vbi - V - 2kT/q)) + Cp
     to get the light-side doping N, Vbi and (optionally) a parasitic/package capacitance Cp.
  3. Build a p+n silicon diode with that doping and simulate its C-V with the
     full drift-diffusion solver (no fitting inside the simulation).
  4. Overlay simulation and measurement, report the RMS error.

CSV format: two columns, bias voltage [V] and capacitance (unit set by --c-unit).
Lines starting with # are ignored. One header row is allowed.

Example
  python scripts/compare_cv_measurement.py data/my_diode_cv.csv --area 1e-3 --c-unit pF --parasitic
  # if your meter reports reverse bias as positive numbers:
  python scripts/compare_cv_measurement.py data/my_diode_cv.csv --area 1e-3 --reverse-positive

The junction area matters: C-V alone only fixes N*A^2, so with a wrong area the
extracted doping is wrong by the square of the area error (the simulated curve
still matches, since it depends on A*sqrt(N)).
"""
import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit, least_squares

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pnsim import PNDiode, Silicon, analytic, sweep  # noqa: E402
from pnsim.materials import Q, thermal_voltage  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
UNITS = {"F": 1.0, "nF": 1e-9, "pF": 1e-12, "fF": 1e-15}


def load(path, c_unit, reverse_positive):
    raw = np.genfromtxt(path, delimiter=",", comments="#", skip_header=0, dtype=float)
    if np.isnan(raw[0]).any():          # header row
        raw = raw[1:]
    V, C = raw[:, 0], raw[:, 1] * UNITS[c_unit]
    if reverse_positive:
        V = -V
    o = np.argsort(V)
    return V[o], C[o]


def fit_abrupt(V, C, area, T, parasitic, heavy, free_vbi):
    """Least-squares fit of the abrupt one-sided junction model (relative errors).

    By default Vbi is tied to the doping, Vbi = kT/q ln(N_heavy N / ni^2), so only
    N (and optionally Cp) are free: with ~1 % meter noise, Vbi and Cp are too
    correlated to fit together reliably. --free-vbi releases it.
    """
    m = Silicon()
    eps, Vt, ni = m.eps, thermal_voltage(T), m.ni(T)
    ms = analytic.mott_schottky_fit(V, C, area, eps)      # linear fit -> starting value for N

    def cj(V, logN, Vbi):
        return area * np.sqrt(Q * eps * 10**logN / (2 * np.clip(Vbi - V - 2 * Vt, 1e-3, None)))

    def vbi_of(logN):
        return Vt * np.log(heavy * 10**logN / ni**2)

    names = ["logN"] + (["Vbi"] if free_vbi else []) + (["Cp"] if parasitic else [])

    def model(V, *q):
        d = dict(zip(names, q))
        Vbi = d.get("Vbi", vbi_of(d["logN"]))
        return cj(V, d["logN"], Vbi) + d.get("Cp", 0.0)

    start = {"logN": np.log10(abs(ms["N"])), "Vbi": 0.8, "Cp": 0.0}
    lo = {"logN": 12, "Vbi": 0.2, "Cp": 0.0}
    hi = {"logN": 20, "Vbi": 1.3, "Cp": 0.9 * np.min(C)}
    popt, pcov = curve_fit(model, V, C, p0=[start[k] for k in names], sigma=C,
                           bounds=([lo[k] for k in names], [hi[k] for k in names]))
    err = dict(zip(names, np.sqrt(np.diag(pcov))))
    d = dict(zip(names, popt))
    return {"N": 10 ** d["logN"], "N_rel_err": np.log(10) * err["logN"],
            "Vbi": d.get("Vbi", vbi_of(d["logN"])), "Vbi_err": err.get("Vbi", 0.0),
            "Cp": d.get("Cp", 0.0), "Cp_err": err.get("Cp", 0.0),
            "fit_rms": 100 * np.sqrt(np.mean((model(V, *popt) / C - 1) ** 2))}


def refine_with_simulator(V, C, fit, a):
    """Re-fit N (and Cp) using the drift-diffusion simulator itself as the model,
    starting from the analytic estimate. Removes the depletion-approximation bias
    near zero bias (hole spill-over in strongly asymmetric junctions)."""
    def make(logN):
        probe = PNDiode(NA=a.heavy, ND=10**logN, T=a.T, area=a.area)
        Ln = max(5e-4, 2.0 * analytic.depletion_width(probe, V.min()))
        return PNDiode(NA=a.heavy, ND=10**logN, Lp=1e-4, Ln=Ln, T=a.T, area=a.area, n_nodes=450)

    def resid(q):
        Cp = q[1] if a.parasitic else 0.0
        return (sweep(make(q[0]), V, capacitance=True)["Cdev"] + Cp) / C - 1

    x0 = [np.log10(fit["N"])] + ([fit["Cp"]] if a.parasitic else [])
    x0 = x0 if a.parasitic else x0 + [0.0]
    scale = [1.0, 1e-12]
    r = least_squares(lambda q: resid(q), x0, x_scale=scale, diff_step=1e-4, max_nfev=40,
                      bounds=([12, 0.0], [20, 0.9 * C.min()]) if a.parasitic else ([12, -1], [20, 1]))
    return {**fit, "N_rel_err": np.nan, "Cp_err": np.nan, "N": 10 ** r.x[0], "Cp": r.x[1] if a.parasitic else 0.0,
            "Vbi": thermal_voltage(a.T) * np.log(a.heavy * 10 ** r.x[0] / Silicon().ni(a.T) ** 2)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--area", type=float, default=None, help="junction area [cm^2] (strongly recommended)")
    ap.add_argument("--c-unit", default="pF", choices=list(UNITS))
    ap.add_argument("--reverse-positive", action="store_true",
                    help="data uses positive numbers for reverse bias")
    ap.add_argument("--parasitic", action="store_true", help="also fit a constant parasitic capacitance")
    ap.add_argument("--free-vbi", action="store_true",
                    help="fit Vbi freely instead of tying it to the doping")
    ap.add_argument("--dd-refine", action="store_true",
                    help="refine N and Cp using the drift-diffusion simulator as the fit model (~1 min)")
    ap.add_argument("--heavy", type=float, default=1e19, help="doping of the heavily doped side [cm^-3]")
    ap.add_argument("--T", type=float, default=300.0)
    ap.add_argument("--vmax", type=float, default=0.2, help="ignore points above this forward bias [V]")
    ap.add_argument("--out", default="4_cv_measured_vs_simulated.png")
    a = ap.parse_args()

    if a.area is None:
        a.area = 1e-3
        print("WARNING: no --area given; assuming 1e-3 cm^2. Extracted doping scales as 1/area^2.")

    V, C = load(a.csv, a.c_unit, a.reverse_positive)
    keep = V <= a.vmax
    V, C = V[keep], C[keep]

    fit = fit_abrupt(V, C, a.area, a.T, a.parasitic, a.heavy, a.free_vbi)
    if a.dd_refine:
        if a.free_vbi:
            print("note: --dd-refine ties Vbi to the doping")
        analytic_N = fit["N"]
        fit = refine_with_simulator(V, C, fit, a)
        print(f"simulator-refined N: {fit['N']:.3e} cm^-3 (analytic fit gave {analytic_N:.3e})")
    N = fit["N"]

    # device sized so the depletion region never reaches the contact
    probe = PNDiode(NA=a.heavy, ND=N, T=a.T, area=a.area)
    Wmax = analytic.depletion_width(probe, V.min())
    dev = PNDiode(NA=a.heavy, ND=N, Lp=1e-4, Ln=max(5e-4, 2.0 * Wmax), T=a.T, area=a.area, n_nodes=700)

    sim = sweep(dev, V, capacitance=True)
    Csim = sim["Cdev"] + fit["Cp"]
    rel = (Csim - C) / C
    rms = 100 * np.sqrt(np.mean(rel**2))

    report = [
        f"data file                    {a.csv}",
        f"points used                  {len(V)}  ({V.min():.2f} V to {V.max():.2f} V)",
        f"assumed area                 {a.area:.3e} cm^2",
        f"fitted light-side doping N   {N:.3e} cm^-3"
        + ("" if np.isnan(fit["N_rel_err"]) else f"  (+-{100*fit['N_rel_err']:.1f} %)")
        + ("  [simulator-refined]" if a.dd_refine else "  [analytic fit]"),
        (f"fitted Vbi                   {fit['Vbi']:.3f} +- {fit['Vbi_err']:.3f} V" if a.free_vbi else
         f"Vbi (tied to doping)         {fit['Vbi']:.3f} V  (heavy side {a.heavy:.0e} cm^-3)"),
        f"Vbi in the simulated device  {analytic.built_in_voltage(dev):.3f} V",
        f"parasitic capacitance Cp     {fit['Cp']*1e12:.3f} pF"
        + ("" if np.isnan(fit["Cp_err"]) else f" +- {fit['Cp_err']*1e12:.3f} pF"),
        f"analytic-model fit           RMS error {fit['fit_rms']:.2f} %",
        f"zero-bias C (measured)       {np.interp(0, V, C)*1e12:.3f} pF" if V.max() >= 0 else "",
        f"drift-diffusion vs measured  RMS error {rms:.2f} %, max {100*np.max(np.abs(rel)):.2f} %",
    ]
    print("\n".join(r for r in report if r))
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "cv_comparison_report.txt"), "w") as f:
        f.write("\n".join(r for r in report if r) + "\n")

    fig, ax = plt.subplots(1, 3, figsize=(14, 4.3))
    ax[0].plot(V, C * 1e12, "o", ms=4, mfc="none", label="measured")
    ax[0].plot(V, Csim * 1e12, "C3-", lw=2, label="drift-diffusion")
    ax[0].set(title="C-V", xlabel="V [V]", ylabel="C [pF]")
    ax[0].legend()
    ax[1].plot(V, 1 / ((C - fit["Cp"]) * 1e12) ** 2, "o", ms=4, mfc="none", label="measured (Cp removed)")
    ax[1].plot(V, 1 / (sim["Cdev"] * 1e12) ** 2, "C3-", lw=2, label="drift-diffusion")
    ax[1].set(title="Mott-Schottky", xlabel="V [V]", ylabel="1/C$_j^2$ [pF$^{-2}$]")
    ax[1].legend()
    ax[2].plot(V, 100 * rel, "ko-", ms=3)
    ax[2].axhline(0, color="grey", lw=0.5)
    ax[2].set(title=f"Residual (RMS {rms:.2f} %)", xlabel="V [V]", ylabel="(sim - meas)/meas [%]")
    tag = "SYNTHETIC example data (not a measurement) - " if "SYNTHETIC" in a.csv.upper() else ""
    fig.suptitle(tag + f"N = {N:.2e} cm$^{{-3}}$, Vbi = {fit['Vbi']:.2f} V, Cp = {fit['Cp']*1e12:.2f} pF, "
                 f"area = {a.area:.1e} cm$^2$", fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    fig.savefig(os.path.join(ROOT, "figures", a.out), dpi=150)


if __name__ == "__main__":
    main()
