"""Simulate the constant-current forward voltage Vf(T) of a silicon diode and
extract the bandgap by linear extrapolation to 0 K - the numerical twin of the
Arduino silicon-bandgap experiment (constant current, 25-80 C).

Usage: python scripts/vf_vs_temperature.py [--current 1e-3] [--measured my_vf_data.csv]
The optional measured CSV has columns temperature_C, vf_V (lines with # ignored).
"""
import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import linregress

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pnsim import PNDiode, Silicon, voltage_at_current  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--current", type=float, default=1e-3, help="constant forward current [A]")
    ap.add_argument("--area", type=float, default=1e-3, help="junction area [cm^2]")
    ap.add_argument("--NA", type=float, default=1e18)
    ap.add_argument("--ND", type=float, default=1e16)
    ap.add_argument("--measured", default=None, help="optional CSV: temperature_C, vf_V")
    a = ap.parse_args()

    TC = np.arange(25, 80.1, 5)
    TK = TC + 273.15
    Vf = np.array([voltage_at_current(PNDiode(NA=a.NA, ND=a.ND, T=T, area=a.area), a.current)
                   for T in TK])
    fit = linregress(TK, Vf)
    Eg_extrap = fit.intercept

    print(f"dVf/dT                       {fit.slope*1e3:.3f} mV/K")
    print(f"Vf extrapolated to 0 K       {Eg_extrap:.3f} V  ->  'Eg' = {Eg_extrap:.3f} eV")
    # Curvature correction: Vf = Vg0 - c T - eta (kT/q) ln T, with eta ~ 3 (ni^2 ~ T^3)
    # (+ the temperature exponent of the diffusion constant). Fit Vf + eta kT/q ln T.
    kq = 8.617333e-5
    corr = {eta: linregress(TK, Vf + eta * kq * TK * np.log(TK)).intercept for eta in (3.0,)}
    # A straight-line fit can at best recover the tangent of Eg(T) at the mid temperature:
    Tm, dT = TK.mean(), 1e-3
    Eg_tangent = Silicon.Eg(Tm) - Tm * (Silicon.Eg(Tm + dT) - Silicon.Eg(Tm - dT)) / (2 * dT)
    print(f"curvature-corrected Eg       eta=3: {corr[3.0]:.3f} eV")
    print(f"model Eg(0 K)                {Silicon.Eg(0.0):.3f} eV,  Eg(300 K) {Silicon.Eg(300.0):.3f} eV")
    print(f"tangent of Eg(T) at {Tm:.0f} K -> 0 K   {Eg_tangent:.3f} eV  (what a perfect linear method returns)")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot(TC, Vf * 1e3, "C3o-", label=f"drift-diffusion, I = {a.current*1e3:g} mA")
    if a.measured:
        m = np.genfromtxt(a.measured, delimiter=",", comments="#", skip_header=1)
        ax[0].plot(m[:, 0], m[:, 1] * 1e3, "ks", mfc="none", label="measured")
        mf = linregress(m[:, 0] + 273.15, m[:, 1])
        print(f"measured: dVf/dT {mf.slope*1e3:.3f} mV/K, extrapolated Eg {mf.intercept:.3f} eV")
    ax[0].set(xlabel="T [$^\\circ$C]", ylabel="V$_f$ [mV]", title="Forward voltage at constant current")
    ax[0].legend()
    Tx = np.linspace(0, 360, 50)
    ax[1].plot(TK, Vf, "C3o")
    ax[1].plot(Tx, fit.intercept + fit.slope * Tx, "k--",
               label=f"linear extrapolation: {Eg_extrap:.3f} eV at 0 K")
    ax[1].axhline(Eg_tangent, color="C0", lw=1, label=f"linearised Eg(T) at 0 K = {Eg_tangent:.3f} eV")
    ax[1].axhline(corr[3.0], color="C1", lw=1, ls=":",
                  label=f"curvature-corrected ($\\eta$=3): {corr[3.0]:.3f} eV")
    ax[1].axhline(Silicon.Eg(300.0), color="C2", lw=1, label=f"Eg(300 K) = {Silicon.Eg(300.0):.3f} eV")
    ax[1].set(xlabel="T [K]", ylabel="V$_f$ [V]", xlim=(0, 360), title="Bandgap extrapolation")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    fig.savefig(os.path.join(ROOT, "figures", "5_vf_vs_temperature.png"), dpi=150)
    np.savetxt(os.path.join(ROOT, "results", "vf_vs_T.csv"), np.column_stack([TC, Vf]),
               delimiter=",", header="temperature_C,vf_V", comments="")


if __name__ == "__main__":
    main()
