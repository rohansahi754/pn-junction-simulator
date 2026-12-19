"""Simulate a p+n silicon diode: band/carrier profiles, I-V and C-V curves,
and validate each against the textbook analytic results.

Usage:  python scripts/run_simulation.py [--NA 1e18] [--ND 1e16] [--tau 1e-7]
Figures go to figures/, numbers to results/.
"""
import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pnsim import PNDiode, DriftDiffusionSolver, Silicon, analytic, sweep  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
FIG = os.path.join(ROOT, "figures")
RES = os.path.join(ROOT, "results")


def profiles_figure(dev):
    s = DriftDiffusionSolver(dev)
    vbi_num = (s.u[-1, 0] - s.u[0, 0]) * dev.Vt      # potential step at equilibrium
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
    um = 1e4
    xlim = ((dev.xj - 0.4e-4) * um, (dev.xj + 1.6e-4) * um)
    for V, ls in ((0.0, "-"), (-5.0, "--"), (0.6, ":")):
        s.solve(V)
        pr = s.profiles()
        x = pr["x"] * um
        Eg = dev.material.Eg(dev.T)
        if V != -5.0:   # band diagram: equilibrium and forward bias only (keeps the axis readable)
            Ei = -pr["psi"]                 # intrinsic level [eV]; n-side Fermi level = 0
            a = ax[0, 0]
            lab = "equilibrium" if V == 0 else f"V = {V:+.1f} V"
            a.plot(x, Ei + Eg / 2, "C0" + ls, label=f"Ec, {lab}")
            a.plot(x, Ei - Eg / 2, "C1" + ls, label=f"Ev, {lab}")
            a.plot(x, -pr["phi_n"], "C2" + ls, lw=1, label=f"E$_{{Fn}}$, {lab}")
            a.plot(x, -pr["phi_p"], "C3" + ls, lw=1, label=f"E$_{{Fp}}$, {lab}")
        ax[0, 1].plot(x, pr["E"] / 1e3, "k" + ls, label=f"V = {V:+.1f} V")
        ax[1, 0].semilogy(x, pr["n"], "C0" + ls, label=f"n, V = {V:+.1f} V")
        ax[1, 0].semilogy(x, pr["p"], "C3" + ls, label=f"p, V = {V:+.1f} V")
    ax[0, 0].set(title="Band diagram with quasi-Fermi levels",
                 ylabel="Energy [eV]", xlim=xlim)
    ax[0, 0].legend(fontsize=7, ncol=2)
    ax[0, 1].set(title="Electric field", ylabel="E [kV/cm]", xlim=xlim)
    ax[0, 1].legend(fontsize=8)
    ax[1, 0].set(title="Carrier densities", ylabel="Density [cm$^{-3}$]",
                 xlim=xlim, ylim=(1e0, 1e19))
    ax[1, 0].legend(fontsize=7, ncol=2)

    # field check against the depletion approximation at -5 V
    s.solve(-5.0)
    pr = s.profiles()
    Emax_num = np.abs(pr["E"]).max()
    W = analytic.depletion_width(dev, -5.0 - 2 * dev.Vt)
    Emax_an = 2 * (analytic.built_in_voltage(dev) + 5.0 - 2 * dev.Vt) / W
    a = ax[1, 1]
    a.axis("off")
    txt = (f"Device: Si p+n, NA = {dev.NA:.1e}, ND = {dev.ND:.1e} cm$^{{-3}}$\n"
           f"T = {dev.T:.0f} K, ni = {dev.ni:.2e} cm$^{{-3}}$, {len(dev.x)} mesh nodes\n\n"
           f"Built-in potential\n  numerical  {vbi_num:.4f} V\n"
           f"  analytic   {analytic.built_in_voltage(dev):.4f} V\n\n"
           f"Peak field at -5 V\n  numerical  {Emax_num/1e3:.1f} kV/cm\n"
           f"  depletion approx.  {Emax_an/1e3:.1f} kV/cm")
    a.text(0.02, 0.95, txt, va="top", family="monospace", fontsize=9)
    for a in ax.flat[:3]:
        a.set_xlabel("x [$\\mu$m]")
        a.axvline(dev.xj * um, color="grey", lw=0.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "1_band_diagram_profiles.png"), dpi=150)
    plt.close(fig)


def iv_figure(dev):
    V = np.round(np.arange(-2.0, 0.851, 0.025), 4)
    r = sweep(dev, V)
    J = r["J"]
    Jsh = analytic.shockley_J(dev, V)
    Jtot_an = Jsh + analytic.sns_generation_recombination_J(dev, V)
    fwd = V > 0.05
    n_ideal = np.gradient(V[fwd], np.log(J[fwd])) / dev.Vt

    fig, ax = plt.subplots(1, 3, figsize=(14, 4.3))
    ax[0].plot(V, J * dev.area * 1e3, "C0")
    ax[0].set(title="I-V (linear)", xlabel="V [V]", ylabel="I [mA]", ylim=(-0.5, 20))
    ax[1].semilogy(V, np.abs(J), "C0", lw=2, label="drift-diffusion")
    ax[1].semilogy(V, np.abs(Jsh), "k--", label="Shockley (diffusion only)")
    ax[1].semilogy(V, np.abs(Jtot_an), "k:", label="Shockley + Sah-Noyce-Shockley\ngen./recomb. estimate")
    ax[1].set(title="|J|-V (log)", xlabel="V [V]", ylabel="|J| [A/cm$^2$]", ylim=(1e-13, 1e3))
    ax[1].legend(fontsize=8)
    ax[2].plot(V[fwd], n_ideal, "C0")
    ax[2].axhline(1, color="k", lw=0.5)
    ax[2].axhline(2, color="k", lw=0.5)
    ax[2].set(title="Ideality factor n = (1/Vt) dV/d ln J", xlabel="V [V]", ylabel="n", ylim=(0.8, 2.2))
    ax[2].annotate("SRH recombination\nin depletion region", (0.15, 1.85), fontsize=8)
    ax[2].annotate("diffusion\n(Shockley)", (0.5, 1.12), fontsize=8)
    ax[2].annotate("high injection", (0.7, 1.6), fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "2_iv_curves.png"), dpi=150)
    plt.close(fig)

    np.savetxt(os.path.join(RES, "iv.csv"), np.column_stack([V, J, J * dev.area, Jsh]),
               delimiter=",", header="V_V,J_A_per_cm2,I_A,J_shockley_A_per_cm2", comments="")
    k = np.argmin(np.abs(V - 0.6))
    return {"J(0.6V) / Shockley": J[k] / Jsh[k], "min ideality": n_ideal.min()}


def cv_figure(dev):
    V = np.round(np.arange(-10.0, 0.301, 0.1), 4)
    r = sweep(dev, V, capacitance=True)
    C = r["C"]
    Ca = analytic.depletion_capacitance(dev, V)
    rev = V <= -1.0
    fit = analytic.mott_schottky_fit(V[rev], C[rev] * dev.area, dev.area, dev.material.eps)

    fig, ax = plt.subplots(1, 3, figsize=(14, 4.3))
    ax[0].plot(V, C * 1e9, "C0", lw=2, label="drift-diffusion")
    ax[0].plot(V, Ca * 1e9, "k--", label="depletion approximation")
    ax[0].set(title="C-V", xlabel="V [V]", ylabel="C [nF/cm$^2$]")
    ax[0].legend()
    ax[1].plot(V, 1 / C**2, "C0o", ms=3, label="drift-diffusion")
    ax[1].plot(V, 1 / Ca**2, "k--", label="depletion approximation")
    ax[1].set(title="Mott-Schottky plot", xlabel="V [V]", ylabel="1/C$^2$ [cm$^4$/F$^2$]")
    ax[1].legend(fontsize=8)
    ax[2].plot(V, 100 * (C / Ca - 1), "C0")
    ax[2].axhline(0, color="k", lw=0.5)
    ax[2].set(title="Numerical vs analytic", xlabel="V [V]", ylabel="difference [%]")
    Neff = dev.NA * dev.ND / (dev.NA + dev.ND)
    fig.suptitle(f"Mott-Schottky fit to simulated C-V:  N$_{{eff}}$ = {fit['N']:.4e} cm$^{{-3}}$ "
                 f"(input NA·ND/(NA+ND) = {Neff:.4e}),  intercept = {fit['Vbi']:.3f} V "
                 f"(Vbi - 2kT/q = {analytic.built_in_voltage(dev) - 2*dev.Vt:.3f} V)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "3_cv_curves.png"), dpi=150)
    plt.close(fig)

    np.savetxt(os.path.join(RES, "cv.csv"), np.column_stack([V, C, C * dev.area, Ca]),
               delimiter=",", header="V_V,C_F_per_cm2,C_F,C_depletion_approx_F_per_cm2", comments="")
    k = np.argmin(np.abs(V + 5))
    return {"C(-5V) / depletion approx": C[k] / Ca[k],
            "N_eff from Mott-Schottky / input": fit["N"] / Neff,
            "Mott-Schottky intercept [V]": fit["Vbi"],
            "Vbi - 2kT/q analytic [V]": analytic.built_in_voltage(dev) - 2 * dev.Vt}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--NA", type=float, default=1e18)
    ap.add_argument("--ND", type=float, default=1e16)
    ap.add_argument("--tau", type=float, default=1e-7, help="SRH lifetime for both carriers [s]")
    ap.add_argument("--area", type=float, default=1e-3, help="device area [cm^2]")
    ap.add_argument("--T", type=float, default=300.0)
    a = ap.parse_args()
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(RES, exist_ok=True)
    dev = PNDiode(NA=a.NA, ND=a.ND, area=a.area, T=a.T,
                  material=Silicon(tau_n=a.tau, tau_p=a.tau))
    profiles_figure(dev)
    summary = {}
    summary.update(iv_figure(dev))
    summary.update(cv_figure(dev))
    lines = [f"{k:35s} {v:.4f}" for k, v in summary.items()]
    print("\n".join(lines))
    with open(os.path.join(RES, "validation_summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
