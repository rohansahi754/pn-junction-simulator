"""Textbook (analytic) p-n junction results used to validate the numerical solver."""
import numpy as np

from .materials import Q


def built_in_voltage(dev):
    return dev.Vt * np.log(dev.NA * dev.ND / dev.ni**2)


def depletion_capacitance(dev, V):
    """Abrupt-junction depletion approximation, per area [F/cm^2].

    Includes the standard -2kT/q majority-carrier tail correction.
    """
    eps = dev.material.eps
    Vbi = built_in_voltage(dev)
    Neff = dev.NA * dev.ND / (dev.NA + dev.ND)
    return np.sqrt(Q * eps * Neff / (2.0 * (Vbi - np.asarray(V) - 2 * dev.Vt)))


def depletion_width(dev, V):
    eps = dev.material.eps
    Vbi = built_in_voltage(dev)
    return np.sqrt(2 * eps * np.maximum(Vbi - np.asarray(V), 0.0) / Q * (1 / dev.NA + 1 / dev.ND))


def shockley_J0(dev, V=0.0):
    """Ideal-diode saturation current density [A/cm^2], valid for long or short
    diodes (coth term), using the neutral-region widths at bias V."""
    m = dev.material
    mu_n_p, _ = m.mobility(dev.NA, dev.T)   # minority electrons on the p side
    _, mu_p_n = m.mobility(dev.ND, dev.T)   # minority holes on the n side
    Dn, Dp = mu_n_p * dev.Vt, mu_p_n * dev.Vt
    Ln, Lp = np.sqrt(Dn * m.tau_n), np.sqrt(Dp * m.tau_p)
    W = depletion_width(dev, V)
    xp = W * dev.ND / (dev.NA + dev.ND)
    xn = W * dev.NA / (dev.NA + dev.ND)
    Wp, Wn = dev.Lp - xp, dev.Ln - xn       # quasi-neutral widths
    ni2 = dev.ni**2
    return Q * ni2 * (Dn / (Ln * dev.NA) / np.tanh(Wp / Ln) + Dp / (Lp * dev.ND) / np.tanh(Wn / Lp))


def shockley_J(dev, V):
    V = np.asarray(V, dtype=float)
    return shockley_J0(dev, V) * np.expm1(V / dev.Vt)


def mott_schottky_fit(V, C, area, eps):
    """Fit 1/C^2 = 2 (Vbi - V) / (q eps N A^2) to measured C-V data.

    V in volts, C in farads (device capacitance), area in cm^2.
    Returns dict(Vbi, N, slope, intercept, r2).
    N is the doping on the lightly doped side of a one-sided abrupt junction.
    """
    V = np.asarray(V, dtype=float)
    y = 1.0 / np.asarray(C, dtype=float) ** 2
    slope, intercept = np.polyfit(V, y, 1)
    yhat = slope * V + intercept
    r2 = 1 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2)
    N = -2.0 / (Q * eps * area**2 * slope)
    Vbi = -intercept / slope
    return {"Vbi": Vbi, "N": N, "slope": slope, "intercept": intercept, "r2": r2}


def sns_generation_recombination_J(dev, V):
    """Sah-Noyce-Shockley estimate of the depletion-region SRH current [A/cm^2]:
    J ~ q ni W / (2 tau) (exp(V / 2Vt) - 1). Order-of-magnitude accurate; it
    dominates silicon reverse leakage and the low-forward-bias (n ~ 2) regime."""
    V = np.asarray(V, dtype=float)
    tau = np.sqrt(dev.material.tau_n * dev.material.tau_p)
    W = depletion_width(dev, V)
    return Q * dev.ni * W / (2 * tau) * np.expm1(V / (2 * dev.Vt))
