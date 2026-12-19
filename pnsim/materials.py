"""Silicon material models.

All quantities in CGS-ish semiconductor units: lengths in cm, densities in cm^-3,
mobility in cm^2/(V s), energies in eV, temperature in K.
"""
import numpy as np

Q = 1.602176634e-19          # elementary charge [C]
KB = 1.380649e-23            # Boltzmann constant [J/K]
EPS0 = 8.8541878128e-14      # vacuum permittivity [F/cm]


def thermal_voltage(T):
    """kT/q in volts."""
    return KB * T / Q


class Silicon:
    """Temperature-dependent silicon parameters.

    Bandgap: Varshni (Eg0=1.170 eV, alpha=4.73e-4 eV/K, beta=636 K).
    ni(T): anchored to ni(300 K) and scaled as T^1.5 exp(-Eg(T)/2kT).
    Mobility: Caughey-Thomas doping dependence with Arora-style T scaling.
    Lifetime: SRH with a single mid-gap trap, constant taus (user settable).
    """

    eps_r = 11.7

    def __init__(self, ni300=1.0e10, tau_n=1e-7, tau_p=1e-7):
        self.ni300 = ni300
        self.tau_n = tau_n
        self.tau_p = tau_p

    @property
    def eps(self):
        return self.eps_r * EPS0

    @staticmethod
    def Eg(T):
        return 1.170 - 4.73e-4 * T**2 / (T + 636.0)

    def ni(self, T):
        k = KB / Q
        return (self.ni300 * (T / 300.0) ** 1.5
                * np.exp(-self.Eg(T) / (2 * k * T) + self.Eg(300.0) / (2 * k * 300.0)))

    @staticmethod
    def mobility(N_total, T=300.0):
        """Return (mu_n, mu_p) for total ionised impurity density N_total."""
        t = T / 300.0
        N = np.asarray(N_total, dtype=float)
        mu_n = 68.5 + (1414.0 * t**-2.33 - 68.5) / (1 + (N / (9.2e16 * t**2.4)) ** 0.711)
        mu_p = 44.9 + (470.5 * t**-2.23 - 44.9) / (1 + (N / (2.23e17 * t**2.4)) ** 0.719)
        return mu_n, mu_p
