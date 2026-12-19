"""1D steady-state drift-diffusion solver for a p-n junction.

Equations (van Roosbroeck system), in 1D:

    d/dx( eps dpsi/dx ) = -q (p - n + N_D - N_A)          (Poisson)
    dJn/dx =  q R                                          (electron continuity)
    dJp/dx = -q R                                          (hole continuity)
    Jn = q mu_n n E + q D_n dn/dx,  Jp = q mu_p p E - q D_p dp/dx

Discretisation: box (finite-volume) method on a non-uniform mesh, with the
Scharfetter-Gummel exponential fitting scheme for the current densities.

Unknowns per node are the electrostatic potential psi and the two quasi-Fermi
potentials phi_n, phi_p (all in units of the thermal voltage Vt), so that

    n = ni exp(psi - phi_n),   p = ni exp(phi_p - psi)

which keeps carrier densities positive across the ~20 orders of magnitude they
span. The coupled system is solved with a damped Newton method using an analytic
sparse Jacobian. Recombination is Shockley-Read-Hall through a mid-gap trap.

Sign convention: the left contact (x = 0) is the p-side anode; the bias V is
applied there and the right (n-side cathode) contact is grounded. Positive V is
forward bias, and positive current flows from left to right.
"""
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .materials import Q, Silicon, thermal_voltage


# ---------------------------------------------------------------- Bernoulli fn
def bernoulli(x):
    """B(x) = x / (exp(x) - 1), evaluated stably."""
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    small = np.abs(x) < 1e-5
    xs = x[small]
    out[small] = 1.0 - xs / 2.0 + xs**2 / 12.0
    xl = np.clip(x[~small], -700, 700)
    out[~small] = xl / np.expm1(xl)
    return out


def dbernoulli(x):
    """dB/dx, using B' = B(1 - B)/x - B (stable for large |x|)."""
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    small = np.abs(x) < 1e-5
    out[small] = -0.5 + x[small] / 6.0
    xl = x[~small]
    b = bernoulli(xl)
    out[~small] = b * (1.0 - b) / xl - b
    return out


# ---------------------------------------------------------------- device
@dataclass
class PNDiode:
    """Abrupt p-n junction.

    Lengths in cm, doping in cm^-3. Default: p+ (1e18) / n (1e16) silicon diode.
    """
    NA: float = 1e18          # acceptor density on p side
    ND: float = 1e16          # donor density on n side
    Lp: float = 1.0e-4        # p-region length [cm]
    Ln: float = 5.0e-4        # n-region length [cm]
    area: float = 1e-3        # device area [cm^2] (only used to scale I and C)
    T: float = 300.0          # temperature [K]
    n_nodes: int = 600
    material: Silicon = field(default_factory=Silicon)

    def __post_init__(self):
        self.x = self._mesh()
        self.xj = self.Lp
        self.C = np.where(self.x < self.xj, -self.NA, self.ND)   # net doping N_D - N_A
        # exactly at the junction node use the average (keeps the mesh symmetric)
        self.C[np.isclose(self.x, self.xj)] = 0.5 * (self.ND - self.NA)

    def _mesh(self):
        """Mesh refined towards the junction and graded towards the contacts."""
        L = self.Lp + self.Ln
        n_left = max(int(self.n_nodes * self.Lp / L), 50)
        n_right = max(self.n_nodes - n_left, 50)
        # sinh grading: fine near s=0 (the junction), coarse at the contacts
        def graded(length, n, k=4.0):
            s = np.linspace(0, 1, n)
            return length * np.sinh(k * s) / np.sinh(k)
        left = self.Lp - graded(self.Lp, n_left)[::-1]
        right = self.Lp + graded(self.Ln, n_right)[1:]
        return np.concatenate([left, right])

    # --- convenience
    @property
    def Vt(self):
        return thermal_voltage(self.T)

    @property
    def ni(self):
        return self.material.ni(self.T)


# ---------------------------------------------------------------- solver
class DriftDiffusionSolver:
    def __init__(self, device: PNDiode):
        self.dev = device
        d = device
        m = d.material
        self.N = len(d.x)
        self.h = np.diff(d.x)
        self.hb = np.zeros(self.N)
        self.hb[1:-1] = 0.5 * (self.h[:-1] + self.h[1:])
        self.hb[0] = 0.5 * self.h[0]
        self.hb[-1] = 0.5 * self.h[-1]

        self.Vt = d.Vt
        self.ni = d.ni
        self.Cs = d.C / self.ni                         # scaled net doping
        self.lam = m.eps * self.Vt / (Q * self.ni)      # Poisson coefficient [cm^2]

        # face mobilities from local total doping
        Nface = 0.5 * (np.abs(d.C[:-1]) + np.abs(d.C[1:]))
        mu_n, mu_p = m.mobility(Nface, d.T)
        self.Dn = mu_n * self.Vt                        # Einstein relation
        self.Dp = mu_p * self.Vt
        self.tau_n, self.tau_p = m.tau_n, m.tau_p

        self.u = self._equilibrium_guess()
        self.V = 0.0
        self.solve(0.0)

    # ---- boundary values
    def _neutral_psi(self, C):
        """psi (in Vt) at a neutral, equilibrium point with scaled doping C."""
        C = np.asarray(C, dtype=float)
        s = np.sqrt(0.25 * C**2 + 1.0)
        n0 = np.where(C >= 0, 0.5 * C + s, 1.0 / (s - 0.5 * C))
        return np.log(n0)

    def _equilibrium_guess(self):
        u = np.zeros((self.N, 3))
        u[:, 0] = self._neutral_psi(self.Cs)
        return u

    def _bc(self, V):
        v = V / self.Vt
        psiL = self._neutral_psi(self.Cs[0]) + v
        psiR = self._neutral_psi(self.Cs[-1])
        return np.array([psiL, v, v]), np.array([psiR, 0.0, 0.0])

    # ---- physics pieces
    def carriers(self, u=None):
        u = self.u if u is None else u
        psi, pn, pp = u[:, 0], u[:, 1], u[:, 2]
        return np.exp(psi - pn), np.exp(pp - psi)

    def _srh(self, n, p, pn, pp):
        U = np.exp(pp - pn) - 1.0               # np/ni^2 - 1
        den = self.tau_p * (n + 1.0) + self.tau_n * (p + 1.0)
        R = U / den
        dRdn = (p * den - U * self.tau_p) / den**2
        dRdp = (n * den - U * self.tau_n) / den**2
        return R, dRdn, dRdp

    def _fluxes(self, u):
        """Scaled SG fluxes Fn = Jn/(q ni), Fp = Jp/(q ni) at each face [cm/s]."""
        n, p = self.carriers(u)
        d = np.diff(u[:, 0])
        Bp, Bm = bernoulli(d), bernoulli(-d)
        Fn = self.Dn / self.h * (n[1:] * Bp - n[:-1] * Bm)
        Fp = -self.Dp / self.h * (p[1:] * Bm - p[:-1] * Bp)
        return Fn, Fp

    # ---- residual and Jacobian
    def _assemble(self, u, bcL, bcR):
        N = self.N
        psi, pn, pp = u[:, 0], u[:, 1], u[:, 2]
        n, p = np.exp(psi - pn), np.exp(pp - psi)
        h, hb, lam = self.h, self.hb, self.lam

        d = np.diff(psi)
        Bp, Bm = bernoulli(d), bernoulli(-d)
        dBp, dBm = dbernoulli(d), dbernoulli(-d)
        an = self.Dn / h
        ap = self.Dp / h
        n0, n1, p0, p1 = n[:-1], n[1:], p[:-1], p[1:]

        Fn = an * (n1 * Bp - n0 * Bm)
        Fp = -ap * (p1 * Bm - p0 * Bp)
        Gn = an * (n1 * dBp + n0 * dBm)
        Gp = ap * (p1 * dBm + p0 * dBp)
        # derivatives of face fluxes wrt node variables (0 = left node, 1 = right node)
        dFn = {("psi", 0): -an * Bm * n0 - Gn, ("psi", 1): an * Bp * n1 + Gn,
               ("pn", 0): an * Bm * n0,         ("pn", 1): -an * Bp * n1}
        dFp = {("psi", 0): -ap * Bp * p0 - Gp, ("psi", 1): ap * Bm * p1 + Gp,
               ("pp", 0): ap * Bp * p0,         ("pp", 1): -ap * Bm * p1}

        R, dRdn, dRdp = self._srh(n, p, pn, pp)
        dR = {"psi": dRdn * n - dRdp * p, "pn": -dRdn * n, "pp": dRdp * p}

        I = np.arange(1, N - 1)
        fl, fr = I - 1, I              # left face, right face of node I
        var = {"psi": 0, "pn": 1, "pp": 2}
        rows, cols, vals = [], [], []

        def add(eq, node_idx, vname, v):
            rows.append(3 * I + eq)
            cols.append(3 * node_idx + var[vname])
            vals.append(v)

        F = np.zeros((N, 3))
        # Poisson
        F[I, 0] = (lam * ((psi[I + 1] - psi[I]) / h[fr] - (psi[I] - psi[I - 1]) / h[fl])
                   - hb[I] * (n[I] - p[I] - self.Cs[I]))
        add(0, I - 1, "psi", lam / h[fl])
        add(0, I + 1, "psi", lam / h[fr])
        add(0, I, "psi", -lam * (1 / h[fl] + 1 / h[fr]) - hb[I] * (n[I] + p[I]))
        add(0, I, "pn", hb[I] * n[I])
        add(0, I, "pp", hb[I] * p[I])

        # electron continuity: Fn_right - Fn_left - hb R = 0
        F[I, 1] = Fn[fr] - Fn[fl] - hb[I] * R[I]
        # hole continuity:     Fp_right - Fp_left + hb R = 0
        F[I, 2] = Fp[fr] - Fp[fl] + hb[I] * R[I]
        for eq, dF, sgnR, own in ((1, dFn, -1.0, "pn"), (2, dFp, 1.0, "pp")):
            # right face: node I is its left node (0), I+1 its right node (1)
            add(eq, I, "psi", dF[("psi", 0)][fr] - dF[("psi", 1)][fl] + sgnR * hb[I] * dR["psi"][I])
            add(eq, I + 1, "psi", dF[("psi", 1)][fr])
            add(eq, I - 1, "psi", -dF[("psi", 0)][fl])
            add(eq, I, own, dF[(own, 0)][fr] - dF[(own, 1)][fl] + sgnR * hb[I] * dR[own][I])
            add(eq, I + 1, own, dF[(own, 1)][fr])
            add(eq, I - 1, own, -dF[(own, 0)][fl])
            other = "pp" if own == "pn" else "pn"
            add(eq, I, other, sgnR * hb[I] * dR[other][I])

        # Dirichlet contacts
        F[0] = u[0] - bcL
        F[-1] = u[-1] - bcR
        bidx = np.array([0, 1, 2, 3 * N - 3, 3 * N - 2, 3 * N - 1])
        rows.append(bidx); cols.append(bidx); vals.append(np.ones(6))

        J = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(3 * N, 3 * N))
        return F.ravel(), J

    # ---- Newton
    def _newton(self, u0, V, tol=1e-9, maxit=60):
        bcL, bcR = self._bc(V)
        u = u0.copy()
        u[0], u[-1] = bcL, bcR
        for it in range(maxit):
            F, J = self._assemble(u, bcL, bcR)
            # row equilibration: equations differ in size by many decades
            s = 1.0 / np.maximum(abs(J).max(axis=1).toarray().ravel(), 1e-300)
            du = spla.spsolve(sp.diags(s) @ J.tocsc(), -s * F)
            if not np.all(np.isfinite(du)):
                return u, False, it
            # logarithmic damping keeps large early updates bounded
            du = np.sign(du) * np.log1p(np.abs(du))
            u = u + du.reshape(-1, 3)
            if np.max(np.abs(du)) < tol:
                return u, True, it + 1
        return u, False, maxit

    def solve(self, V, max_step=0.05):
        """Solve at bias V, ramping from the current bias in steps <= max_step."""
        V0 = self.V
        step = np.sign(V - V0) * min(abs(V - V0), max_step) if V != V0 else 0.0
        Vc, u = V0, self.u
        while True:
            Vn = V if step == 0 or abs(V - Vc) <= abs(step) else Vc + step
            unew, ok, _ = self._newton(u, Vn)
            if ok:
                Vc, u = Vn, unew
                if Vc == V:
                    break
            else:
                step /= 2
                if abs(step) < 1e-5:
                    raise RuntimeError(f"Newton failed to converge near V = {Vn:.4f} V")
        self.u, self.V = u, V
        return self

    # ---- outputs
    def current_density(self):
        """Total current density [A/cm^2] (positive = forward, anode -> cathode)."""
        Fn, Fp = self._fluxes(self.u)
        Jt = Q * self.ni * (Fn + Fp)
        return float(np.median(Jt))

    def p_side_charge(self, u=None):
        """Net charge per area [C/cm^2] on the p side of the metallurgical junction."""
        u = self.u if u is None else u
        n, p = self.carriers(u)
        rho = (p - n + self.Cs) * self.hb
        mask = self.dev.x < self.dev.xj
        mask_j = np.isclose(self.dev.x, self.dev.xj)
        return Q * self.ni * (rho[mask].sum() + 0.5 * rho[mask_j].sum())

    def _face_field(self, u):
        return -np.diff(u[:, 0]) * self.Vt / self.h            # E at faces [V/cm]

    def capacitance(self, dV=2e-3):
        """Quasi-static small-signal junction capacitance per area [F/cm^2].

        C = eps * dE/dV evaluated inside the depleted region, where the
        small-signal conduction current vanishes, so the displacement current
        there equals the terminal current. (Integrating rho up to the
        metallurgical junction would wrongly include the mobile holes that
        spill a few Debye lengths into the n side of a p+n junction.)
        """
        u0, V0 = self.u, self.V
        up, okp, _ = self._newton(u0, V0 + dV)
        um, okm, _ = self._newton(u0, V0 - dV)
        if not (okp and okm):
            raise RuntimeError("capacitance perturbation did not converge")
        dEdV = (self._face_field(up) - self._face_field(um)) / (2 * dV)
        # pick the most strongly depleted faces (lowest carrier density relative to doping)
        n, p = self.carriers(u0)
        ratio = (n + p) / np.maximum(np.abs(self.Cs), 1.0)
        rf = np.maximum(ratio[:-1], ratio[1:])
        faces = rf <= 10 * rf.min()
        val = np.median(dEdV[faces])
        return self.dev.material.eps * val

    def profiles(self):
        n, p = self.carriers()
        psi = self.u[:, 0] * self.Vt
        E = -np.gradient(psi, self.dev.x)
        return {"x": self.dev.x, "psi": psi, "E": E,
                "n": n * self.ni, "p": p * self.ni,
                "phi_n": self.u[:, 1] * self.Vt, "phi_p": self.u[:, 2] * self.Vt}


# ---------------------------------------------------------------- sweeps
def sweep(device, voltages, capacitance=False, max_step=0.05):
    """Solve at each voltage (any order). Returns dict with V, J [A/cm^2],
    I [A], and optionally C [F/cm^2] and Cdev [F]."""
    voltages = np.asarray(voltages, dtype=float)
    out_J = np.full(voltages.shape, np.nan)
    out_C = np.full(voltages.shape, np.nan)
    s = DriftDiffusionSolver(device)
    eq_state = (s.u.copy(), s.V)
    # march outward from 0 V in each direction so every step starts from a nearby solution
    for branch in (np.where(voltages >= 0)[0], np.where(voltages < 0)[0]):
        s.u, s.V = eq_state[0].copy(), eq_state[1]
        order = branch[np.argsort(np.abs(voltages[branch]))]
        for k in order:
            s.solve(voltages[k], max_step=max_step)
            out_J[k] = s.current_density()
            if capacitance:
                out_C[k] = s.capacitance()
    res = {"V": voltages, "J": out_J, "I": out_J * device.area}
    if capacitance:
        res["C"] = out_C
        res["Cdev"] = out_C * device.area
    return res


def voltage_at_current(device, I_target, V_guess=0.6, tol=1e-6):
    """Forward voltage [V] at which the diode carries current I_target [A]
    (constant-current operation, as in a Vf(T) bandgap measurement)."""
    s = DriftDiffusionSolver(device)
    lnI = np.log(I_target)

    def f(V):
        s.solve(V)
        return np.log(max(s.current_density() * device.area, 1e-300)) - lnI

    V0, V1 = V_guess - 0.05, V_guess + 0.05
    f0, f1 = f(V0), f(V1)
    for _ in range(50):                       # secant iteration on ln(I)
        V2 = V1 - f1 * (V1 - V0) / (f1 - f0)
        V2 = float(np.clip(V2, V1 - 0.1, V1 + 0.1))
        V0, f0, V1, f1 = V1, f1, V2, f(V2)
        if abs(V1 - V0) < tol:
            return V1
    raise RuntimeError("voltage_at_current did not converge")
