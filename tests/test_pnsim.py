"""Validation tests: run with `pytest -q` from the repository root."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pnsim import PNDiode, DriftDiffusionSolver, analytic, sweep  # noqa: E402
from pnsim.solver import bernoulli, dbernoulli  # noqa: E402


def test_bernoulli_identity_and_derivative():
    x = np.concatenate([np.linspace(-50, 50, 201), [-1e-7, 0.0, 1e-7]])
    assert np.allclose(bernoulli(-x), np.exp(x) * bernoulli(x), rtol=1e-10)
    h = 1e-6
    xs = np.linspace(-20, 20, 81)
    fd = (bernoulli(xs + h) - bernoulli(xs - h)) / (2 * h)
    assert np.allclose(dbernoulli(xs), fd, rtol=1e-6, atol=1e-9)


def test_analytic_jacobian_matches_finite_differences():
    dev = PNDiode(n_nodes=40, Lp=0.3e-4, Ln=0.6e-4)
    s = DriftDiffusionSolver(dev).solve(0.4)
    bcL, bcR = s._bc(0.4)
    u = s.u + 0.01 * np.random.default_rng(0).standard_normal(s.u.shape)  # off-solution point
    F0, J = s._assemble(u, bcL, bcR)
    J = J.toarray()
    Jfd = np.zeros_like(J)
    eps = 1e-6
    for k in range(u.size):
        up = u.ravel().copy(); up[k] += eps
        um = u.ravel().copy(); um[k] -= eps
        Jfd[:, k] = (s._assemble(up.reshape(-1, 3), bcL, bcR)[0]
                     - s._assemble(um.reshape(-1, 3), bcL, bcR)[0]) / (2 * eps)
    scale = np.abs(J).max(axis=1, keepdims=True)
    assert np.max(np.abs(J - Jfd) / scale) < 1e-5


@pytest.fixture(scope="module")
def diode():
    return PNDiode()


def test_equilibrium(diode):
    s = DriftDiffusionSolver(diode)
    assert (s.u[-1, 0] - s.u[0, 0]) * diode.Vt == pytest.approx(analytic.built_in_voltage(diode), rel=1e-9)
    assert abs(s.current_density()) < 1e-20


def test_current_is_conserved(diode):
    s = DriftDiffusionSolver(diode).solve(0.6)
    Fn, Fp = s._fluxes(s.u)
    Jt = Fn + Fp
    assert np.std(Jt) / abs(np.mean(Jt)) < 1e-6


def test_forward_current_matches_shockley(diode):
    s = DriftDiffusionSolver(diode).solve(0.6)
    assert s.current_density() / analytic.shockley_J(diode, 0.6) == pytest.approx(1.0, abs=0.01)


def test_reverse_capacitance_matches_depletion_approximation(diode):
    r = sweep(diode, [-5.0, -10.0], capacitance=True)
    assert np.allclose(r["C"], analytic.depletion_capacitance(diode, r["V"]), rtol=2e-3)


def test_symmetric_junction_zero_bias_capacitance():
    dev = PNDiode(NA=1e17, ND=1e17, Lp=3e-4, Ln=3e-4)
    r = sweep(dev, [0.0], capacitance=True)
    assert r["C"][0] == pytest.approx(analytic.depletion_capacitance(dev, 0.0)[()], rel=5e-3)


def test_capacitance_is_mesh_converged():
    c = [sweep(PNDiode(n_nodes=n), [-1.0], capacitance=True)["C"][0] for n in (300, 900)]
    assert c[0] == pytest.approx(c[1], rel=1e-3)


def test_mott_schottky_recovers_doping(diode):
    V = np.linspace(-10, -1, 10)
    r = sweep(diode, V, capacitance=True)
    fit = analytic.mott_schottky_fit(V, r["Cdev"], diode.area, diode.material.eps)
    Neff = diode.NA * diode.ND / (diode.NA + diode.ND)
    assert fit["N"] == pytest.approx(Neff, rel=0.01)
