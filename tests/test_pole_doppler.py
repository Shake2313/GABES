"""Exact pole–residue Doppler reduction, Faddeeva/Voigt helpers, adaptive scan sampling."""
import math

import numpy as np
import pytest

from gabes import adaptive_scan, core, doppler, hyperfine, kernels, pole_doppler
from gabes.core import build_liouvillian, comm_super
from gabes.schemes import fwm


@pytest.mark.parametrize("diagonal", [True, False])
def test_affine_pole_system_reconstructs_complex_solution_columns(diagonal):
    rng = np.random.default_rng(721)
    matrix = 4j*np.eye(6) + rng.normal(size=(6, 6))
    rhs = rng.normal(size=(6, 3)) + 1j*rng.normal(size=(6, 3))
    slope = np.diag([1j, 0., 0., -1j, 3j, 0.])
    if not diagonal:
        slope[0, 3] = .6
    nodes = np.array([-2., -.24, .0, .65, 1.2])
    system = pole_doppler.AffinePoleSystem(matrix, slope.diagonal() if diagonal else slope, rhs)
    expected = np.linalg.solve(matrix - nodes[:, None, None] * slope,
                               np.broadcast_to(rhs, (nodes.size, *rhs.shape)))
    np.testing.assert_allclose(system.values(nodes), expected, rtol=2e-13, atol=2e-13)


def test_affine_pole_system_rejects_defective_basis_and_sampled_pole():
    with pytest.raises(np.linalg.LinAlgError, match="eigenvectors"):
        pole_doppler.AffinePoleSystem([[2., 1.], [0., 2.]], [1., 1.], [[0.], [1.]])
    system = pole_doppler.AffinePoleSystem(np.diag([2., 3.]), [1., 0.], [[2.], [3.]])
    with pytest.raises(np.linalg.LinAlgError, match="singular"):
        system.values([2.])


def test_faddeeva_matches_scipy_in_the_upper_half_plane():
    special = pytest.importorskip("scipy.special")
    rng = np.random.default_rng(7)
    z = np.concatenate([
        rng.uniform(-60, 60, 3000) + 1j * 10 ** rng.uniform(-8, 2, 3000),
        rng.uniform(-3000, 3000, 500) + 1j * 10 ** rng.uniform(-8, 0, 500),
        np.linspace(-6, 6, 601) + 0j,
    ])
    reference = special.wofz(z)
    relative = np.abs(doppler.faddeeva_upper(z) - reference) / np.abs(reference)
    assert np.max(relative) < 1e-11



def test_faddeeva_in_place_horner_repeats_the_textbook_arithmetic():
    """The in-place Horner update is a speedup only: bit-identical to ``p = p*Z + coef``."""
    def textbook(z):
        z = np.asarray(z, dtype=np.complex128)
        den = doppler._WEIDEMAN_L - 1j * z
        Z = (doppler._WEIDEMAN_L + 1j * z) / den
        p = np.zeros_like(Z)
        for coef in doppler._WEIDEMAN_A:
            p = p * Z + coef
        return 2.0 * p / den**2 + (1.0 / doppler._SQRT_PI) / den

    rng = np.random.default_rng(11)
    z = np.concatenate([rng.normal(0, s, 20000) + 1j * np.abs(rng.normal(0, t, 20000))
                        for s, t in ((1, 1), (10, 0.01), (1e3, 1e2), (1e-3, 1e-6))]
                       + [np.array([0, 1e-300j, 1e300 + 0j, 1e8 + 1e8j, 5 + 0j, -5 + 0j])])
    with np.errstate(all="ignore"):
        # One-element arrays take NumPy's scalar path; sample many of them.
        small = ([z[:n] for n in range(1, 9)] + [z[i:i + 1] for i in range(0, 80000, 997)]
                 + [z[:1].reshape(1, 1), z[:2].reshape(2, 1)])
        for value in [z, z[:80004].reshape(-1, 6)[:, ::2], z[:7].reshape(7, 1), *small]:
            got, want = doppler.faddeeva_upper(value), textbook(value)
            assert got.shape == want.shape
            assert np.ascontiguousarray(got).tobytes() == np.ascontiguousarray(want).tobytes()
        for scalar in (0.3 + 0.2j, np.complex128(2 + 1j), np.array(1.5 + 0.5j)):
            got, want = doppler.faddeeva_upper(scalar), textbook(scalar)
            assert type(got) is type(want) and got == want


def test_maxwell_resolvent_mean_matches_quadrature_in_both_half_planes():
    lam = np.array([0.4 + 0.02j, -1.7 - 0.03j, 6.0 + 0.001j, 0.1 - 0.5j])
    x = np.linspace(-14.0, 14.0, 1_400_001)
    density = np.exp(-0.5 * x**2) / math.sqrt(2.0 * math.pi)
    dx = x[1] - x[0]
    brute = np.array([np.sum(density / (value - x)) * dx for value in lam])
    # Shift/scale the Gaussian to exercise center and sigma.
    got = doppler.maxwell_resolvent_mean(2.0 * lam + 3.0, 3.0, 2.0) * 2.0
    np.testing.assert_allclose(got, brute, rtol=1e-9)


def test_voigt_profile_has_unit_area_and_gaussian_limit():
    sigma = 1.3
    x = np.linspace(-400.0, 400.0, 2_000_001)
    area = np.sum(doppler.voigt_profile(x, 0.02, sigma)) * (x[1] - x[0])
    assert abs(area - 1.0) < 1e-4          # Lorentzian wings beyond ±400 are ~3e-5
    # Gaussian limit; keep the Lorentzian wing γ/(2πx²) far below the Gaussian at 6σ.
    core_x = np.linspace(-6.0 * sigma, 6.0 * sigma, 241)
    gauss = np.exp(-0.5 * (core_x / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi))
    # Weideman's expansion has a ~1e-14 absolute floor on Re w in the far wing.
    np.testing.assert_allclose(doppler.voigt_profile(core_x, 1e-14, sigma), gauss,
                               rtol=1e-6, atol=1e-13)


def test_voigt_profile_matches_scipy():
    special = pytest.importorskip("scipy.special")
    x = np.linspace(-80.0, 80.0, 4001)
    for gamma_fwhm, sigma in ((0.02, 1.3), (1.0, 0.4), (5.0, 2.0)):
        np.testing.assert_allclose(
            doppler.voigt_profile(x, gamma_fwhm, sigma),
            special.voigt_profile(x, sigma, 0.5 * gamma_fwhm), rtol=1e-8, atol=1e-15)


def test_cubic_spline_matches_scipy_not_a_knot():
    interpolate = pytest.importorskip("scipy.interpolate")
    rng = np.random.default_rng(11)
    x = np.sort(rng.uniform(0.0, 10.0, 29))
    x[0], x[-1] = 0.0, 10.0
    y = rng.standard_normal((29, 3)) + 1j * rng.standard_normal((29, 3))
    q = np.linspace(0.0, 10.0, 777)
    reference = (interpolate.CubicSpline(x, y.real)(q)
                 + 1j * interpolate.CubicSpline(x, y.imag)(q))
    np.testing.assert_allclose(adaptive_scan.cubic_spline(x, y, q), reference,
                               rtol=0, atol=1e-11)


def test_cubic_spline_reproduces_cubics_and_its_nodes():
    x = np.array([-2.0, -1.1, 0.0, 0.3, 1.7, 2.5, 4.0])
    f = lambda t: (1.0 - 2.0 * t + 0.5 * t**2 - 0.1 * t**3) * (1.0 + 0.5j)
    q = np.linspace(-2.0, 4.0, 101)
    np.testing.assert_allclose(adaptive_scan.cubic_spline(x, f(x), q), f(q),
                               rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(adaptive_scan.cubic_spline(x, f(x), x), f(x), atol=1e-13)


def test_refine_scan_nodes_concentrates_on_a_sharp_feature():
    x = np.linspace(-1.0, 1.0, 401)
    f = 1.0 / (x - 0.3137 + 0.004j)
    known = {}

    def solve(rows):
        for r in rows:
            known[int(r)] = f[int(r)]

    def disagrees(nodes, candidates):
        predicted = adaptive_scan.cubic_spline(
            x[nodes], np.array([known[int(n)] for n in nodes]), x[candidates])
        return np.abs(predicted - f[candidates]) > 1e-2 * np.abs(f[candidates]) + 1.0

    nodes, rounds = adaptive_scan.refine_scan_nodes(401, solve, disagrees, start_stride=32)
    assert nodes[0] == 0 and nodes[-1] == 400
    assert set(known) == set(int(n) for n in nodes)
    assert nodes.size < 120 and rounds >= 3
    spacing = np.diff(x[nodes])
    near = np.abs(x[nodes][:-1] - 0.3137) < 0.02
    assert spacing[near].max() < spacing.max()           # refinement went to the pole
    full = adaptive_scan.cubic_spline(x[nodes], f[nodes], x)
    assert np.max(np.abs(full - f)) < 0.05 * np.max(np.abs(f))


def test_initial_scan_nodes_match_the_index_stride_on_a_uniform_axis():
    x = np.linspace(-0.55, 0.55, 401)
    assert adaptive_scan.initial_scan_nodes(401, 32, x) == adaptive_scan.initial_scan_nodes(401, 32)
    assert adaptive_scan.initial_scan_nodes(401, 32)[-2:] == [384, 400]


def test_initial_scan_nodes_keep_every_point_of_a_coarse_stretch():
    coarse = np.linspace(-8.0, 12.0, 301)
    fine = np.linspace(1.0 - 0.08, 1.0 + 0.08, 401)
    x = np.unique(np.concatenate((coarse, fine)))
    nodes = np.asarray(adaptive_scan.initial_scan_nodes(x.size, 32, x))
    fine_step = 0.16 / 400
    assert nodes[0] == 0 and nodes[-1] == x.size - 1
    gaps = np.diff(x[nodes])
    adjacent = np.diff(nodes) == 1                         # a coarse step cannot be split
    assert np.all(adjacent | (gaps <= 32 * fine_step * (1 + 1e-6)))
    outside = np.flatnonzero(np.abs(x - 1.0) > 0.08 + 1e-12)
    assert set(outside) <= set(nodes)                      # every coarse sample is solved
    inside = nodes[np.abs(x[nodes] - 1.0) < 0.08]
    assert 5 < inside.size < 40                            # the dense window still refines


def test_initial_scan_nodes_ignore_an_isolated_near_duplicate():
    x = np.linspace(0.0, 1.0, 401)
    crowded = np.sort(np.append(x, x[200] + 1e-9))
    uniform = adaptive_scan.initial_scan_nodes(x.size, 32, x)
    nodes = adaptive_scan.initial_scan_nodes(crowded.size, 32, crowded)
    assert len(uniform) == 14
    assert len(nodes) <= len(uniform) + 1                  # not one node per point


def _seeded_systems(T, D_GHz, branch, order):
    Op = fwm.rabi_freq(0.6, fwm.W_PUMP)
    Os = fwm.rabi_freq(8e-6, fwm.W_PROBE)
    atom = fwm.collisional_atom(T, hyperfine.number_density(T))
    systems = fwm._seeded_pole_systems(Op, Op, Os, Os, branch, atom, (order,))
    assert systems is not None
    return Op, Os, atom, systems


@pytest.mark.parametrize("branch", (-1, 1))
@pytest.mark.parametrize("order", (2, 3))
def test_floquet_real_form_matches_the_compiled_kernel(branch, order):
    T, D = 408.15, -2.2
    Op, Os, atom, systems = _seeded_systems(T, D, branch, order)
    center = fwm.branch_center_GHz(D, branch)
    delta = fwm.two_photon_detuning_from_probe_scan(
        np.linspace(center - 0.5, center + 0.5, 5), D, branch)
    Delta = 2 * np.pi * D * 1e9
    D_eff = np.array([Delta - 1.3e9, Delta, Delta + 0.7e9])
    tables = fwm.chi_matrix_table(Op, Op, Os, Os, delta, D_eff, branch, atom=atom, n_f=order)
    for seed, columns in ((1, (0, 1)), (2, (2, 3))):
        system, reference = systems[(seed, order)]
        poles = system.residues(delta)
        for j, value in enumerate(D_eff):
            got = poles.value_at(value) / reference
            for readout, column in enumerate(columns):
                np.testing.assert_allclose(got[:, readout], tables[column][:, j], rtol=1e-9)


def test_pole_maxwell_average_is_exact_against_a_fine_velocity_grid():
    T, D, branch, order = 394.15, 0.9, -1, 3
    Op, Os, atom, systems = _seeded_systems(T, D, branch, order)
    center = fwm.branch_center_GHz(D, branch)
    delta = fwm.two_photon_detuning_from_probe_scan(
        np.array([center - 0.3, center + 0.04, center + 0.4]), D, branch)
    Delta = 2 * np.pi * D * 1e9
    sigma = fwm.K_VEC * math.sqrt(fwm.constants.KB * T / fwm.constants.MASS_85RB)
    v, w = doppler.velocity_grid(T, dv=0.5, cutoff_sigma=8.0)
    tables = fwm.chi_matrix_table(Op, Op, Os, Os, delta, Delta - fwm.K_VEC * v, branch,
                                  atom=atom, n_f=order)
    for seed, columns in ((1, (0, 1)), (2, (2, 3))):
        system, reference = systems[(seed, order)]
        exact = system.residues(delta).gaussian_mean(Delta, sigma) / reference
        for readout, column in enumerate(columns):
            np.testing.assert_allclose(exact[:, readout], tables[column] @ w, rtol=1e-8)


def test_discrete_mean_reproduces_the_interpolated_grid_average():
    T, D, branch, order = 394.15, 0.9, -1, 2
    Op, Os, atom, systems = _seeded_systems(T, D, branch, order)
    center = fwm.branch_center_GHz(D, branch)
    delta = fwm.two_photon_detuning_from_probe_scan(
        np.linspace(center - 0.5, center + 0.5, 4), D, branch)
    Delta = 2 * np.pi * D * 1e9
    v, w = doppler.velocity_grid(T, dv=25.0, cutoff_sigma=4.0)
    axis = doppler.build_Delta_eff_axis(Delta, Delta, v)
    idx_lo, frac = doppler.interpolation_weights(axis, Delta, v)
    nodes = np.zeros(axis.size)
    np.add.at(nodes, idx_lo, w * (1.0 - frac))
    np.add.at(nodes, idx_lo + 1, w * frac)
    tables = fwm.chi_matrix_table(Op, Op, Os, Os, delta, axis, branch, atom=atom, n_f=order)
    for seed, columns in ((1, (0, 1)), (2, (2, 3))):
        system, reference = systems[(seed, order)]
        mean = system.residues(delta).discrete_mean(axis, nodes) / reference
        for readout, column in enumerate(columns):
            expected = doppler.apply_doppler_average(tables[column], idx_lo, frac, w)
            np.testing.assert_allclose(mean[:, readout], expected, rtol=1e-9)


def test_numpy_fallback_matches_the_compiled_stages(monkeypatch):
    if not kernels.available():
        pytest.skip("compiled path unavailable")
    T, D, branch, order = 394.15, 0.9, 1, 3
    _, _, _, systems = _seeded_systems(T, D, branch, order)
    system, _ = systems[(2, order)]
    delta = np.linspace(-2.0e9, 2.0e9, 7)
    nodes = np.linspace(-3e9, 3e9, 301)
    weights = np.exp(-0.5 * (nodes / 1.5e9) ** 2)
    weights /= weights.sum()
    compiled = system.residues(delta).discrete_mean(nodes, weights)
    monkeypatch.setattr(kernels, "available", lambda: False)
    fallback = system.residues(delta).discrete_mean(nodes, weights)
    np.testing.assert_allclose(fallback, compiled, rtol=1e-9)


def test_affine_shift_system_validates_its_inputs():
    eye = np.eye(3)
    with pytest.raises(TypeError):
        pole_doppler.AffineShiftSystem(eye + 0j, eye, eye, np.ones(3), np.ones((1, 3)))
    with pytest.raises(ValueError):
        pole_doppler.AffineShiftSystem(eye, eye, np.zeros((3, 3)), np.ones(3), np.ones((1, 3)))
    with pytest.raises(TypeError):
        pole_doppler.ShiftInvertSystem(eye + 0j, eye, eye, np.ones(3), np.ones((1, 3)))
    with pytest.raises(ValueError):
        pole_doppler.ShiftInvertSystem(eye, eye, np.zeros((3, 3)), np.ones(3), np.ones((1, 3)))


def _damped_shift_system(rng, n, r):
    """Real (A00 + t*A01 - D*S) x = rhs; D rotates r/2 damped coherence pairs."""
    A00 = 0.3 * rng.normal(size=(n, n)) - 2.0 * np.eye(n)
    A01 = 0.1 * rng.normal(size=(n, n))
    S = np.zeros((n, n))
    for k in range(0, r, 2):
        S[k, k + 1], S[k + 1, k] = -1.0, 1.0
    rhs = rng.normal(size=n)
    W = rng.normal(size=(2, n)) + 1j * rng.normal(size=(2, n))
    return A00, A01, S, rhs, W


def _direct(A00, A01, S, rhs, W, t, D):
    return np.array([W @ np.linalg.solve(A00 + ti * A01 - D * S, rhs) for ti in t])


def test_shift_invert_system_matches_direct_solves_and_the_schur_form():
    A00, A01, S, rhs, W = _damped_shift_system(np.random.default_rng(7), n=10, r=4)
    t = np.array([-0.5, 0.0, 0.8])
    shift = pole_doppler.ShiftInvertSystem(A00, A01, S, rhs, W).residues(t, 0.45)
    schur = pole_doppler.AffineShiftSystem(A00, A01, S, rhs, W).residues(t)
    for D in (-1.3, 0.2, 2.7):
        direct = _direct(A00, A01, S, rhs, W, t, D)
        np.testing.assert_allclose(shift.value_at(D), direct, rtol=1e-9)
        np.testing.assert_allclose(schur.value_at(D), direct, rtol=1e-9)
    np.testing.assert_allclose(shift.gaussian_mean(0.3, 1.1),
                               schur.gaussian_mean(0.3, 1.1), rtol=1e-9)


def _open_lambda(delta=0.7, omega=0.8, gamma=1.0):
    """Λ atom whose ground populations relax only through the optical coherences.

    Both ground levels decay-feed from |e> and are pumped by the same field, with no
    ground relaxation: the Doppler-free block (populations and the ground coherence)
    is singular, yet the steady state is unique and bounded in the detuning.
    """
    from gabes import core

    n = 3
    H = np.zeros((n, n), dtype=complex)
    H[1, 1] = delta
    H[0, 2] = H[2, 0] = H[1, 2] = H[2, 1] = omega / 2
    L = core.comm_super(H)
    eye = np.eye(n)
    for ground in (0, 1):
        C = np.zeros((n, n), dtype=complex)
        C[ground, 2] = np.sqrt(0.5 * gamma)
        CdC = C.conj().T @ C
        L = L + np.kron(C, C.conj()) - 0.5 * np.kron(CdC, eye) - 0.5 * np.kron(eye, CdC.T)
    projector_e = np.diag([0.0, 0.0, 1.0]).astype(complex)
    projector_g2 = np.diag([0.0, 1.0, 0.0]).astype(complex)
    U = core.hermitian_basis(n)
    Uh = U.conj().T
    A00 = (Uh @ L @ U).real
    A01 = (Uh @ core.comm_super(projector_g2) @ U).real
    S = (Uh @ core.comm_super(projector_e) @ U).real
    for A in (A00, A01, S):
        A[0] = 0.0
    A00[0, :n] = 1.0
    rhs = np.zeros(n * n)
    rhs[0] = 1.0
    W = U[[2 * n + 0, 2 * n + 1]]                 # rho_(e,g1), rho_(e,g2)
    return A00, A01, S, rhs, W


def test_shift_invert_system_needs_no_regular_doppler_free_block():
    A00, A01, S, rhs, W = _open_lambda()
    N = np.flatnonzero(~np.any(S != 0.0, axis=0))
    assert np.linalg.matrix_rank(A00[np.ix_(N, N)]) < N.size
    t = np.array([0.0, 0.5])
    poles = pole_doppler.ShiftInvertSystem(A00, A01, S, rhs, W).residues(t, 0.3)
    for D in (-3.0, -0.4, 0.0, 1.1, 5.0):
        np.testing.assert_allclose(poles.value_at(D), _direct(A00, A01, S, rhs, W, t, D),
                                   rtol=1e-9, atol=1e-12)
    nodes = np.linspace(-6.0, 6.0, 241)
    weights = np.exp(-0.5 * (nodes / 2.0) ** 2)
    weights /= weights.sum()
    expected = sum(w * _direct(A00, A01, S, rhs, W, t, D) for D, w in zip(nodes, weights))
    np.testing.assert_allclose(poles.discrete_mean(nodes, weights), expected,
                               rtol=1e-8, atol=1e-12)



def test_sparse_schur_preserves_dense_products_with_affine_null_blocks():
    a00 = np.array([[4.0, 0.0, 0.5, 0.3, 0.0],
                    [0.125, 2.0, 0.0, 0.0, 0.0],
                    [0.2, 0.7, 5.0, 0.0, 0.0],
                    [0.0, 0.0, 0.15, 3.0, 0.0],
                    [0.0, 0.0, 0.3, 0.0, 6.0]])
    a01 = np.diag([0.25, 0.125, 0.5, 0.125, 0.1])
    a01[4, 1] = 0.2
    shift = np.zeros_like(a00)
    shift[0, 2], shift[2, 0] = 1.0, -1.0
    rhs = np.array([1.0, 2.0, 3.0, 4.0, 1.25])
    readout = np.array([[1.0, 0.0, 2.0j, 0.0, 0.0], [0.0, 1.0j, 1.0, 0.0, 0.0]])
    dense = pole_doppler.AffineShiftSystem(a00, a01, shift, rhs, readout)
    sparse = pole_doppler.AffineShiftSystem(a00, a01, shift, rhs, readout, sparse_schur=True)
    scan = np.linspace(-0.4, 0.4, 9)
    counts, indices = sparse._null_blocks
    np.testing.assert_array_equal(counts, [2, 1])
    np.testing.assert_array_equal(indices[0], [0, 2])
    for expected, got in zip(dense._schur(scan), sparse._schur(scan)):
        np.testing.assert_array_equal(got, expected)
