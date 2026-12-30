"""Restriction, reconstruction, affine trace coordinates and lost information."""
import numpy as np
import pytest
from scipy import sparse
from scipy.linalg import block_diag

from gabes import _field_sdirk, core, field_history, fwm_zeeman_response as fwm, optical_bloch


def test_a_real_restriction_can_hide_the_axial_field_and_an_odd_source():
    # Independent field-only control, not a change to the OD quantization axis.
    atom, _, ground, excited = field_history._field_terms(
        "Rb85", "D1", (10., 0., 0.), (1., 0.), "E")
    indices, basis, ms = optical_bloch._build_pi_mirror_basis(atom)
    dual = basis.conj().T
    generator = core.comm_super(block_diag(ground, excited))
    image = generator[:, indices] @ basis
    outside = np.setdiff1d(np.arange(24**2), indices)
    np.testing.assert_array_equal(image[outside], 0.)
    restricted = core.real_operator_in_basis(generator[np.ix_(indices, indices)], basis, dual)
    # The axial field maps even coherences to odd ones within delta m = 0.
    scale = np.max(abs(image))
    assert scale > 0
    assert np.max(abs(basis @ restricted)) < 1e-14*scale
    assert np.max(abs(image[indices] - basis @ restricted)) >= .99*scale
    odd = np.diag(ms).ravel()[indices]
    np.testing.assert_allclose(dual @ odd, 0., rtol=0, atol=1e-15)
    assert abs(odd @ odd) > 0  # a readout suppressed by the projection


def test_trace_one_needs_the_affine_source_and_readout_offset():
    # Three populations with thermal replacement. Eliminate p0 using trace=1.
    initial = np.array([.25, .5, .25])
    thermal = np.array([.5, .125, .375])
    generator = thermal[:, None] * np.ones(3) - np.eye(3)
    origin = np.array([1., 0., 0.])
    u = np.array([[-1., -1.], [1., 0.], [0., 1.]])
    w = np.eye(3)[1:]
    c = np.array([.5, 1., -1.])
    np.testing.assert_array_equal(w @ u, np.eye(2))
    np.testing.assert_array_equal((u @ w) @ (u @ w), u @ w)
    a = core.real_operator_in_basis(generator, u, w)
    b = w @ generator @ origin
    z = np.linalg.solve(a, -b)
    np.testing.assert_array_equal(origin + u @ z, thermal)
    assert c @ origin + c @ u @ z == c @ thermal
    assert c @ u @ z != c @ thermal
    # The response to a trace-zero perturbation is linear. Its algebraic
    # transpose gives the same readout without reconstructing either state.
    source = w @ (initial - thermal)
    matrix = 2j*np.eye(2) - a
    row = c @ u
    direct = row @ np.linalg.solve(matrix, source)
    assert np.linalg.solve(matrix.T, row) @ source == pytest.approx(direct)
    assert np.linalg.solve(matrix.conj().T, row) @ source != pytest.approx(direct)


def test_full_and_batch_projection_preserve_layout_and_signed_zeros():
    u = core.hermitian_basis(3)
    h = np.array([[2., 1j, .5], [-1j, 0., 1.], [.5, 1., -1.]])
    op = core.comm_super(h)
    for matrix in (op, np.stack([op, np.zeros_like(op), -op])):
        expected = (u.conj().T @ matrix @ u).real
        actual = core.to_real_liouvillian(matrix, 3)
        assert (actual.dtype, actual.shape, actual.strides) == (
            expected.dtype, expected.shape, expected.strides)
        assert actual.tobytes() == expected.tobytes()


def test_checked_real_projection_rejects_imaginary_leakage_in_each_storage():
    block = _field_sdirk._DarkBlock(np.array([1.]), sparse.eye(1, format="csc"), .1)
    with pytest.raises(core.HermiticityPreservationError):
        block.inverse(.5)
    with pytest.raises(core.HermiticityPreservationError):
        core.checked_real_projection(np.ones((2, 3))*1j)
    # A bad row must not be masked by another sample's much larger scale.
    batch = np.stack([1e15*np.eye(2), (1+1j)*np.eye(2)])
    with pytest.raises(core.HermiticityPreservationError):
        core.real_operator_in_basis(batch, np.eye(2), np.eye(2))


def test_bad_generators_cannot_enter_either_pump_cache(monkeypatch):
    model = fwm.build_model()
    cache = fwm._model_pump_cache(model)
    with pytest.raises(core.HermiticityPreservationError):
        fwm._mirror_gen_cache(model, 123.25, 1j*np.eye(88), cache)

    def bad_generator(h, *, block=None):
        full = 1j*np.eye(len(h)**2)
        return full if block is None else full[np.ix_(block.rows, block.columns)]

    monkeypatch.setattr(core, "comm_super", bad_generator)
    with pytest.raises(core.HermiticityPreservationError):
        optical_bloch._pi_mirror_model.__wrapped__("Rb87", "D1")


def test_longitudinal_schur_does_not_discard_a_bad_atomic_generator(monkeypatch):
    from gabes.schemes.fwm.longitudinal import LongitudinalSeededInputs, LongitudinalSeededMedium

    inputs = LongitudinalSeededInputs(
        D_GHz=.9, delta_mhz=-8., T=362.15, L=.0004, P_pump=.12, P_probe=8e-6,
        w_pump=950e-6, w_probe=300e-6, w_conj=400e-6, angle_deg=.32,
        transit_rate=6e5, coupling_residual=1.)
    medium = LongitudinalSeededMedium(inputs, velocity_step=100., velocity_cutoff=.5,
                                      transverse_order=2, floquet_order=3)
    bad = 1j*np.eye(medium.atom.n_levels**2)
    monkeypatch.setattr(medium, "_atomic_system", lambda rabi: (bad, None, None))
    with pytest.raises(core.HermiticityPreservationError):
        medium._mean_atomic_harmonics([0., 0., 0.])
