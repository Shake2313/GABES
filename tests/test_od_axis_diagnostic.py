"""Independent controls for the OD representation experiment. No production selector."""
import numpy as np
import pytest

from gabes import beam, core, field_ballistic as fb, optical_bloch, species
from gabes_lab.tools import od_axis_diagnostic as audit


@pytest.fixture(autouse=True, scope="module")
def single_thread():
    with core.blas_single_thread():
        yield


@pytest.mark.parametrize("field", [-35., 0., 35.])
def test_lab_frame_generators_and_readout(field):
    """Compare column-vectorized complex actions, including the sign of B."""
    p = fb.FieldBallisticProbe("Rb87", "D1", 372.15,
                               field_ut=(.6*field, .8*field, 0.), jones=(.6j, .8j))
    k = p._operators(-100*species.MHZ)
    e = audit.e_axis(p, -100*species.MHZ)
    model, weights = audit.geometry(k.isotope, k.line)
    unitary = optical_bloch._pi_to_z_unitary(model, optical_bloch.jones_to_circular((1., 0.)))
    rotation = np.kron(unitary.conj(), unitary)[:, model.dm0]
    if field:
        assert not audit.eligible(p, "tensor") and not audit.eligible(p, "mirror")
        pairs = [(rotation, e)]
    else:
        # The original zero-field k solver keeps the thermally seeded parity.
        parity = (model.m_levels + (np.arange(model.n_levels) >= model.n_ground)) % 2
        rotation = rotation[np.equal.outer(parity, parity).ravel()]
        pairs = [(rotation @ audit.basis(k.isotope, k.line, mode), audit.project(e, mode)[0])
                 for mode in ("mirror", "tensor")]
    np.testing.assert_allclose(rotation[k.population_rows][:, e.population_rows], weights, atol=1e-15)
    for transform, trial in pairs:
        np.testing.assert_allclose(transform.conj().T @ transform, np.eye(transform.shape[1]), atol=3e-15)
        np.testing.assert_allclose(transform @ trial.initial, k.initial, atol=3e-15)
        np.testing.assert_allclose(k.trace @ transform, trial.trace, atol=3e-15)
        np.testing.assert_allclose(k.excited_population @ transform, trial.excited_population, atol=3e-15)
        for name in ("base", "driver"):
            x = getattr(k, name) @ transform
            y = transform @ getattr(trial, name)
            assert np.linalg.norm(x-y) < 1e-13 * np.linalg.norm(x)


def test_thermal_source_photon_balance_and_stage_reconstruction():
    grid = fb.TrajectoryGrid(48, 2, 2, 4, 4, 7)
    result = audit._case("Rb87", "D1", -100., grid, photons=True)
    for path in result["paths"].values():
        # The independent crossing evolves the full state and counts photons
        # directly. Agreement here alone cannot certify the full spectrum.
        assert path["values_m2"][1] == pytest.approx(
            result["spontaneous_and_exit_m2"], rel=2e-9, abs=0.)
        assert max(path["population_abs"]) < 1e-12
        assert max(path["trace_abs"]) < 1e-12
        assert path["split"]["above"] == 0


def test_both_stages_and_original_guard_disagreement():
    p = fb.FieldBallisticProbe("Rb85", "D1", 372.15)
    grid = fb.TrajectoryGrid(64, 2, 3, 4, 4, 7)
    inputs = (-1475.81076625 * species.MHZ, [beam.peak_intensity(500e-6, .00053)], .00053, grid)
    original, ref = audit._trial(p, "k", *inputs, retain=True)
    with pytest.raises(ArithmeticError, match="Unresolved field-history populations"):
        audit._trial(p, "E", *inputs)
    for mode in ("mirror", "tensor"):
        y, observed = audit._trial(p, mode, *inputs, retain=True)
        attempt, = observed.attempts
        assert "E_rejection" in attempt and "k_rejection" not in attempt
        assert attempt["checks"] == 2 * grid.nx * grid.nv
        assert min(attempt["minimum"]) < -1e-10 <= min(attempt["k_minimum"])
        assert len(observed.stages) == len(ref.stages)
        assert np.isfinite(y).all() and np.all(y > 0)
    with audit.k_axis_only():
        np.testing.assert_array_equal(p.cross_sections(*inputs[:3], grid=grid)[:, 0], original)
    # Since H1 the product gates this grid on the E populations and asks for a retry.
    with pytest.raises(ArithmeticError, match="Unresolved field-history populations"):
        p.cross_sections(*inputs[:3], grid=grid)


def test_unsupported_and_annular_profiles_keep_original_solver():
    p = fb.FieldBallisticProbe("Rb87", "D1", 372.15)
    for options in (dict(field_ut=(1., 0., 1.)), dict(field_ut=(0., 3., 0.)),
                    dict(jones=(1., .1j))):
        probe = fb.FieldBallisticProbe("Rb87", "D1", 372.15, **options)
        for mode in ("E", "mirror", "tensor"):
            assert not audit.eligible(probe, mode)
            assert not audit.eligible(p, mode, fixed_step=False)
    grid = fb.TrajectoryGrid(48, 1, 1, 2.5, 1.5, 2.5)
    args = (-100*species.MHZ, [0., .55, 1.3], [14., 9., 2.], [0., .6, 1.2], .00053)
    dense = fb.TrajectoryGrid(192, 1, 1, 2.5, 1.5, 2.5)
    with pytest.raises(ArithmeticError, match="Unresolved field-history populations") as rejected:
        p.radial_rates(*args, grid=grid)
    expected = p.radial_rates(*args, grid=dense)
    observed = audit.Audit("tensor")
    with observed.observe():
        with pytest.raises(ArithmeticError) as replay:
            p.radial_rates(*args, grid=grid)
        assert str(replay.value) == str(rejected.value)
        np.testing.assert_array_equal(p.radial_rates(*args, grid=dense), expected)
    assert not observed.attempts


def test_condition_failure_replays_original_k_basis(monkeypatch):
    probe = fb.FieldBallisticProbe("Rb87", "D1", 372.15)
    inputs = (-100 * species.MHZ, [1., 2.], .00053, fb.TrajectoryGrid(48, 2, 2, 4, 4, 7))
    expected, _ = audit._trial(probe, "k", *inputs)
    original = fb.linalg.get_lapack_funcs
    reduced_dim = audit.basis("Rb87", "D1", "mirror").shape[1]

    def guard(name, arrays, *args, **kwargs):
        if name == "gecon" and len(arrays[0]) == reduced_dim:
            return lambda *_: (0., 0)
        return original(name, arrays, *args, **kwargs)

    monkeypatch.setattr(fb.linalg, "get_lapack_funcs", guard)
    actual, report = audit._trial(probe, "mirror", *inputs)
    failed, recovered = report.attempts
    assert failed["fallback"] and failed["k_replay_s"] > 0
    assert recovered["replay"] == "k" and not recovered["fallback"]
    np.testing.assert_array_equal(actual, expected)


def test_cancelled_row_never_enters_cache():
    for mode in audit.MODES:
        assert audit._cancel(mode)[-1] == ("Rb85", 0, 272)


def test_tiny_transmission_and_zero_are_distinguished():
    result = audit.difference([1e-13, 1e-20, 1.], [0., 2e-20, 1.])
    assert result["above"] == 2 and result["relative"] == .5 and result["zeros"] == 1
