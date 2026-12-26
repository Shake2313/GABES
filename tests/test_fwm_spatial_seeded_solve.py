"""The finite seed on whole-cell gain solutions."""
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("numba")

from gabes import fwm_spatial_noise_solve as weak, fwm_spatial_seeded as seeded, fwm_spatial_seeded_fast as fast
from gabes import fwm_spatial_seeded_solve as solve, hyperfine
from gabes.fwm_spatial_noise import SeededAtom
from gabes.fwm_spatial_reference import run_reference
from test_fwm_spatial_moment_receivers import _moment_cell
from test_fwm_spatial_noise_solve import FREQUENCIES, _case
from test_fwm_spatial_seeded import DETUNING, OFF, ON, SIDEBAND, TEMPERATURE, _beat, _chord, _seed

SMALL = dict(strata=(2, 2, 2), rotations=2, layers=3)


@pytest.fixture(scope="module")
def run():
    return run_reference(*_case(**SMALL))


@pytest.fixture(scope="module")
def reference(run):
    return weak.noise_spectrum(run, FREQUENCIES)


@pytest.fixture(scope="module")
def spectra(run):
    return {p: solve.seeded_spectrum(run, FREQUENCIES, seed_power_w=p*1e-6) for p in (.01, 8., 80.)}


# --- One chord ------------------------------------------------------------------

@pytest.mark.parametrize("delta_mhz, speed, second_harmonic", ((OFF, 300., False), (ON, 300., True), (ON, 8., False)))
def test_compiled_chord_is_the_dense_reference(delta_mhz, speed, second_harmonic):
    """Two copies with their own seed, three receivers. The slow atom needs the Krylov solve."""
    t, x, pump, profile = _chord(12 if speed < 100 else 24, speed)
    pump = pump*np.exp(.3j*x/t[-1])
    seeds = np.stack([_seed(p, profile, .4, .5) for p in (8., 80.)], axis=-1)
    detectors = (profile*np.exp(1j*SIDEBAND*x))[..., None, None]*np.array(
        [[1., 1., 0.], [-.6, -.3j, 0.], [1., 0., .2], [-.6, 0., 1j]])
    found = fast.seeded_chord(fast.zeeman_plan(TEMPERATURE, None, second_harmonic), DETUNING, _beat(delta_mhz),
                              t, pump, seeds, np.repeat(detectors[:, :, :, None], 2, axis=3))
    drive = detectors[:, :, [2, 3, 0, 1]].conj()
    for c in range(2):
        exact = seeded.seeded_kernels(SeededAtom.zeeman24(TEMPERATURE), DETUNING, _beat(delta_mhz), t, pump,
                                      seeds[..., c], detectors, second_harmonic=second_harmonic)
        response, greater = (np.einsum("njpk,njpb->kb", a[:, :, :, c], drive) for a in (found.commuted, found.ordered))
        pulse = np.einsum("n,j,njpk,njp->k", np.diff(t), solve._RULE, detectors, found.dipoles[..., c])
        size = abs(exact.greater).max()
        print("chord", delta_mhz, speed, abs(greater-exact.greater).max()/size, found.sweeps)
        assert abs(greater-exact.greater).max() < 1e-7*size and abs(response-exact.response).max() < 1e-7*size
        assert abs(pulse-exact.pulse).max() < 1e-7*abs(exact.pulse).max()


def test_sideband_in_the_generator_is_that_in_the_detectors():
    """``i W`` in the backward march and ``exp(i W t)`` in the detectors converge to each other."""
    errors = []
    for steps in (30, 60):
        t, x, pump, profile = _chord(steps)
        seed = _seed(8., profile, .4, .5)[..., None]
        flat = profile[..., None, None, None]*np.array([1., -.6, 1., -.6])[:, None, None]
        arguments = fast.zeeman_plan(TEMPERATURE), DETUNING, _beat(OFF), t, pump, seed
        inside = fast.seeded_chord(*arguments, flat, SIDEBAND)
        turning = flat*np.exp(1j*SIDEBAND*x)[..., None, None, None]
        outside = fast.seeded_chord(*arguments, turning)
        a, b = (np.sum(c.ordered*f[:, :, [2, 3, 0, 1]].conj()).real for c, f in ((inside, flat), (outside, turning)))
        errors.append(abs(a/b-1))
    print("sideband", errors)
    assert errors[1] < 1e-3 and errors[1] < errors[0]/3


# --- The limits of the seed power -----------------------------------------------

def test_small_seed_gives_the_weak_spectrum(reference, spectra):
    found = spectra[.01]
    print("small seed", abs(found.ratio-reference.ratio).max(), found.mean.saturation)
    assert abs(found.ratio-reference.ratio).max() < 1e-3
    np.testing.assert_allclose(found.vacuum, reference.vacuum, atol=1e-5)
    np.testing.assert_allclose(found.gain, reference.gain, rtol=1e-5)
    np.testing.assert_allclose(found.mean.weak_gain, reference.gain, rtol=1e-6)


def test_slab_linear_noise_commutator_and_small_seed_limit():
    solution, controls, _ = _moment_cell()
    w = 2*np.pi*1.e6
    reference = weak.noise_spectrum(solution, w, controls)
    seeded = solve.noise_spectrum(solution, w, controls, finite_seed=True, seed_power_w=1.e-12)
    print("commutator", seeded.commutator_error)
    assert np.max(abs(seeded.commutator_error)) < 1.e-6
    assert seeded.atomic[0] > 0.
    np.testing.assert_allclose(seeded.mean.weak_gain, reference.gain, rtol=1.e-7)
    np.testing.assert_allclose(seeded.ratio, reference.ratio, rtol=1.e-5)


def test_seed_power_changes_the_result_in_proportion_at_first(reference, spectra):
    small, large = spectra[.01], spectra[8.]
    change = [s.ratio-reference.ratio for s in (small, large)]
    print("power", change, small.mean.saturation, large.mean.saturation, spectra[80.].mean.saturation)
    np.testing.assert_allclose(change[1]/change[0], 800., rtol=.1)
    np.testing.assert_allclose(np.divide(large.mean.saturation, small.mean.saturation), 800., rtol=.1)
    assert large.statement == "finite seed of 8 uW, pump given" and large.mean.residual < 1e-7


@pytest.mark.parametrize("power", (.01, 8., 80.))
def test_commutator_closes_with_the_seed_on(spectra, power):
    found = spectra[power]
    print("commutator", power, abs(found.commutator_error).max())
    assert abs(found.commutator_error).max() < 1e-6 and found.atomic.min() > 0


def test_commutator_fails_without_the_sideband_link(run, monkeypatch):
    whole = solve._chord_pass

    def cut(*args):
        out = whole(*args)
        if "adjoint" in out:
            out["adjoint"][::2, :, :, 2:] = 0.
            out["adjoint"][1::2, :, :, :2] = 0.
        return out
    monkeypatch.setattr(solve, "_chord_pass", cut)
    found = solve.seeded_spectrum(run, FREQUENCIES[1], seed_power_w=8e-5)
    print("without the link", found.commutator_error)
    assert abs(found.commutator_error).max() > 1e-4 and found.status == "UNRESOLVED"


# --- The given pump ---------------------------------------------------------------

def test_pump_response_is_that_of_a_changed_pump(run):
    """The first-order response of ln G against two solutions with other pumps.

    The step is small, since the light shift moves slow atoms through their
    narrow resonance: a step of 2e-3 is already 15 % off in this coarse cell.
    """
    solution, controls = run.solution, run.solution.diagnostics["resolution"].controls
    cell = solve._Cell(solution, controls, None, False)
    per_watt = cell.setup.wavelengths_m[1:]/(2*np.pi*solve.constants.HBAR*solve.constants.C_LIGHT)
    entrance = solution.weak.field[0][..., 0]*np.sqrt(per_watt*cell.grid.pixel_area_m2*8e-6)
    stages, step, seen = cell.pump_stages, 1e-4, []
    original = solve._pump_check
    kept = {}

    def keep(cell, mean, parts, flux):
        kept["response"] = solve._pump_response(parts, flux)
        return original(cell, mean, parts, flux)
    solve._pump_check = keep
    try:
        solve.seeded_spectrum(run, FREQUENCIES[1])
    finally:
        solve._pump_check = original
    for factor in (1+step, 1-step, np.exp(1j*step), np.exp(-1j*step)):
        cell.pump_stages = [factor*s for s in stages]
        seen.append(np.log(solve._mean_field(cell, entrance, 8e-6, 1e-10).gain))
    exact = [(seen[0]-seen[1])/(2*step), (seen[2]-seen[3])/(2*step)]
    found = kept["response"].sum(axis=(2, 3))
    print("pump response", found, exact)
    np.testing.assert_allclose(found[0], exact[0], rtol=2e-3)
    # A common phase of the pump changes no power.
    assert abs(found[1]).max() < 1e-3*abs(found[0]).max() and abs(exact[1]).max() < 1e-3*abs(exact[0]).max()


def test_pump_check_reports_and_flags(spectra, monkeypatch):
    small, large = (spectra[p].pump_check for p in (8., 80.))
    print("pump", small.polarization, small.effect, large.effect, small.power_to_arms_w)
    np.testing.assert_allclose(large.effect/small.effect, 10., rtol=.2)
    assert small.negligible and small.polarization.shape == (3,) and small.ln_gain.shape == (3, 2)
    gain = spectra[8.].gain
    assert small.power_to_arms_w == pytest.approx(8e-6*(sum(gain)-1))
    assert not replace(small, ln_gain=small.ln_gain+.01).negligible
    whole = replace(spectra[8.], status="RESOLVED")
    assert whole.resolved and not replace(whole, pump_check=replace(small, ln_gain=small.ln_gain+.01)).resolved


# --- No atoms, the option, the inputs -------------------------------------------

def test_no_atoms_leaves_shot_noise_and_the_seeds_own_noise(monkeypatch):
    monkeypatch.setattr(hyperfine, "number_density", lambda temperature: 1e-30)
    empty = run_reference(*_case((2, 2, 2), 2, 2))
    excess = np.array([.7, 3.])
    quiet = solve.seeded_spectrum(empty, FREQUENCIES)
    loud = solve.seeded_spectrum(empty, FREQUENCIES, seed_excess=excess, efficiency=(.8, .6), added=.25)
    print("no atoms", abs(quiet.ratio-1).max(), abs(loud.ratio-1.25-.8*excess).max())
    np.testing.assert_allclose(quiet.ratio, 1., atol=1e-10)
    np.testing.assert_allclose(loud.ratio, 1.25+.8*excess, atol=1e-10)


def test_weak_seed_stays_the_default(run, reference):
    found = solve.noise_spectrum(run, FREQUENCIES)
    assert type(found) is weak.NoiseSpectrum and found.statement == "weak seed"
    np.testing.assert_array_equal(found.ratio, reference.ratio)
    with pytest.raises(TypeError):
        solve.noise_spectrum(run, FREQUENCIES, seed_power_w=8e-6)


def test_inputs_are_checked(run):
    for options, match in ((dict(seed_power_w=0.), "seed power"), (dict(efficiency=1.2), "efficiencies"),
                           (dict(arm_response=np.ones(3)), "arm_response")):
        with pytest.raises(ValueError, match=match):
            solve.noise_spectrum(run, FREQUENCIES, finite_seed=True, **options)
