"""Noise spectrum of one detector on the spatial gain solution."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.linalg import expm

pytest.importorskip("numba")

from gabes import detection, fwm_spatial_noise as noise, fwm_spatial_noise_solve as solve, hyperfine
from gabes.fwm_spatial_beams import beam_field
from gabes.fwm_spatial_contracts import Beam, Path, comparison_setup
from gabes.fwm_spatial_history import _RABI_PER_FIELD, Sources
from gabes.fwm_spatial_local import Controls, _Group, _solve
from gabes.fwm_spatial_modal_operator import _orbit_samples, modal_nodes
from gabes.fwm_spatial_pump import _weak_half
from gabes.fwm_spatial_reference import Assessment, Importance, Resolution, resonance_proposal, run_reference
from gabes.paraxial import ParaxialGrid

FREQUENCIES = 2*np.pi*np.array([1e5, 1e6])
CHECKS = dict(state_valid=True, minimum_pump_eigenvalue=0., max_pump_trace_error=0.,
              max_pump_hermiticity_error=0., max_response_trace_error=0.,
              max_grating_step_rad=0., max_time_step_s=0., steps=1)


def _controls(**kw):
    return replace(Controls(40, integrator="radau5", pump_map="radial", weak_map="radial", drive="slab_mean",
                            weak_radial_order=4, azimuthal_order=1, cache_operator=True, mode_order=2,
                            boundary_tolerance=1e-3), **kw)


def _case(strata=(4, 2, 4), rotations=4, layers=4, pixels=64, **kw):
    """The 24-state atom on thermal chords. Far too coarse for a prediction."""
    setup = comparison_setup("Sim", radius_m=1.6e-3)
    chords = Importance(strata=strata, rotations=rotations, core_radii_m=(2e-4, 5e-4), background_fraction=.15,
                        axial_velocity_mixture=resonance_proposal(setup, extra_width_hz=5e7))
    return setup, Resolution(.0024, pixels, layers, 1.6e-3, (1,)*4, (1,)*4, (1,)*3, 4., _controls(**kw),
                             start="vacuum", importance=chords)


@pytest.fixture(scope="module")
def run():
    return run_reference(*_case())


@pytest.fixture(scope="module")
def spectrum(run):
    return solve.noise_spectrum(run, FREQUENCIES)


# --- 1. The commutator with real chords -----------------------------------------

def test_commutator_closes_with_real_chords(run, spectrum):
    print("commutator", abs(spectrum.commutator_error).max(), "gain", spectrum.gain)
    assert sum(spectrum.gain) > 3.                                  # a real gain, not free light
    assert abs(spectrum.commutator_error).max() < 1e-6
    assert spectrum.atomic.min() > 1e-2 and spectrum.vacuum.min() > 0
    assert spectrum.statement == "weak seed"
    np.testing.assert_allclose(spectrum.ratio, spectrum.vacuum+spectrum.atomic, atol=1e-12)


@pytest.mark.parametrize("change", (dict(weak_map="modal"), dict(pump_map="modal")))
def test_other_weak_and_pump_maps_close_too(change):
    # The modal pump takes no shared rotations.
    case = _case((2, 2, 3), 1 if "pump_map" in change else 3, 2, anderson_pump=True, **change)
    found = solve.noise_spectrum(run_reference(*case), FREQUENCIES[1])
    assert abs(found.commutator_error).max() < 1e-6 and found.atomic[0] > 0


# --- 2. No atoms ----------------------------------------------------------------

def test_no_atoms_leaves_shot_noise_and_the_seeds_own_noise(monkeypatch):
    monkeypatch.setattr(hyperfine, "number_density", lambda temperature: 1e-30)
    excess = np.array([.7, 3.])
    empty, quiet = solve.run_noise(*_case((2, 2, 2), 2, 2), FREQUENCIES)
    loud = solve.noise_spectrum(empty, FREQUENCIES, seed_excess=excess, efficiency=(.8, .6), added=.25)
    print("no atoms", abs(quiet.ratio-1).max(), abs(loud.ratio-1.25-.8*excess).max())
    np.testing.assert_allclose(quiet.ratio, 1., atol=1e-10)
    np.testing.assert_allclose(loud.ratio, 1.25+.8*excess, atol=1e-10)
    np.testing.assert_allclose(loud.loss, .2, atol=1e-10)


# --- 3. A prescribed lossless coupling ------------------------------------------

def _rings(setup, z, count=24, radius=.0016):
    x, w = np.polynomial.legendre.leggauss(count)
    return [_Group(tuple(Path((radius*(1+u)/2, 0., depth), (0., 0., 0.), 1e-6, weight*(1+u)/2)
                         for u, weight in zip(x, w)), radius, (0., 0.), np.pi*radius**2, k, 12)
            for k, depth in enumerate(.5*(z[1:]+z[:-1]))]


def _prescribed(setup, matrix):
    """The whole 2x2 generator of the photon amplitudes over the cell, the same for every atom."""
    _, ks, kc = 2*np.pi/setup.wavelengths_m
    response = matrix*np.sqrt([[1., ks/kc], [kc/ks, 1.]])/(.5j*np.array([ks, -kc])[:, None]*setup.cell.length_m)

    def evaluate(setup, path, t, pump, weak, *, stage_samples):
        p, w = stage_samples
        return Sources(0.*pump, None, CHECKS, pump_stages=0.*p, weak_stages=None if w is None else response@w)
    return evaluate


def _noiseless(setups, path, time_s, pump_stages, receivers):
    return np.zeros((2, len(setups), receivers.shape[-1]), complex)


def _two_modes(layers):
    base = comparison_setup("Sim", radius_m=.004)
    middle, straight = base.cell.length_m/2, 1.2e-3
    setup = replace(base, probe=Beam(straight, middle, middle), conjugate=Beam(straight, middle, middle))
    # J times an anti-Hermitian matrix: photons only in pairs.
    matrix = np.array([[.3j, .9-.3j], [.9+.3j, -.1j]])
    grid, z = ParaxialGrid.square(.0064, 64), np.linspace(0., setup.cell.length_m, layers+1)
    # Uniform in a disk much wider than the beams, whose diffraction in the cell is negligible.
    controls = _controls(weak_radial_order=8, azimuthal_order=0, boundary_tolerance=1e-3)
    solution = _solve(setup, grid, z, _rings(setup, z, 24, .0039), controls, response=_prescribed(setup, matrix))
    return setup, solution, controls, expm(matrix)


def test_lossless_coupling_gives_the_two_mode_value():
    setup, solution, controls, transfer = _two_modes(32)
    found = solve.noise_spectrum(solution, FREQUENCIES, controls, kernels=_noiseless)
    gain = abs(transfer[:, 0])**2
    assert gain[0]-gain[1] == pytest.approx(1., abs=1e-12) and gain[0] > 2.
    ideal = 1/(2*gain[0]-1)
    print("two modes", found.ratio-ideal, "1/(gains)", found.ratio-1/sum(found.gain), found.commutator_error.max())
    assert abs(found.commutator_error).max() < 1e-6
    np.testing.assert_allclose(found.ratio, ideal, atol=1e-4)
    # With unequal detection the one-line law on the two modes is the reference.
    eta, g = np.array([.9, .7]), .8
    lossy = solve.noise_spectrum(solution, FREQUENCIES, controls, kernels=_noiseless, efficiency=eta, balance=g)
    full = np.zeros((4, 4), complex)
    full[:2, :2] = transfer@transfer.conj().T/2                 # (a_p(W), a_c^dagger(-W))
    full[2:, 2:] = full[:2, :2].conj()
    weights = transfer[:, 0]*[1., -g]
    law = detection.squeezing_ratio(detection.excess_covariance(full), np.concatenate((weights, weights.conj())),
                                    np.tile(eta, 2))
    np.testing.assert_allclose(lossy.ratio, law, atol=1e-4)


# --- 4. The direct receiver matrix ----------------------------------------------

def test_one_detector_equals_the_direct_receiver_matrix():
    """All receivers with the reference march and dense planes, against the one-detector route."""
    analysis, controls = FREQUENCIES[1], _controls(weak_radial_order=2, steps=24, anderson_pump=True)
    setup, resolution = _case((2, 2, 3), 3, 2, 32)
    result = run_reference(setup, replace(resolution, half_width_m=.0016, controls=controls))
    solution, grid = result.solution, result.solution.grid
    eta = np.array([.9, .7])
    found = solve.noise_spectrum(result, analysis, efficiency=eta, balance=.9)
    z, nz, count, points = solution.pump.z_m, 2, 2*3, grid.x_m.size**2
    bright = solution.weak.field[-1][..., 0]*np.sqrt(setup.wavelengths_m[1:]/setup.wavelengths_m[1]*grid.pixel_area_m2)
    total = 0.
    for sign in (1, -1):
        one = replace(setup, delta_rad_s=setup.delta_rad_s+sign*analysis)
        material = solve._Material(one, grid, z, solution._pump_record.groups, 24, solve.path_response, "radau5", 2,
                                   "radial", 8)
        operator = solve.build_operator(material, solution.pump.field, controls=controls)
        atom, signs = noise.ChordAtom.zeeman24(setup.temperature_k), np.tile([1., -1.], nz*count)
        coupling, kernels = noise.photon_coupling(2*np.pi/one.wavelengths_m[1:]), None
        for path, t, ids, coords, weights, _, copies in material._segments(grouped=True):
            xyz = modal_nodes(coords, "radau5")[0]
            pump = material._pump_on_path(solution.pump.field, coords)[1]*_RABI_PER_FIELD
            where, samples, layers = (v[1:] for v in _orbit_samples(operator.basis, coords, xyz, ids[0], copies))
            rate = hyperfine.number_density(setup.temperature_k)*(z[1]-z[0])*weights[0]/t[1]/copies
            for j in range(copies):
                f = np.zeros((len(layers), 2, nz, count, 2), complex)
                for arm in range(2):
                    f[np.arange(len(layers)), arm, layers, :, arm] = (
                        samples[:, j, arm]*one.grating_phases(where[:, j])[:, arm, None])
                k = noise.chord_kernels(atom, one.detuning_rad_s-one.wavevectors_rad_m[0]@path.velocity_m_s,
                                        one.beat_rad_s, t, pump, f.reshape(-1, 3, 2, 2*nz*count))
                k = noise.ChordKernels(rate*k.response, rate*k.greater, rate*k.lesser)
                kernels = k if kernels is None else kernels+k
        force = noise.slab_noise(kernels, np.tile(coupling, count), np.tile([1., -1.], count), nz)
        profiles = operator.basis.profiles*np.sqrt(grid.pixel_area_m2)
        planes = noise.WeakPlanes(_weak_half(one, grid, z[1])[..., 0], nz, modes=np.stack((profiles,)*2, axis=-1))
        none, size = np.zeros(grid.shape+(2,), complex), 2*nz*count
        kicked = [planes.forward(none, e) for e in np.eye(size)]
        means, exits = (np.stack([np.ravel(v[i]) for v in kicked], axis=1) for i in (0, 1))
        green = exits@np.linalg.inv(np.eye(size)-force.drive@means)
        free = [planes.forward(e.reshape(none.shape), np.zeros(size)) for e in np.eye(2*points)]
        transfer = np.stack([v[1].ravel() for v in free], axis=1)
        transfer = transfer+green@force.drive@np.stack([v[0] for v in free], axis=1)
        u = (eta*bright*[1., -.9]).ravel()
        incoming = abs(u.conj()@transfer)**2
        receiver = green.conj().T@u
        ordered = force.greater if sign == 1 else force.lesser
        total += incoming[(1-sign)//2::2].sum()+np.vdot(receiver, ordered@receiver).real
    shot = np.sum(eta*abs(bright*[1., -.9])**2)
    direct = 1+(total-np.sum(abs(u)**2))/shot
    print("direct", direct-found.ratio[0])
    assert abs(found.atomic[0]) > 1e-3 and found.ratio[0] == pytest.approx(direct, abs=1e-8)


# --- 5. Seed power --------------------------------------------------------------

def test_the_ratio_does_not_depend_on_the_seed_power(run, spectrum):
    setup, resolution = _case()
    other = run_reference(replace(setup, seed_power_w=50*setup.seed_power_w), resolution)
    found = solve.noise_spectrum(other, FREQUENCIES)
    print("seed power", abs(found.ratio-spectrum.ratio).max())
    np.testing.assert_allclose(found.ratio, spectrum.ratio, atol=1e-8)


# --- Sampling, kernels, status --------------------------------------------------

def test_compiled_kernels_equal_the_reference_march(run):
    setup, atom = run.setup, noise.ChordAtom.zeeman24(run.setup.temperature_k)
    checked = []

    def both(setups, path, time_s, pump, receivers):
        fast = solve.compiled_kernels(setups, path, time_s, pump, receivers)
        for i, one in enumerate(setups):
            k = noise.chord_kernels(atom, one.detuning_rad_s-one.wavevectors_rad_m[0]@path.velocity_m_s,
                                    one.beat_rad_s, time_s, pump*_RABI_PER_FIELD, receivers[i])
            for a, b in zip(fast[:, i], (k.response, k.greater)):
                checked.append(abs(a-np.diag(b)).max()/abs(np.diag(b)).max())
        return fast
    solve.noise_spectrum(run, FREQUENCIES[1], samples=3, kernels=both)
    assert checked and max(checked) < 1e-10 and setup.temperature_k > 0


def test_sampled_chords_are_unbiased_and_their_error_is_right(run, spectrum, monkeypatch):
    """Draw many samples of recorded chord noise instead of repeating the marches."""
    stored, operators, build = {}, {}, solve.build_operator

    def built(material, pump, *, controls):
        key = material.setup.delta_rad_s
        if key not in operators:
            operators[key] = build(material, pump, controls=controls)
        return operators[key]
    monkeypatch.setattr(solve, "build_operator", built)

    def once(setups, path, time_s, pump, receivers):
        key = path.position_m+path.velocity_m_s
        if key not in stored:
            stored[key] = solve.compiled_kernels(setups, path, time_s, pump, receivers)
        return stored[key]
    pulls = []
    for seed in range(24):
        found = solve.noise_spectrum(run, FREQUENCIES[1], samples=100, sample_seed=seed, kernels=once)
        assert found.sampling_error[0] < .2*spectrum.atomic[1]
        assert found.chords_used <= 32 and found.commutator_sampling_error.min() > 0
        pulls.append((found.ratio[0]-spectrum.ratio[1])/found.sampling_error[0])
    print("pulls", np.mean(pulls), np.std(pulls))
    assert abs(np.mean(pulls)) < 1.2 and .4 < np.sqrt(np.mean(np.square(pulls))) < 1.8


def test_arm_response_and_status_are_carried(run, spectrum):
    delay = detection.delayed_arm_response(FREQUENCIES/(2*np.pi), (0., 40e-9))
    late = solve.noise_spectrum(run, FREQUENCIES, arm_response=delay)
    assert late.ratio[1]-spectrum.ratio[1] > 5*abs(late.ratio[0]-spectrum.ratio[0]) > 0
    # Only the difference of the delays counts.
    both = solve.noise_spectrum(run, FREQUENCIES, arm_response=detection.delayed_arm_response(
        FREQUENCIES/(2*np.pi), (30e-9, 70e-9)))
    np.testing.assert_allclose(both.ratio, late.ratio, atol=1e-10)
    assert run.status == spectrum.status == "UNRESOLVED" and not spectrum.resolved
    good = Assessment("RESOLVED", (), {}, False, False)
    assert solve.noise_spectrum(run, FREQUENCIES[0], status=good.status).resolved

    def broken(*args):
        out = solve.compiled_kernels(*args)
        out[0] *= 1+1e-3
        return out
    assert solve.noise_spectrum(run, FREQUENCIES[0], status="RESOLVED", kernels=broken).status == "UNRESOLVED"


def test_unsuitable_solutions_are_refused(run):
    with pytest.raises(ValueError, match="gain solution"):
        solve.noise_spectrum(None, 1.)
    with pytest.raises(ValueError, match="controls differ"):
        solve.noise_spectrum(run, 1., _controls(steps=41))
    with pytest.raises(ValueError, match="efficiencies"):
        solve.noise_spectrum(run, 1., efficiency=1.2)
    with pytest.raises(ValueError, match="arm_response"):
        solve.noise_spectrum(run, FREQUENCIES, arm_response=np.ones(2))
    linear = replace(run.solution, diagnostics=dict(run.solution.diagnostics, drive="linear"))
    with pytest.raises(ValueError, match="slab_mean"):
        solve.noise_spectrum(linear, 1., _controls(drive="linear"))
    custom = replace(run.solution, _pump_record=replace(run.solution._pump_record, response=print))
    with pytest.raises(ValueError, match="custom atomic response"):
        solve.noise_spectrum(custom, 1.)
