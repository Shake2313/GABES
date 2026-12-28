"""Author controls for the thermal path adapter and local disk measure."""

from dataclasses import replace

import numpy as np
import pytest

from gabes import constants, hyperfine, kernels, observables, fwm_zeeman_response as stationary
from gabes import fwm_spatial_atom_fast as radau
from gabes import fwm_spatial_beams as beams
from gabes import fwm_spatial_history as history
from gabes.fwm_spatial_contracts import LIMITS, Path, comparison_setup


SIM = comparison_setup("Sim", radius_m=.01)


def _relative(a, b):
    return np.linalg.norm(a-b)/np.linalg.norm(b)


def _free_response(setup, velocity, t):
    """Independent solution of all four undriven optical coherence groups."""
    density = hyperfine.number_density(setup.temperature_k)
    width = .5*(hyperfine.self_broadened_gamma(density) +
                constants.ground_coherence_dephasing(setup.temperature_k, density, floor=0.))
    factor = -density*3*constants.DIPOLE_D1**2/(12*constants.EPS_0*constants.HBAR)
    out = np.zeros((len(t), 2), complex)
    for j, sign in enumerate((1., -1.)):
        delta = (setup.detuning_rad_s + sign*setup.beat_rad_s
                 - setup.wavevectors_rad_m[1+j] @ velocity)
        for g in (2, 3):
            for e in (2, 3):
                det = (delta + (g == 3)*constants.OMEGA_HF
                       + (e == 2)*constants.OMEGA_EXCITED_HF)
                rise = -np.expm1((1j*det-width)*t)
                out[:, j] += factor*hyperfine.CF2[g, e]*rise/(det+1j*width)
    out[:, 1] = out[:, 1].conj()
    return out


@pytest.mark.parametrize("vz", [-83., 83.])
def test_noncollinear_moving_atom_analytic_transient(vz):
    path = Path((.0002, -.0004, .003), (171., -53., vz), 0.12e-9, .3)
    t = np.linspace(0., path.duration_s, 1025)
    drive = np.array([[.5j, .7], [1., -.2j]])
    actual = history.path_response(SIM, path, t, np.zeros_like(t),
                                   np.broadcast_to(drive, (len(t), 2, 2)))
    expected = _free_response(SIM, path.velocity_m_s, t)[:, :, None]*drive
    assert actual.diagnostics["state_valid"]
    assert not np.any(actual.pump_source)
    for i in (0, 1):
        assert _relative(actual.weak_source[:, i], expected[:, i]) < LIMITS.relative_time_step


@pytest.mark.parametrize("mode", stationary.EMISSION_MODES)
def test_pump_source_and_cross_phase_only_once(mode):
    setup = replace(SIM, emission_mode=mode)
    # Uniform 300 MHz plateau far beyond the pump relaxation time.
    t = np.r_[0., np.geomspace(3e-9, 1e-3, 256)]
    path = Path((0., 0., 0.), (0., 0., 0.), t[-1], .02)
    k = SIM.wavevectors_rad_m
    end = replace(path, position_m=(0., 0., SIM.cell.length_m), weight=.99)
    field = np.full_like(t, 2*np.pi*300e6/constants.rabi_freq(np.pi/2, 1.))
    weak = np.broadcast_to(np.eye(2), (len(t), 2, 2))
    entry = history.path_response(setup, path, t, field, weak)
    exit_ = history.path_response(setup, end, t, field, weak)
    assert entry.diagnostics["state_valid"] and exit_.diagnostics["state_valid"]
    ref = stationary.prepare_pump(2*np.pi*300e6, [SIM.detuning_rad_s], T=SIM.temperature_k,
                                  transit_rate=0., emission_mode=mode)
    full = stationary.evaluate_prepared(ref, [SIM.delta_rad_s], use_mirror_symmetry=False)
    density = hyperfine.number_density(SIM.temperature_k)
    optical = np.trace(ref.model.pump_coupling @ ref.pump_state[0])/(2*np.pi*300e6)
    expected_pump = field[0]*observables.chi_phys(optical, density, line_strength=1./3.)
    expected_weak = full.physical_chi(density)[0, 0].copy()
    expected_weak[1] = expected_weak[1].conj()
    assert _relative(entry.pump_source[-1], expected_pump) < LIMITS.relative_uniform
    assert _relative(entry.weak_source[-1], expected_weak) < LIMITS.relative_uniform
    assert entry.pump_source[-1].imag > 0.
    np.testing.assert_array_equal(entry.pump_source, exit_.pump_source)
    factor = np.exp(1j*((2*k[0]-k[1]-k[2]) @ end.position_m))
    expected = entry.weak_source[-1]*np.array([[1., factor], [factor.conjugate(), 1.]])
    assert _relative(exit_.weak_source[-1], expected) < LIMITS.pairing
    assert abs(expected[0, 1]) > 0.


def _paths(**kw):
    return beams.transverse_crossing_paths(
        SIM.pump, SIM.temperature_k, z_m=SIM.cell.length_m/2,
        wavelength_m=SIM.wavelengths_m[0], **kw)


def test_disk_local_thermal_density():
    paths = _paths(n_impact=64, n_speed=9, n_axial=12, n_azimuth=8,
                   speed_cut=6., axial_cut=4.5)
    r = paths.support_radius_m
    edges = np.linspace(-.6*r, .6*r, 4)
    occ = history.transverse_occupancy(paths, edges, edges)
    assert np.max(abs(occ-1.)) <= LIMITS.relative_occupancy
    with pytest.raises(ValueError):
        history.transverse_occupancy(paths, edges*2, edges)


def test_local_sampling_mean_and_no_renormalization():
    paths = _paths(n_impact=1, n_speed=1, n_axial=2, n_azimuth=2)
    visits = []

    def field(xyz):
        assert np.all(xyz[:, 2] == paths.z_m)
        visits.append(xyz)
        return np.full(len(xyz), .001j), None

    result = history.transverse_mean(SIM, paths, 8, field)
    assert result.weak_source is None and len(visits) == len(paths.paths)
    assert result.diagnostics["occupancy"] == paths.total_weight
    expected = 0j
    for path in paths.paths:
        t = np.linspace(0., 1., 9)*path.duration_s
        source = history.path_response(SIM, path, t, np.full(len(t), .001j))
        expected += path.weight*np.trapezoid(source.pump_source, t)/path.duration_s
    np.testing.assert_allclose(result.pump_source, expected, rtol=1e-12, atol=0)


def test_refine_thermal_velocity_and_angle_separately():
    # The characteristic function of (ks-kp)·v has a known Gaussian mean.
    # This checks the measure and kinematics before any optical solve.
    q = SIM.wavevectors_rad_m[1] - SIM.wavevectors_rad_m[0]
    sigma = constants.thermal_speed(SIM.temperature_k, constants.MASS_85RB)
    lag = 1./(np.linalg.norm(q)*sigma)
    exact = np.exp(-.5)
    def err(nv, nz, na):
        paths = _paths(n_impact=6, n_speed=nv, n_axial=nz, n_azimuth=na)
        v = np.array([p.velocity_m_s for p in paths.paths])
        weight = np.array([p.weight for p in paths.paths])
        return abs(np.sum(weight*np.exp(1j*lag*(v@q))) - exact)
    resolved = err(12, 18, 12)
    assert resolved < 2e-4
    assert resolved < min(err(4, 18, 12), err(12, 5, 12), err(12, 18, 4))


def test_input_shapes_and_span():
    path = Path((0., 0., 0.), (1., 2., 3.), 1e-6, 1.)
    with pytest.raises(ValueError):
        history.path_response(SIM, path, [0., 5e-7], [1., 1.])
    with pytest.raises(ValueError):
        history.path_response(SIM, path, [0., 1e-6], [1., 1.], [1., 1.])


def test_face_splitting_at_corners_endpoints_and_both_velocity_signs():
    edges = [-1., 0., 1.]
    forward = Path((-2., -2., 2.), (1., 1.+1e-15, -1.), 4., .4)
    t, ids = history.chord_times(forward, edges, edges, edges, steps=8)
    np.testing.assert_allclose(t, np.linspace(0., 4., 9), rtol=1e-14, atol=0.)
    np.testing.assert_array_equal(ids, [[-1]*3]*2 + [[1, 0, 0]]*2 +
                                  [[0, 1, 1]]*2 + [[-1]*3]*2)
    backward = Path((0., 1., -1.), (0., 0., 2.), 1., .4)
    t, ids = history.chord_times(backward, edges, edges, edges)
    np.testing.assert_array_equal(t, [0., .5, 1.])
    np.testing.assert_array_equal(ids, [[0, 1, 1], [1, 1, 1]])
    t, ids = history.chord_times(backward, edges, edges)
    np.testing.assert_array_equal(t, [0., 1.])
    np.testing.assert_array_equal(ids, [[1, 1]])


def test_slice_phase_keeps_pump_doppler_but_suppresses_axial_grating_motion():
    path = Path((0., 0., .004), (0., 0., 162.), 1e-6, .2)
    t = np.linspace(0., path.duration_s, 101)
    pump = 500*np.exp(-np.linspace(-4., 4., len(t))**2)
    weak = np.broadcast_to(np.eye(2), (len(t), 2, 2))
    moving = history.path_response(SIM, path, t, pump, weak)
    local = history.path_response(SIM, path, t, pump, weak, phase_z_m=0.)
    # At r=0 the change of optical wavevectors in this control has no
    # phase effect. The physical axial velocity is entirely in Delta_eff.
    detuning = SIM.detuning_rad_s - SIM.wavevectors_rad_m[0] @ path.velocity_m_s
    static = replace(path, position_m=(0., 0., 0.), velocity_m_s=(0., 0., 0.))
    ref = history.path_response(replace(SIM, detuning_rad_s=detuning), static, t, pump, weak)
    np.testing.assert_array_equal(local.pump_source, moving.pump_source)
    np.testing.assert_array_equal(local.weak_source, ref.weak_source)
    assert local.diagnostics["max_grating_step_rad"] == 0.
    assert moving.diagnostics["max_grating_step_rad"] > 0.
    assert _relative(moving.weak_source, local.weak_source) > 1e-3
    with pytest.raises(ValueError):
        history.path_response(SIM, path, t, pump, phase_z_m=np.nan)


def test_zero_axial_motion_agrees_with_slice_on_same_plane():
    path = Path((.0001, .0002, .004), (130., 73., 0.), 2e-6, .2)
    t = np.linspace(0., path.duration_s, 33)
    pump = 1j*np.exp(-np.linspace(-4., 4., len(t))**2)
    weak = np.broadcast_to(np.eye(2), (len(t), 2, 2))
    full = history.path_response(SIM, path, t, pump, weak)
    local = history.path_response(SIM, path, t, pump, weak, phase_z_m=path.position_m[2])
    np.testing.assert_array_equal(local.weak_source, full.weak_source)
    assert full.diagnostics["max_grating_step_rad"] == local.diagnostics["max_grating_step_rad"]


@pytest.mark.skipif(not kernels.NUMBA_AVAILABLE, reason="optional Radau JIT not enabled")
@pytest.mark.parametrize("slice_z", [None, .003])
def test_radau_interval_means_demodulate_before_integration(slice_z):
    path = Path((.0001, .0002, .004), (115., 35., -144.), 1e-6, .2)
    t = np.linspace(0., 1., 65)**1.2 * path.duration_s
    nodes = radau.stage_times(t)

    def envelope(age):
        x = age/path.duration_s
        p = 400.*np.exp(-32*(x-.5)**2 + 1.7j*x)
        w = np.exp(-48*(x-.4)**2 + 2j*x)[..., None, None]*np.array([[1j, .5], [-.4j, 1.]])
        return p, w

    pump, weak = envelope(t)
    ps, ws = envelope(nodes)
    full = history.path_response(SIM, path, t, pump, weak, phase_z_m=slice_z,
                                 stage_samples=(ps, ws))
    only = history.path_response(SIM, path, t, pump, phase_z_m=slice_z, stage_samples=(ps, None))
    assert only.weak_interval_mean is None and only.weak_stages is None
    assert full.pump_stages.shape == (len(t)-1, 3)
    assert full.weak_stages.shape == (len(t)-1, 3, 2, 2)
    np.testing.assert_array_equal(only.pump_stages, full.pump_stages)
    assert _relative(full.pump_stages @ radau.RADAU_WEIGHTS, full.pump_interval_mean) < 1e-12
    reduced = np.einsum('j,ijab->iab', radau.RADAU_WEIGHTS, full.weak_stages)
    assert _relative(reduced, full.weak_interval_mean) < 1e-12
    assert full.pump_interval_mean.shape == (len(t)-1,)
    assert full.weak_interval_mean.shape == (len(t)-1, 2, 2)
    np.testing.assert_array_equal(only.pump_interval_mean, full.pump_interval_mean)

    # Explicit stage-by-stage drive and readout phases, including motion
    # in z only for a full flight. The pump Doppler shift is identical.
    k0, ks, kc = SIM.wavevectors_rad_m
    xyz = path.at(nodes)
    if slice_z is not None:
        xyz[..., 2] = slice_z
    phase = np.exp(1j*np.stack([xyz @ (ks-k0), xyz @ (k0-kc)], axis=-1))[..., None]
    rabi = constants.rabi_freq(np.pi/2, 1.)
    points = path.at(t)
    if slice_z is not None:
        points[:, 2] = slice_z
    drive = weak * SIM.grating_phases(points)[:, :, None] * rabi
    atomic = radau.evolve_atom(SIM.temperature_k, SIM.detuning_rad_s-k0@path.velocity_m_s,
                               SIM.beat_rad_s, t, rabi*pump, drive,
                               stage_samples=(rabi*ps, ws*phase*rabi))
    scale = observables.chi_phys(1./rabi, hyperfine.number_density(SIM.temperature_k),
                                 line_strength=1./3.)
    assert _relative(full.pump_stages, scale * atomic.stage_pump_polarization) < 1e-12
    assert _relative(full.weak_stages, scale * atomic.stage_weak_polarization * phase.conj()) < 1e-12
    expected_p = sum(b * scale * atomic.stage_pump_polarization[:, i]
                     for i, b in enumerate(radau.RADAU_WEIGHTS))
    expected_w = sum(b * scale * atomic.stage_weak_polarization[:, i] * phase[:, i].conj()
                     for i, b in enumerate(radau.RADAU_WEIGHTS))
    assert _relative(full.pump_interval_mean, expected_p) < 1e-12
    assert _relative(full.weak_interval_mean, expected_w) < 1e-12
    assert _relative(full.weak_source[1:], scale * atomic.stage_weak_polarization[:, -1]
                     * phase[:, -1].conj()) < 1e-12


def test_default_reference_omits_interval_means_and_rejects_partial_stages():
    p = Path((0., 0., 0.), (0., 0., 0.), 1e-6, 1.)
    t = [0., p.duration_s]
    a = history.path_response(SIM, p, t, [0., 0.])
    assert a.pump_interval_mean is None and a.weak_interval_mean is None
    assert a.pump_stages is None and a.weak_stages is None
    with pytest.raises(ValueError):
        history.path_response(SIM, p, t, [0., 0.], np.zeros((2, 2, 2)),
                              stage_samples=(np.zeros((1, 3)), None))


@pytest.mark.skipif(not kernels.NUMBA_AVAILABLE, reason="optional Radau JIT not enabled")
def test_modal_source_columns_match_separate_phase_resolved_pairs():
    path = Path((.0001, -.0001, .004), (65., 70., -135.), 2e-6, .15)
    t = np.linspace(0., path.duration_s, 49)

    def fields(age):
        x = age/path.duration_s
        p = 85.*np.exp(-49*(x-.5)**2+.7j*x)
        w = np.exp(1j*x[..., None, None]*np.arange(6))*np.array([[1.], [.7j]])
        return p, w

    pump, weak = fields(t)
    p, w = fields(radau.stage_times(t))
    together = history.path_response(SIM, path, t, pump, weak, stage_samples=(p, w))
    for j in range(0, 6, 2):
        pair = history.path_response(SIM, path, t, pump, weak[..., j:j+2],
                                     stage_samples=(p, w[..., j:j+2]))
        for name in ("weak_source", "weak_stages", "weak_interval_mean"):
            np.testing.assert_allclose(getattr(together, name)[..., j:j+2],
                                       getattr(pair, name), rtol=1e-12, atol=1e-24)
    with pytest.raises(ValueError, match="two weak"):
        history.path_response(SIM, path, t, pump, weak)
    with pytest.raises(ValueError, match="matching"):
        history.path_response(SIM, path, t, pump, weak, stage_samples=(p, w[..., :1]))
    with pytest.raises(ValueError, match="ncol"):
        history.path_response(SIM, path, t, pump, weak[..., :0], stage_samples=(p, w[..., :0]))
