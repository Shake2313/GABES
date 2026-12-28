"""Noise of atoms on chords: closure, positivity, limits and a direct two-time check.

The direct check shares no code with the module. It builds the propagator of a
four-level atom on a grid, forms every ``<A(t) A^dagger(t')>`` and integrates the
triangle twice.
"""
import numpy as np
import pytest
from scipy.linalg import expm
from scipy.sparse import csr_matrix

from gabes import constants, detection, fwm_spatial_noise as noise
from gabes.quantum.adjoint_noise import adjoint_port_solutions, port_kernels

GAMMA = 1.
N = 4                                  # g1, g2, e1, e2
WINDOW = 14.
SIGNS = np.array([1., -1.])


def _unit(i, j):
    m = np.zeros((N, N), complex)
    m[i, j] = 1.
    return m


# Double Lambda: the pump drives g1-e1 and g2-e2, the probe g2-e1, the conjugate g1-e2.
PUMP = _unit(0, 2)+.8*_unit(1, 3)
PORTS = np.stack([_unit(1, 2), .9*_unit(0, 3).T])    # a_probe lowers, a_conjugate^dagger raises
DETUNED = np.diag([0., 0., 1., 1.]).astype(complex)
SPLIT = np.diag([0., 4., 0., 2.]).astype(complex)
JUMPS = [np.sqrt(.5*GAMMA)*_unit(g, e) for g in (0, 1) for e in (2, 3)]+[.2*np.diag([1., 0, 0, 0])]
ENTRY = np.diag([.9, .1, 0., 0.]).astype(complex)


def _left(a):
    return np.kron(a, np.eye(N))


def _right(a):
    return np.kron(np.eye(N), a.T)


def _static():
    out = -1j*(_left(SPLIT)-_right(SPLIT))
    for c in JUMPS:
        k = c.conj().T@c
        out = out+np.kron(c, c.conj())-.5*(_left(k)+_right(k))
    return out


ATOM = noise.ChordAtom.from_operators(_static(), DETUNED, PUMP, PORTS, ENTRY)
DELTA, BEAT = 4., -4.


def _pump(t):
    return 3.*np.exp(-((t-6.)/4.)**2)*np.exp(.3j*t)


def _receivers(t, slab_of_t, slabs, modes=2, wave=(.2, -.15)):
    """HG-like profile times grating phase times slab indicator: (..., port, slab*modes*port)."""
    t = np.asarray(t)
    u = (t-6.5)/3.
    profile = np.stack([np.exp(-u*u), 1.6*u*np.exp(-u*u), (2*u*u-.5)*np.exp(-u*u)][:modes], axis=-1)
    f = np.zeros((*t.shape, 2, slabs, modes, 2), complex)
    for port in range(2):
        inside = np.asarray(slab_of_t)[..., None] == np.arange(slabs)
        f[..., port, :, :, port] = (inside[..., None]*profile[..., None, :]
                                    *np.exp(1j*wave[port]*t)[..., None, None])
    return f.reshape(*t.shape, 2, -1)


def _module(steps, slabs=3, modes=2, reverse=False, beat=BEAT, pump=_pump, window=WINDOW):
    t = np.linspace(0., window, slabs*steps+1)
    layer = np.repeat(np.arange(slabs)[::-1 if reverse else 1], steps)[:, None]*np.ones(3, int)
    x = noise.radau_times(t)
    return noise.chord_kernels(ATOM, DELTA, beat, t, pump(x), _receivers(x, layer, slabs, modes))


def _direct(points, slabs=3, modes=2):
    """The double integral over ``t>t'`` from an explicit table of two-time correlations."""
    t = np.linspace(0., WINDOW, slabs*points+1)
    h, n = t[1]-t[0], len(t)
    static = _static()+1j*DELTA*(_left(DETUNED)-_right(DETUNED))

    def generator(s):
        ham = .5*(_pump(s)*PUMP.conj().T+np.conj(_pump(s))*PUMP)
        return static-1j*(_left(ham)-_right(ham))

    # Propagators V(t_{i+1}, t_i) from fourth-order Magnus steps.
    g, propagators = np.sqrt(3.)/6., []
    for s in t[:-1]:
        a, b = generator(s+h*(.5-g)), generator(s+h*(.5+g))
        propagators.append(expm(.5*h*(a+b)+np.sqrt(3.)/12.*h*h*(b@a-a@b)))
    states = np.empty((n, N*N), complex)
    states[0] = ENTRY.reshape(-1)
    for i, v in enumerate(propagators):
        states[i+1] = v@states[i]
    readout = PORTS.swapaxes(1, 2).reshape(2, -1)
    # table[o, i, j, a, b] = <A_a(t_i) A_b^dagger(t_j)> or <A_b^dagger(t_j) A_a(t_i)>, i >= j.
    table = np.zeros((2, n, n, 2, 2), complex)
    started = np.empty((2, N*N, n, 2), complex)
    maps = np.stack([np.stack([side(a.conj().T) for a in PORTS]) for side in (_left, _right)])
    for i in range(n):
        if i:
            started[:, :, :i] = np.einsum("wv,ovjb->owjb", propagators[i-1], started[:, :, :i])
        started[:, :, i] = np.einsum("obwv,v->owb", maps, states[i])
        table[:, i, :i+1] = np.einsum("aw,owjb->ojab", readout, started[:, :, :i+1])
    table[:, np.arange(n), np.arange(n)] *= .5         # half of the diagonal belongs to the triangle
    # Trapezoid weights with one-sided receivers at the slab faces.
    layer = np.repeat(np.arange(slabs), points)
    weighted = np.zeros((n, 2, 2*slabs*modes), complex)
    weighted[:-1] += .5*h*_receivers(t[:-1], layer, slabs, modes)
    weighted[1:] += .5*h*_receivers(t[1:], layer, slabs, modes)
    weighted *= np.exp(-1j*BEAT*t)[:, None, None]
    half = np.einsum("oijab,jbd->oiad", table, weighted)
    return np.einsum("iac,oiad->ocd", weighted.conj(), half)


def _richardson(points):
    a, b, c = (_direct(points*k) for k in (1, 2, 4))
    first, second = (4*b-a)/3, (4*c-b)/3
    return (16*second-first)/15


def _relative(a, b):
    return float(np.max(np.abs(a-b))/np.max(np.abs(b)))


def _scaled(kernels, rate):
    return noise.ChordKernels(rate*kernels.response, rate*kernels.greater, rate*kernels.lesser)


def _ensemble(slabs, modes, rate, steps):
    """Three velocity classes, one of them crossing the slabs backwards."""
    total = None
    for reverse, shift, weight in ((False, 0., 1.), (True, .25, .7), (False, -.3, .5)):
        part = _scaled(_module(steps, slabs, modes, reverse, BEAT+shift), rate*weight)
        total = part if total is None else total+part
    return noise.slab_noise(total, np.ones(2*modes), np.tile(SIGNS, modes), slabs)


# Tolerances of assignment Q1 (2026-12-24), fixed before the first run.
COMMUTATOR, POSITIVE, UNIFORM, DIRECT = 1e-8, -1e-10, 1e-3, 1e-6


def test_chord_equals_direct_two_time_integration():
    kernels = _module(60)
    greater, lesser = _richardson(60)
    assert _relative(kernels.greater, greater) < DIRECT
    assert _relative(kernels.lesser, lesser) < DIRECT
    assert _relative(kernels.response, greater-lesser) < DIRECT


@pytest.mark.parametrize("slabs,rate", [(3, 1.), (6, 3.), (12, 3.)])
def test_output_commutator_and_positivity(slabs, rate):
    force = _ensemble(slabs, 2, rate, 180//slabs)
    audit = force.audit()
    solution = noise.solve_slabs(force.drive, slabs)
    out = noise.output_noise(solution, force)
    assert np.sum(np.abs(solution.transfer[::2, 0])**2) > 5          # an amplifier, not a weak limit
    assert audit["commutator"] < COMMUTATOR and out.commutator_error < COMMUTATOR
    assert min(audit["minimum_eigenvalue"]) > POSITIVE
    for ordering in (out.greater, out.lesser):
        values = np.linalg.eigvalsh(ordering)
        assert values[0] > POSITIVE*values[-1]


def test_positivity_survives_many_receivers_on_a_coarse_path():
    """72 receivers on one chord: the force matrix is singular to roundoff."""
    audit = noise.slab_noise(_module(3, 12, 3), np.ones(6), np.tile(SIGNS, 3), 12).audit()
    assert min(audit["minimum_eigenvalue"]) > POSITIVE


def test_free_propagation_keeps_the_commutator():
    force = _ensemble(4, 2, 1., 30)
    rng = np.random.default_rng(2)
    raw = rng.normal(size=(4, 4, 4))+1j*rng.normal(size=(4, 4, 4))
    # Diffraction acts within one arm.
    raw[:, ::2, 1::2] = raw[:, 1::2, ::2] = 0.
    free = np.stack([np.linalg.qr(m)[0] for m in raw])
    free[np.abs(free) < 1e-14] = 0.
    solution = noise.solve_slabs(force.drive, 4, free=free)
    assert noise.output_noise(solution, force).commutator_error < COMMUTATOR


def test_face_interpolated_drive_breaks_the_commutator():
    """Why Q2 must drive with the slab mean: linear interpolation between faces does not close."""
    slabs, channels, rate = 6, 2, 2.
    t = np.linspace(0., WINDOW, slabs*30+1)
    x = noise.radau_times(t)
    slab = _receivers(x, np.repeat(np.arange(slabs), 30)[:, None]*np.ones(3, int), slabs, 1)
    hats = np.clip(1-np.abs(x[..., None]*slabs/WINDOW-np.arange(slabs+1)), 0., None)
    faces = (hats[..., None, :, None]*_receivers(x, np.zeros(x.shape, int), 1, 1)[..., None, :]).reshape(*x.shape, 2, -1)
    n = slabs*channels
    both = _scaled(noise.chord_kernels(ATOM, DELTA, BEAT, t, _pump(x), np.concatenate((slab, faces), -1)), rate)
    force = noise.slab_noise(noise.ChordKernels(*(k[:n, :n] for k in (both.response, both.greater, both.lesser))),
                             np.ones(2), SIGNS, slabs)
    drive = -np.tile(SIGNS, slabs)[:, None]*both.response[:n, n:]
    step = np.kron(np.eye(slabs, slabs+1, 1)-np.eye(slabs, slabs+1), np.eye(channels))-drive
    solved = np.linalg.solve(step[:, channels:], np.hstack((-step[:, :channels], np.eye(n))))[-channels:]
    interpolated = noise.output_noise(noise.SlabTransfer(solved[:, :channels], solved[:, channels:]), force)
    mean = noise.output_noise(noise.solve_slabs(force.drive, slabs), force)
    assert interpolated.commutator_error > 1e-5 and mean.commutator_error < COMMUTATOR


@pytest.mark.parametrize("beat", [BEAT, 0.])
def test_dark_pump_leaves_vacuum(beat):
    force = noise.slab_noise(_scaled(_module(40, beat=beat, pump=lambda t: 0j*t), 4.), np.ones(4),
                             np.tile(SIGNS, 2), 3)
    solution = noise.solve_slabs(force.drive, 3)
    out = noise.output_noise(solution, force)
    assert np.max(np.abs(np.linalg.svd(solution.transfer)[1])) <= 1+1e-12
    assert np.linalg.norm(solution.transfer-np.eye(4)) > .03          # it absorbs
    assert np.max(np.abs(out.excess)) < 1e-12
    np.testing.assert_allclose(force.lesser[::2, ::2], 0., atol=1e-14)  # no photon leaves a dark atom


def _uniform(atom, detuning, beat, pump, duration, first):
    t, step = [0.], first
    while t[-1] < duration:
        t.append(t[-1]+step)
        step = min(1.2*step, duration/40)
    t = np.array(t)*duration/t[-1]
    x = noise.radau_times(t)
    receivers = np.zeros((*x.shape, 2, 2), complex)
    receivers[..., [0, 1], [0, 1]] = 1.
    k = noise.chord_kernels(atom, detuning, beat, t, np.full(x.shape, pump, complex), receivers)
    return tuple(m/duration for m in (k.greater+k.greater.conj().T, k.lesser+k.lesser.conj().T))


def test_long_uniform_beam_reaches_the_stationary_noise():
    pump = 1.5+.4j
    generator = ATOM.state[0]-DELTA*ATOM.state[1]+pump.real*ATOM.state[2]+pump.imag*ATOM.state[3]
    constrained = generator.copy()
    constrained[0] = np.eye(N).reshape(-1)
    rho = np.linalg.solve(constrained, np.eye(N*N)[0]).reshape(N, N)
    vectors = lambda m: m.swapaxes(-1, -2).reshape(2, -1)
    stationary = port_kernels(vectors(rho@PORTS), vectors(PORTS@rho), adjoint_port_solutions(
        generator, vectors(PORTS), np.array(BEAT), stationary=(np.eye(N).reshape(-1), rho.reshape(-1))))
    errors = []
    for duration in (1.5e5, 3e5):
        values = _uniform(ATOM, DELTA, BEAT, pump, duration, .02)
        errors.append([_relative(a, b) for a, b in zip(values, (stationary.greater, stationary.lesser))])
    assert np.max(errors[1]) < UNIFORM
    np.testing.assert_allclose(np.divide(*errors), 2., rtol=.02)      # the entry transient, 1/T


@pytest.fixture(scope="module")
def crossing():
    """One 85Rb atom, 24 states, through a Gaussian pump in 6 us; three slabs, two modes."""
    temperature, flight, steps = 380., 6e-6, 60
    t = np.linspace(0., flight, 3*steps+1)
    x = noise.radau_times(t)

    def envelopes(times, layer):
        scaled = (times/flight-.5)*WINDOW/2.2+6.5
        return _receivers(scaled, layer, 3, wave=(.4, -.3))

    pump = lambda s: 2*np.pi*250e6*np.exp(-((s/flight-.5)*3.75)**2)
    layer = np.repeat(np.arange(3), steps)
    data = dict(temperature=temperature, time=t, stage_pump=pump(x).astype(complex), face_pump=pump(t).astype(complex),
                detuning=2*np.pi*.9e9, beat=-constants.OMEGA_HF+2*np.pi*8e6,
                stage=envelopes(x, layer[:, None]*np.ones(3, int)), face=envelopes(t, np.r_[0, layer]))
    data["kernels"] = noise.chord_kernels(noise.ChordAtom.zeeman24(temperature), data["detuning"], data["beat"],
                                          t, data["stage_pump"], data["stage"])
    return data


def test_24_state_response_is_the_spatial_gain_response(crossing):
    fast = pytest.importorskip("gabes.fwm_spatial_atom_fast")
    if not fast.NUMBA_AVAILABLE:
        pytest.skip("compiled gain response unavailable")
    history = fast.evolve_atom(crossing["temperature"], crossing["detuning"], crossing["beat"], crossing["time"],
                               crossing["face_pump"], crossing["face"],
                               stage_samples=(crossing["stage_pump"], crossing["stage"]))
    gain = np.einsum("n,i,nipa,nipb->ab", np.diff(crossing["time"]), fast.RADAU_WEIGHTS,
                     crossing["stage"].conj(), history.stage_weak_polarization)
    assert _relative(-.5j*crossing["kernels"].response, gain) < 1e-11


def test_24_state_chord_closes_and_is_positive(crossing):
    force = noise.slab_noise(_scaled(crossing["kernels"], 3e13), np.ones(4), np.tile(SIGNS, 2), 3)
    audit = force.audit()
    out = noise.output_noise(noise.solve_slabs(force.drive, 3), force)
    assert audit["commutator"] < COMMUTATOR and out.commutator_error < COMMUTATOR
    assert min(audit["minimum_eigenvalue"]) > POSITIVE


@pytest.mark.parametrize("mode", ("hyperfine_secular", "global_polarization"))
def test_24_state_long_uniform_beam_reaches_the_stationary_noise(mode):
    from gabes import fwm_zeeman_noise, fwm_zeeman_response
    from gabes.quantum.contracts import AnalysisFrequencyAxis
    temperature, pump, detuning, two_photon = 380., 2*np.pi*250e6, 2*np.pi*.9e9, 2*np.pi*8e6
    prepared = fwm_zeeman_response.prepare_pump(pump, [detuning], T=temperature, transit_rate=1e-3,
                                                emission_mode=mode)
    stationary = fwm_zeeman_noise.atomic_port_kernels(
        prepared, two_photon, AnalysisFrequencyAxis([0.]), temperature_K=temperature).kernels
    values = _uniform(noise.ChordAtom.zeeman24(temperature, emission_mode=mode), detuning,
                      two_photon-constants.OMEGA_HF, pump, .1, 1e-10)
    for value, limit in zip(values, (stationary.greater[0], stationary.lesser[0])):
        assert _relative(value, limit) < UNIFORM


def test_one_receiver_replaces_the_matrix_for_one_detector():
    """``S`` of the law from the full covariance and from a single extra column."""
    force = _scaled(_module(60), 1.5)
    channels = np.tile(SIGNS, 2)
    slab = noise.slab_noise(force, np.ones(4), channels, 3)
    solution = noise.solve_slabs(slab.drive, 3)
    out = noise.output_noise(solution, slab)
    carrier = solution.transfer[:, 0]                      # seed in the first probe mode
    weights, eta = channels*carrier, np.tile([.9, .8], 2)
    law = detection.squeezing_ratio(out.excess, weights, eta)
    u = eta*weights
    layer = np.repeat(np.arange(3), 60)[:, None]*np.ones(3, int)
    t = np.linspace(0., WINDOW, 181)
    x = noise.radau_times(t)
    column = noise.detected_receiver(solution, u, _receivers(x, layer, 3, 2)*np.tile(channels, 3))
    single = _scaled(noise.chord_kernels(ATOM, DELTA, BEAT, t, _pump(x), column), 1.5)
    greater = 2*single.greater[0, 0].real
    # The other ordering follows from the exact commutator, without a second column.
    through = solution.transfer.conj().T@u
    lesser = greater-(u.conj()@(channels*u)-through.conj()@(channels*through)).real
    excess = .5*(greater+lesser)+.5*np.vdot(through, through).real-.5*np.vdot(u, u).real
    shot = np.sum(eta*np.abs(weights)**2)
    assert 1+2*excess/shot == pytest.approx(law, rel=1e-10)
    assert law > 0


def test_invalid_inputs_are_refused():
    t = np.linspace(0., 1., 4)
    x = noise.radau_times(t)
    with pytest.raises(ValueError, match="receivers"):
        noise.chord_kernels(ATOM, 0., 0., t, _pump(x), np.zeros((3, 3, 1, 2)))
    with pytest.raises(ValueError, match="increase"):
        noise.radau_times([0., 1., 1.])
    with pytest.raises(ValueError, match="slab"):
        noise.slab_noise(_module(4), np.ones(3), np.ones(3), 3)
    with pytest.raises(ValueError, match="unitary"):
        noise.solve_slabs(np.zeros((4, 4)), 2, free=2*np.stack([np.eye(2)]*2))


# --- Optical planes, one detector and atom-number noise -------------------------

def _toy_planes(size=8, slabs=2, edge=None):
    """Random unit-modulus half steps that differ between the arms."""
    q = 2*np.pi*np.fft.fftfreq(size)
    phase = .15*(q[:, None]**2+q**2)
    half = np.stack((np.exp(-1j*(phase+.2*q)), np.exp(1j*(phase-.3*q))), axis=-1)
    return noise.WeakPlanes(half, slabs, edge)


def _toy_chords(size=8, slabs=2, rate=2.):
    """Four-level atoms on straight lines, bilinear between plane points, both directions in z."""
    chords, steps = [], 12
    for start, stop, backward in (((1.2, 2.1), (6.3, 4.4), False), ((5.7, .8), (2.2, 6.6), True),
                                  ((3.1, 6.2), (4.4, 1.3), False)):
        t = np.linspace(0., WINDOW, slabs*steps+1)
        x = noise.radau_times(t)
        u = (x/WINDOW)[..., None]
        xy = (np.array(start)*(1-u)+np.array(stop)*u).reshape(-1, 2)
        layer = np.repeat(np.repeat(np.arange(slabs)[::-1 if backward else 1], steps), 3)
        low = xy.astype(int)
        part = xy-low
        gather = np.zeros((len(xy), 2, slabs, size, size, 2), complex)
        rows = np.arange(len(xy))
        for arm, wave in enumerate((.2, -.15)):
            for i, j in np.ndindex(2, 2):
                gather[rows, arm, layer, low[:, 1]+j, low[:, 0]+i, arm] = (
                    np.abs(1-i-part[:, 0])*np.abs(1-j-part[:, 1])*np.exp(1j*wave*x.ravel()))
        chords.append(noise.Chord(ATOM, DELTA, BEAT, t, _pump(x), rate, csr_matrix(gather.reshape(2*len(xy), -1))))
    return chords


def _toy_field(size=8, seed=4):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(size, size, 2))+1j*rng.normal(size=(size, size, 2))


def test_transposed_march_is_the_adjoint_of_the_gain_response():
    c = _toy_chords()[1]
    rng = np.random.default_rng(2)
    f, g = (rng.normal(size=(24, 3, 2))+1j*rng.normal(size=(24, 3, 2)) for _ in range(2))
    forward = np.sum(c.rule*f.conj()*c.respond(g))
    assert abs(np.sum(c.rule*c.respond_adjoint(f).conj()*g)-forward) < 1e-13*abs(forward)
    both = np.stack((f, g), axis=-1)
    kernels = noise.chord_kernels(ATOM, DELTA, BEAT, c.time_s, c.pump_rabi_rad_s, both)
    assert abs(kernels.response[0, 1]-forward) < 1e-13*abs(forward)


def test_one_detector_on_planes_equals_the_full_receiver_matrix():
    planes, chords = _toy_planes(), _toy_chords()
    entrance = np.zeros((8, 8, 2), complex)
    entrance[2:6, 2:6, 0] = 3.
    mean, out = noise.weak_solution(planes, chords, entrance)
    arms = np.sum(abs(out)**2, axis=(0, 1))/np.sum(abs(entrance)**2)
    assert arms[1] > .05 and abs(arms[0]-1) > .05                  # a real gain, not free light
    u = out*[1., -1.]
    one = noise.detector_noise(planes, chords, u)
    assert abs(one.commutator_error) < 1e-10

    # Every plane point as a receiver; the kick enters at the slab entrance there.
    total = None
    for c in chords:
        k = noise.chord_kernels(ATOM, DELTA, BEAT, c.time_s, c.pump_rabi_rad_s,
                                c.gather.toarray().reshape(24, 3, 2, -1))
        k = noise.ChordKernels(c.rate_hz*k.response, c.rate_hz*k.greater, c.rate_hz*k.lesser)
        total = k if total is None else total+k
    signs = np.tile(SIGNS, 64)
    force = noise.slab_noise(total, np.ones(128), signs, 2)
    unit = np.eye(128).reshape(128, 8, 8, 2)
    half = np.stack([np.fft.ifft2(np.fft.fft2(e, axes=(0, 1))*planes.half, axes=(0, 1)).ravel() for e in unit], axis=1)
    frame = np.kron(np.eye(2), half)
    moved = [frame.conj().T@m@frame for m in (force.drive, force.greater, force.lesser)]
    solution = noise.solve_slabs(moved[0], 2, free=np.stack((half@half,)*2))
    full = noise.output_noise(solution, noise.SlabNoise(*moved, signs, 2))
    assembled = noise.detector_noise(planes, chords, u, drive_adjoint=lambda m: force.drive.conj().T@m)
    assert assembled.greater == pytest.approx(one.greater, rel=1e-10)
    v = u.ravel()
    np.testing.assert_allclose((solution.transfer@entrance.ravel()).reshape(8, 8, 2), out, atol=1e-10)
    assert one.greater == pytest.approx(np.vdot(v, full.greater@v).real, rel=1e-10)
    assert one.lesser == pytest.approx(np.vdot(v, full.lesser@v).real, rel=1e-10)
    assert noise.difference_spectrum(one, one) == pytest.approx(
        1+2*np.vdot(v, full.excess@v).real/one.flux, rel=1e-10)


def test_an_absorbing_edge_lets_in_the_vacuum_of_what_it_removes():
    r = np.hypot(*np.meshgrid(np.arange(8)-3.5, np.arange(8)-3.5))
    edge = 1-.5*np.clip((r-1.5)/3., 0, 1)
    u = _toy_field()
    found = noise.detector_noise(_toy_planes(edge=edge), _toy_chords(), u)
    assert abs(found.commutator_error) < 1e-10
    without = found.commutator_error-(found.lost[0]-found.lost[1])/found.flux
    assert found.lost.min() > .05*found.flux and abs(without) > 1e-3


def test_arrival_noise_is_the_random_sum_of_mean_pulses():
    planes, chords = _toy_planes(), _toy_chords()
    entrance = np.zeros((8, 8, 2), complex)
    entrance[2:6, 2:6, 0] = 3.
    mean, out = noise.weak_solution(planes, chords, entrance)
    mu = noise.detector_noise(planes, chords, out*[1., -1.]).receiver
    signs, expected = np.tile(SIGNS, 128), 0.
    for c in chords:
        pair = np.stack((c.sample(signs*mu), c.sample(mean)), axis=-1)
        q = noise.chord_kernels(ATOM, DELTA, BEAT, c.time_s, c.pump_rabi_rad_s, pair).response[0, 1]
        expected += c.rate_hz*(2*q.real)**2
    assert noise.arrival_noise(chords, (mu, mu), mean) == pytest.approx(expected, rel=1e-12)
    assert noise.arrival_noise(chords, (mu, mu), 2*mean) == pytest.approx(4*expected, rel=1e-12)
    assert noise.arrival_noise(chords, (mu, mu), mean, 200.) < 1e-2*expected


@pytest.mark.parametrize("order", (None, 1))
def test_chords_of_the_gain_material(order):
    """The present Material supplies the paths; its own source fixes sign and units."""
    pytest.importorskip("numba")
    from gabes.fwm_spatial_beams import beam_field
    from gabes.fwm_spatial_chords import cylinder_importance_paths
    from gabes.fwm_spatial_contracts import comparison_setup
    from gabes.fwm_spatial_global_solve import _cell_group
    from gabes.fwm_spatial_history import path_response
    from gabes.fwm_spatial_local import _Material
    from gabes.paraxial import ParaxialGrid
    setup, slabs = comparison_setup("Sim", radius_m=1e-3), 2
    grid, z = ParaxialGrid.square(.0024, 48 if order else 192), np.linspace(0, setup.cell.length_m, slabs+1)
    rays = cylinder_importance_paths(setup.cell, setup.temperature_k, n_paths=2, seed=3)
    material = _Material(setup, grid, z, (_cell_group(setup, rays),), 12, path_response, "radau5", order)
    pump = np.stack([beam_field(setup.pump, grid, v, setup.wavelengths_m[0], setup.pump_power_w) for v in z])
    chords = list(noise.material_chords(material, pump))
    planes = noise.WeakPlanes.of(setup, grid, slabs, basis=material.basis)
    x, y = np.meshgrid(grid.x_m, grid.y_m)
    field = np.exp(-(x**2+y**2)/3e-4**2)[..., None]*np.array([1., .4j])
    root = np.sqrt(constants.HBAR*constants.C_LIGHT*2*np.pi/setup.wavelengths_m[1:])
    flux = field*np.sqrt(grid.pixel_area_m2)/root
    kicks = noise.chord_drive(chords, np.tile(planes._project(flux), slabs))
    weak = np.zeros((slabs+1, *grid.shape, 2, 2), complex)
    weak[..., 0] = field
    source = material(pump, weak)[..., 0]*z[1]*np.sqrt(grid.pixel_area_m2)/root
    ours = np.stack([planes._lift(k) for k in kicks.reshape(slabs, -1)])
    if order is None:                                   # nearest-pixel collection there, bilinear here
        weight = np.exp(-(x**2+y**2)/4e-4**2)
        ours, source = (np.einsum("yx,syxa->sa", weight, a) for a in (ours, source))
        assert np.max(abs(ours-source)) < 1e-2*np.max(abs(source))
        bilinear = chords[0].gather@np.tile(np.stack((x+2*y,)*2, axis=-1).ravel(), slabs)
        xyz = rays.paths[0].at(np.minimum(noise.radau_times(chords[0].time_s), rays.paths[0].duration_s))
        unit = abs(chords[0].gather)@np.ones(slabs*x.size*2)
        np.testing.assert_allclose(abs(bilinear), abs(xyz[..., 0]+2*xyz[..., 1]).repeat(2)*unit, atol=1e-12*unit.max())
    else:
        assert np.max(abs(ours-source)) < 1e-10*np.max(abs(source))


def test_plane_inputs_are_checked():
    with pytest.raises(ValueError, match="unit-modulus"):
        noise.WeakPlanes(np.full((8, 8, 2), .5), 2)
    with pytest.raises(ValueError, match="edge"):
        _toy_planes(edge=np.full((8, 8), 1.1))


# --- Second order in the seed --------------------------------------------------

SEED_COUPLING_1UW = constants.rabi_freq(1e-6, 330e-6)/(2*constants.GAMMA)     # on the axis, in Gamma
HOP = np.diag([0., 1., 0., 1.]).astype(complex)                               # harmonic of the beat
FOUR = np.concatenate((PORTS, PORTS.conj().swapaxes(1, 2)))


def _sim_like():
    """A double Lambda with the hyperfine splitting, detuning, decay and pump of the Sim point."""
    split = np.diag([0., constants.OMEGA_HF/constants.GAMMA, 0., 0.])
    out = -1j*(_left(split)-_right(split))
    jumps = [np.sqrt(.5)*_unit(g, e) for g in (0, 1) for e in (2, 3)]
    jumps += [.01463*_unit(0, 0), .01463*_unit(1, 1), .33487*(_unit(2, 2)+_unit(3, 3))]
    for c in jumps:
        k = c.conj().T@c
        out = out+np.kron(c, c.conj())-.5*(_left(k)+_right(k))
    return out


SIM_LIKE = noise.ChordAtom.from_operators(_sim_like(), DETUNED, _unit(0, 2)+_unit(1, 3), PORTS, ENTRY)


def _seeded_case(delta_mhz=None):
    """Generators, port scale, entry, detuning, beat, times, pump and Gaussian seed profile.

    With a two-photon detuning, an atom at 300 m/s passes the Sim beams 0.1 mm off
    their axis. Without one, the toy atom of the tests above.
    """
    if delta_mhz is None:
        t, scale = np.linspace(0., 20., 121), 1.
        static, entry, detuning, beat, peak = ATOM.state, ENTRY, DELTA, BEAT, 3.
    else:
        t, scale = np.linspace(0., 4e-6*constants.GAMMA, 1001), 3**-.5
        static, entry, detuning = SIM_LIKE.state, np.diag([5/12, 7/12, 0., 0.])+0j, 1.8e9*np.pi/constants.GAMMA
        beat = (-constants.OMEGA_HF+2e6*np.pi*delta_mhz)/constants.GAMMA
        peak = 3**-.5*constants.rabi_freq(.6, 530e-6)/constants.GAMMA
    x = noise.radau_times(t)
    if delta_mhz is None:
        u = x/t[-1]-.5
        return static, scale, entry, detuning, beat, t, peak*np.exp(-(u/.33)**2)+0j, np.exp(-(u/.29)**2)
    r2 = (300.*(x-t[-1]/2)/constants.GAMMA)**2+1e-8
    return static, scale, entry, detuning, beat, t, peak*np.exp(-r2/530e-6**2)+0j, np.exp(-r2/330e-6**2)


def _full_seed(case, coupling, detector):
    """Seed to all orders in the frame of the beat: photocurrent moment and mean pulse."""
    static, scale, entry, detuning, beat, t, pump, profile = case
    _, by_detuning, by_x, by_y = static
    static = static[0]-detuning*by_detuning-1j*beat*(_left(HOP)-_right(HOP))
    seed = sum(e*(_left(a.conj().T)-_right(a.conj().T))-np.conj(e)*(_left(a)-_right(a))
               for a, e in zip(scale*PORTS, coupling))
    rho, z = entry.reshape(-1).astype(complex), np.zeros(16, complex)
    moment = mean = 0j
    for step, h in enumerate(np.diff(t)):
        system, orders, traces = np.eye(48, dtype=complex), [], []
        for j in range(3):
            om = pump[step, j]
            generator = static+om.real*by_x+om.imag*by_y+profile[step, j]*seed
            for i in range(3):
                system[16*i:16*i+16, 16*j:16*j+16] -= h*noise._TABLEAU[i, j]*generator
            current = np.tensordot(detector[step, j], scale*FOUR, axes=1)
            orders.append(.5*(_left(current.conj().T)+_right(current.conj().T)))
            traces.append(current.T.reshape(-1))
        states = np.linalg.solve(system, np.tile(rho, 3)).reshape(3, 16)
        source = noise._TABLEAU@np.stack([o@r for o, r in zip(orders, states)])
        lines = np.linalg.solve(system, np.tile(z, 3)+h*source.ravel()).reshape(3, 16)
        rho, z = states[-1], lines[-1]
        for w, trace, r, y in zip(noise._WEIGHTS, traces, states, lines):
            mean += h*w*trace@r
            moment += h*w*trace@y
    return 2*moment.real, mean


def _seeded_atom(case):
    static, scale, entry = case[:3]
    group = np.array([0, 1, 0, 1])
    odd = (group[:, None] != group).ravel()
    return noise.SeededAtom.from_basis(static, scale*PORTS, entry, np.eye(16)[:, ~odd], np.eye(16)[:, odd])


def _seed_drive(coupling, profile):
    return profile[..., None]*np.concatenate((-np.conj(coupling), coupling))


def _seed_remainders(case, phase, powers):
    """Second order, and the remainder of the full change per uW, at seed powers in uW."""
    atom, (detuning, beat, t, pump, profile) = _seeded_atom(case), case[3:]
    detector = profile[..., None]*np.array([1., -.6, 1., -.6])
    unit = SEED_COUPLING_1UW*np.array([1., 0.])

    def order_two(angle):
        return noise.seed_noise(atom, detuning, beat, t, pump, detector,
                                _seed_drive(unit*np.exp(1j*angle), profile))
    x, y = (order_two(a).pulse.real for a in (0., np.pi/2))
    angle = {"0": 0., "90 deg": np.pi/2, "pulse unseen": np.arctan2(y, x)+np.pi/2}[phase]
    two = order_two(angle)
    dark, _ = _full_seed(case, 0*unit, detector)
    assert two.zeroth == pytest.approx(dark, rel=1e-9)
    if phase == "pulse unseen":
        assert abs(two.pulse) < 1e-9*np.hypot(x, y)
    found = [_full_seed(case, np.sqrt(p)*np.exp(1j*angle)*unit, detector)[0] for p in powers]
    return two, [(f-dark)/p-two.moment for f, p in zip(found, powers)]


@pytest.mark.parametrize("phase", ("0", "90 deg", "pulse unseen"))
def test_seed_second_order_against_the_full_finite_seed(phase):
    """At 1 uW within 2 % of the total change; the remainder grows as the seed power squared."""
    two, (low, high) = _seed_remainders(_seeded_case(20.), phase, (.1, 1.))
    assert abs(high) < .02*abs(two.moment)
    assert high/low == pytest.approx(10., rel=.1)


@pytest.mark.parametrize("phase", ("0", "90 deg", "pulse unseen"))
def test_on_two_photon_resonance_one_microwatt_is_beyond_two_percent(phase):
    """The order is right, but the seed itself saturates a resonant atom: 2 % holds to 0.5 uW only."""
    two, (low, high, full) = _seed_remainders(_seeded_case(30.), phase, (.05, .5, 1.))
    assert high/low == pytest.approx(10., rel=.1)
    assert abs(high) < .02*abs(two.moment) < abs(full) < .035*abs(two.moment)


def test_saturated_gain_is_the_third_order_pulse():
    case = _seeded_case()
    atom, (detuning, beat, t, pump, profile) = _seeded_atom(case), case[3:]
    detector = profile[..., None]*np.array([1., -.6j, 1., .6j])
    seed, probe = np.array([.8+.3j, .2]), np.array([.4j, -.7])
    found = noise.seed_noise(atom, detuning, beat, t, pump, detector, _seed_drive(seed, profile),
                             probing=_seed_drive(probe, profile)).gain

    def slope(size, h=1e-3):
        return (_full_seed(case, size*seed+h*probe, detector)[1]-_full_seed(case, size*seed-h*probe, detector)[1])/(2*h)
    assert abs((slope(.02)-slope(0.))/.02**2-found) < 1e-2*abs(found)


def test_24_state_seed_orders_match_the_existing_kernels():
    temperature = 380.
    atom = noise.SeededAtom.zeeman24(temperature)
    pair = noise.ChordAtom.zeeman24(temperature)
    t = np.linspace(0., 2e-6, 13)
    x = noise.radau_times(t)
    u = x/t[-1]-.5
    pump = 2*np.pi*2e8*np.exp(-(u/.3)**2)+0j
    detuning, beat = 2*np.pi*9e8, -constants.OMEGA_HF+2*np.pi*8e6
    f = np.exp(-(u/.3)**2)[..., None]*np.exp(1j*u)[..., None]*np.array([1., -.7j])
    field = -1j*2e6*np.exp(-(u/.25)**2)[..., None]*np.array([1., .3+.2j])
    arguments = (atom, detuning, beat, t, pump, np.concatenate((-1j*f.conj(), 1j*f), axis=-1),
                 np.concatenate((-field.conj(), field), axis=-1))
    seeded = noise.seed_noise(*arguments)
    k = noise.chord_kernels(pair, detuning, beat, t, pump, np.stack((f, 1j*field), axis=-1))
    assert seeded.zeroth == pytest.approx(2*(k.greater+k.lesser)[0, 0].real, rel=1e-9)
    assert seeded.pulse == pytest.approx(-2*k.response[0, 1].real, rel=1e-9)
    # Even operators at twice the beat are 6 GHz off resonance.
    harmonic = noise.seed_noise(*arguments, second_harmonic=True)
    assert harmonic.moment == pytest.approx(seeded.moment, rel=2e-2)


def test_seed_force_noise_contains_the_arrival_noise():
    planes, chords = _toy_planes(), _toy_chords()
    entrance = np.zeros((8, 8, 2), complex)
    entrance[2:6, 2:6, 0] = .01
    mean, out = noise.weak_solution(planes, chords, entrance)
    mu = noise.detector_noise(planes, chords, out*[1., -1.]).receiver
    atom = _seeded_atom((ATOM.state, 1., ENTRY))
    arrival, whole = noise.seed_force_noise(chords, atom, (mu, mu), mean, .3)
    assert arrival == pytest.approx(noise.arrival_noise(chords, (mu, mu), mean, .3), rel=1e-10)
    assert abs(whole-arrival) > .1*arrival
    with pytest.raises(ValueError, match="parity"):
        noise.SeededAtom.from_basis((_static(),), PORTS, ENTRY, np.eye(16)[:, :8], np.eye(16)[:, 8:])
