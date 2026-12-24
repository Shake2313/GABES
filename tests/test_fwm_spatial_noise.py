"""Noise of atoms on chords: closure, positivity, limits and a direct two-time check.

The direct check shares no code with the module. It builds the propagator of a
four-level atom on a grid, forms every ``<A(t) A^dagger(t')>`` and integrates the
triangle twice.
"""
import numpy as np
import pytest
from scipy.linalg import expm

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


def test_24_state_long_uniform_beam_reaches_the_stationary_noise():
    from gabes import fwm_zeeman_noise, fwm_zeeman_response
    from gabes.quantum.contracts import AnalysisFrequencyAxis
    temperature, pump, detuning, two_photon = 380., 2*np.pi*250e6, 2*np.pi*.9e9, 2*np.pi*8e6
    prepared = fwm_zeeman_response.prepare_pump(pump, [detuning], T=temperature, transit_rate=1e-3)
    stationary = fwm_zeeman_noise.atomic_port_kernels(
        prepared, two_photon, AnalysisFrequencyAxis([0.]), temperature_K=temperature).kernels
    values = _uniform(noise.ChordAtom.zeeman24(temperature), detuning, two_photon-constants.OMEGA_HF, pump,
                      .1, 1e-10)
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
