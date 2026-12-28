"""One atom on a chord with the seed in the mean state, dense reference."""
import numpy as np
import pytest

from gabes import constants, fwm_spatial_noise as noise, fwm_spatial_seeded as seeded
from test_fwm_spatial_noise import SEED_COUPLING_1UW, _full_seed, _seed_drive, _seeded_atom, _seeded_case

TEMPERATURE = 380.15
DETUNING = 2*np.pi*.9e9
SIDEBAND = 2*np.pi*1e6
OFF, ON = 8., 82.                    # two-photon detuning in MHz; the light shift puts resonance near 82


@pytest.fixture(scope="module")
def atom():
    return noise.SeededAtom.zeeman24(TEMPERATURE)


def _chord(steps, speed=300., offset=1e-4):
    """An atom through the Sim beams: times, stage times, pump Rabi frequency and seed profile."""
    t = np.linspace(0., 1.4e-3/speed, steps+1)
    x = noise.radau_times(t)
    r2 = (speed*(x-t[-1]/2))**2+offset**2
    return t, x, constants.rabi_freq(.6, 530e-6)*np.exp(-r2/530e-6**2)+0j, np.exp(-r2/330e-6**2)


def _seed(power_uw, profile, phase=0., conjugate=0.):
    size = constants.rabi_freq(power_uw*1e-6, 330e-6)/2
    return seeded.mean_couplings(size*profile[..., None]*np.array([np.exp(1j*phase), conjugate]))


def _beat(delta_mhz):
    return -constants.OMEGA_HF+2e6*np.pi*delta_mhz


def _moment(kernels):
    return (kernels.greater+kernels.lesser)[0, 0].real


# --- The small seed -------------------------------------------------------------

@pytest.mark.parametrize("delta_mhz", (OFF, ON))
@pytest.mark.parametrize("phase", (0., np.pi/2))
def test_second_order_is_that_of_seed_noise(atom, delta_mhz, phase):
    """Noise, saturated gain and pulse at 0.01 uW, to 1 % on and off two-photon resonance."""
    t, x, pump, profile = _chord(30)
    detector = (profile*np.exp(1j*SIDEBAND*x))[..., None]*np.array([1., -.6, 1., -.6])
    probe, unit, power = _seed(1., profile, .4, .5), _seed(1., profile, phase), .01
    order = noise.seed_noise(atom, DETUNING, _beat(delta_mhz), t, pump, detector, unit, probing=probe)
    both = np.stack((detector, probe[..., [2, 3, 0, 1]].conj()), axis=-1)
    dark, small = (seeded.seeded_kernels(atom, DETUNING, _beat(delta_mhz), t, pump, s*unit, both)
                   for s in (0., np.sqrt(power)))
    assert _moment(dark) == pytest.approx(order.zeroth, rel=1e-10)
    found = ((_moment(small)-_moment(dark))/power/order.moment, small.pulse[0]/np.sqrt(power)/order.pulse,
             (small.response-dark.response)[0, 1]/power/order.gain)
    print("small seed", delta_mhz, [abs(f-1) for f in found])
    assert max(abs(f-1) for f in found) < .01


# --- All orders in the seed -----------------------------------------------------

@pytest.mark.parametrize("delta_mhz, power", ((None, 1.), (20., 80.), (30., 8.), (30., 80.)))
def test_all_orders_against_a_static_generator(delta_mhz, power):
    """The four-level atom with every harmonic of the beat, in the frame of the beat."""
    case = _seeded_case(delta_mhz)
    detuning, beat, t, pump, profile = case[3:]
    detector = profile[..., None]*np.array([1., -.6, 1., -.6])
    coupling = np.sqrt(power)*(SEED_COUPLING_1UW if delta_mhz else .2)*np.array([1., .3+.2j])
    exact, pulse = _full_seed(case, coupling, detector)
    dark, _ = _full_seed(case, 0*coupling, detector)
    found = seeded.seeded_kernels(_seeded_atom(case), detuning, beat, t, pump, _seed_drive(coupling, profile),
                                  detector[..., None], second_harmonic=delta_mhz is None)
    # The toy atom has a small beat, so its harmonics must be kept; there are more than two.
    limit = .05 if delta_mhz is None else 2e-3
    print("all orders", delta_mhz, power, (_moment(found)-exact)/(exact-dark), abs(found.pulse[0]-pulse)/abs(pulse))
    assert abs(_moment(found)-exact) < limit*abs(exact-dark)
    assert abs(found.pulse[0]-pulse) < limit*abs(pulse)


def test_even_harmonics_of_the_beat_are_negligible(atom):
    t, x, pump, profile = _chord(24)
    detector = (profile*np.exp(1j*SIDEBAND*x))[..., None, None]*np.array([1., -.6, 1., -.6])[:, None]
    arguments = atom, DETUNING, _beat(OFF), t, pump, _seed(8., profile, .4, .5), detector
    without, kept = (seeded.seeded_kernels(*arguments, second_harmonic=k) for k in (False, True))
    assert _moment(kept) == pytest.approx(_moment(without), rel=5e-3)
    assert abs(kept.pulse[0]/without.pulse[0]-1) < 1e-3


# --- The output commutator with the seed on -------------------------------------

def _paired_slabs(atom, delta_mhz, power, rate, steps=16, slabs=2):
    """Forward and backward chords through two slabs; rows (slab, (s, c*, s*, c))."""
    total = None
    for speed, offset, back in ((300., 1e-4, False), (220., 2e-4, True)):
        t, x, pump, profile = _chord(slabs*steps, speed, offset)
        slab = np.arange(slabs*steps)//steps
        slab = slabs-1-slab if back else slab
        f = np.zeros((slabs*steps, 3, 2, 2*slabs), complex)
        for arm, wave in enumerate((1.2, 3.3)):
            f[np.arange(slabs*steps), :, arm, 2*slab+arm] = profile*np.exp(1j*wave*x/t[-1])
        mean = f[..., 0::2].sum(axis=-1)+(.5+.3j)*f[..., 1::2].sum(axis=-1)
        seed = seeded.mean_couplings(constants.rabi_freq(power*1e-6, 330e-6)/2*mean)
        k = seeded.seeded_kernels(atom, DETUNING, _beat(delta_mhz), t, pump, seed,
                                  seeded.paired_receivers(f, np.exp(1j*SIDEBAND*x)))
        k = noise.ChordKernels(rate*k.response, rate*k.greater, rate*k.lesser)
        total = k if total is None else total+k
    order = np.arange(4*slabs).reshape(2, slabs, 2).swapaxes(0, 1).ravel()
    total = noise.ChordKernels(*(m[np.ix_(order, order)] for m in (total.response, total.greater, total.lesser)))
    return noise.slab_noise(total, np.ones(4), [1., -1., -1., 1.], slabs)


@pytest.mark.parametrize("delta_mhz, rate", ((OFF, 1.5e17), (ON, 2e14)))
def test_commutator_closes_with_the_seed_on(atom, delta_mhz, rate):
    force = _paired_slabs(atom, delta_mhz, 8., rate)
    solution = noise.solve_slabs(force.drive, 2)
    out = noise.output_noise(solution, force)
    pair = np.repeat([0, 1], 2)
    cross = pair[:, None] != pair
    print("commutator", delta_mhz, out.commutator_error, "link", abs(solution.transfer[cross]).max())
    assert out.commutator_error < 1e-6 and min(force.audit()["minimum_eigenvalue"]) > -1e-12
    # The seed links the field at +W to the conjugate field at -W. Without that link nothing closes.
    assert abs(solution.transfer[cross]).max() > 1e-2
    cut = noise.solve_slabs(force.drive*(1-np.kron(np.ones((2, 2)), cross)), 2)
    assert noise.output_noise(cut, force).commutator_error > 1e-2


def test_without_a_seed_the_sidebands_are_separate(atom):
    force = _paired_slabs(atom, OFF, 0., 3e17, steps=32)
    pair = np.repeat([0, 1], 2)
    cross = np.kron(np.ones((2, 2)), pair[:, None] != pair) > 0
    for m in (force.drive, force.greater, force.lesser):
        assert abs(m[cross]).max() < 1e-12*abs(m).max()
    # One pair equals the weak kernels of the gain at the shifted beat. The two carry the phase of
    # the sideband differently, so they differ by the step error: 3e-3, 5e-4, 7e-5 at 16, 32, 64 steps.
    pair_atom, total = noise.ChordAtom.zeeman24(TEMPERATURE), 0.
    for speed, offset, back in ((300., 1e-4, False), (220., 2e-4, True)):
        t, x, pump, profile = _chord(64, speed, offset)
        f = np.stack([profile*np.exp(1j*wave*x/t[-1]) for wave in (1.2, 3.3)], axis=-1)[..., None]
        slab = np.arange(64)//32
        f = f*((slab if not back else 1-slab) == 0)[:, None, None, None]
        k = noise.chord_kernels(pair_atom, DETUNING, _beat(OFF)+SIDEBAND, t, pump, f*np.array([[1.], [0.]]))
        total += 3e17*2*k.greater[0, 0].real
    assert force.greater[0, 0].real == pytest.approx(total, rel=1e-3)


def test_inputs_are_checked(atom):
    t, x, pump, profile = _chord(2)
    seed = _seed(1., profile)
    with pytest.raises(ValueError, match="required"):
        seeded.seeded_kernels(atom, DETUNING, _beat(OFF), t, pump, seed, seed)
    with pytest.raises(ValueError, match="finite"):
        seeded.seeded_kernels(atom, DETUNING, _beat(OFF), t, pump, np.nan*seed, seed[..., None])
