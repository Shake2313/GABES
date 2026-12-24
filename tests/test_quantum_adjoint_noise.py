"""One adjoint solve per port must return the same drift and ordered noise as the
reservoir-resolved operator-basis elimination (4-level pumped atom and small atoms)."""
import numpy as np
import pytest

from gabes import constants as c
from gabes.fwm_quantum import kinetic
from gabes.fwm_quantum.field import reduced_readout_operators
from gabes.fwm_quantum.inputs import ReducedPowerInputs
from gabes.fwm_quantum.model import reduced_pump_noise, reduced_pump_system
from gabes.quantum.adjoint_noise import (
    adjoint_field_generator, adjoint_port_solutions, field_generator, port_kernels)
from gabes.quantum.contracts import AnalysisFrequencyAxis, GeneratorFrequencyAxis
from gabes.quantum.diffusion import stationary_atomic_noise
from gabes.quantum.reservoirs import CollapseChannel, ExplicitReservoirs
from gabes.quantum.traveling import eliminate_atomic_noise

TWO_PI = 2*np.pi
RTOL = 1e-10


def _agree(new, old, rtol=RTOL):
    for name in ("drift", "noise_greater", "noise_lesser"):
        a, b = getattr(new, name), getattr(old, name)
        assert np.max(np.abs(a-b)) <= rtol*np.max(np.abs(b)), name


def _two_level(omega, detuning, thermal):
    down = np.array([[0, 1.], [0, 0]])
    gamma = TWO_PI*6e6
    channels = (CollapseChannel("down", np.sqrt(gamma*(1+thermal))*down, "bath", "test"),
                CollapseChannel("up", np.sqrt(gamma*thermal)*down.T, "bath", "test"),
                CollapseChannel("dephase", np.sqrt(.3*gamma)*np.diag([1., -1]), "bath", "test"))
    h = np.array([[0, omega/2], [omega/2, -detuning]], complex)
    return h, ExplicitReservoirs(2, channels), down


@pytest.mark.parametrize("thermal", [0., .4])
def test_driven_two_level_atom_including_dc_and_nonzero_port_means(thermal):
    h, reservoirs, down = _two_level(TWO_PI*9e6, TWO_PI*4e6, thermal)
    atom = stationary_atomic_noise(h, reservoirs)
    # The resonant port has a nonzero mean and frequency zero touches the zero mode of L.
    assert abs(np.trace(down@atom.stationary_state)) > .01
    axis = GeneratorFrequencyAxis(TWO_PI*np.array([-7e6, 0., 3e6]), "test")
    ops, g, signs = np.array([down, down.T]), np.array([3e3, 2e3]), [1, -1]
    args = (ops, g, signs, axis)
    kwargs = dict(linear_density_m_inverse=1e7, mode_labels=("a", "b"))
    _agree(adjoint_field_generator(atom.generator, atom.stationary_state, *args, **kwargs),
           eliminate_atomic_noise(atom, *args, **kwargs))


@pytest.mark.parametrize("detuning_GHz,transit_kHz", [(.9, 100.), (-.6, 78.), (0., 100.)])
def test_four_level_pumped_atom_matches_the_basis_elimination(detuning_GHz, transit_kHz):
    settings = dict(transit_rate_s_inverse=TWO_PI*transit_kHz*1e3)
    atom = reduced_pump_noise(TWO_PI*400e6, TWO_PI*detuning_GHz*1e9, **settings)
    axis = GeneratorFrequencyAxis(-c.OMEGA_HF+TWO_PI*np.array([-20e6, 0., 8e6, 9e6, 28e6]), "sector")
    args = (reduced_readout_operators(), np.array([2.1e2, 2.2e2]), [1, -1], axis)
    kwargs = dict(linear_density_m_inverse=2e11, mode_labels=("probe", "conjugate"))
    new = adjoint_field_generator(atom.generator, atom.stationary_state, *args, **kwargs)
    _agree(new, eliminate_atomic_noise(atom, *args, **kwargs))
    audit = new.audit(rtol=RTOL)
    assert audit["passed"] and audit["maximum_commutator_relative_residual"] < RTOL


def test_velocity_classes_of_the_kinetic_cell_match():
    inputs = ReducedPowerInputs(
        pump_power_W=.6, pump_waist_m=530e-6, number_density_m3=1e18,
        uniform_area_m2=np.pi*(330e-6)**2/2, length_m=.0125, seed_power_W=8e-6,
        one_photon_rad_s=TWO_PI*.9e9, two_photon_rad_s=TWO_PI*8e6,
        transit_rate_s_inverse=TWO_PI*100e3)
    geometry = kinetic.CarrierGeometry.vacuum_beams(inputs)
    velocities = np.array([[0, 0, v] for v in (-310., 0., 45., 420.)])
    probabilities = np.array([.2, .4, .3, .1])
    axis = AnalysisFrequencyAxis(TWO_PI*np.array([-1e6, 0., 1e6]))
    kept = kinetic.kinetic_local_field(inputs, geometry, kinetic.VelocityQuadrature(
        velocities, probabilities, "test nodes"), axis)
    ports = kinetic.kinetic_ports(inputs, geometry)
    _, ops, g, signs, labels = ports.nambu_coordinates()
    delta, beats, _ = geometry.atomic_frequencies(inputs, velocities)
    dipoles = kinetic.reduced_dipoles("uniform-zeeman-rms")
    for v in range(len(velocities)):
        h, reservoirs = reduced_pump_system(
            dipoles.pump_rabi_rad_s(.6, 530e-6), delta[v], transit_rate_s_inverse=TWO_PI*100e3,
            transition_scales=dipoles.transition_scales)
        ids = [0, 3]
        new = adjoint_field_generator(
            reservoirs.generator(h), kept["mean_states"][v], ops[ids], g[ids], signs[ids],
            GeneratorFrequencyAxis(axis.omega_rad_s+beats[v], "sector"),
            linear_density_m_inverse=1e18*inputs.uniform_area_m2*probabilities[v],
            mode_labels=tuple(labels[k] for k in ids))
        old = kept["class_generators"][v]
        block = np.ix_(range(3), ids, ids)
        for name in ("drift", "noise_greater", "noise_lesser"):
            reference = getattr(old, name)[block]
            assert np.max(np.abs(getattr(new, name)-reference)) <= RTOL*np.max(np.abs(reference)), name


def test_residual_and_mean_removal_are_explicit():
    h, reservoirs, down = _two_level(TWO_PI*9e6, 0., 0.)
    atom = stationary_atomic_noise(h, reservoirs)
    rho = atom.stationary_state
    solutions, residual = adjoint_port_solutions(
        atom.generator, down.T.reshape(1, -1), np.array([0., 1e6]),
        stationary=(np.eye(2).reshape(-1), rho.reshape(-1)), return_residual=True)
    assert residual < 1e-14
    # Tr(rho X) = 0: the zero mode carries no fluctuation.
    assert np.max(np.abs(solutions@rho.reshape(-1))) < 1e-14*np.max(np.abs(solutions))


def test_bad_inputs_are_refused():
    h, reservoirs, down = _two_level(TWO_PI*9e6, 0., 0.)
    atom = stationary_atomic_noise(h, reservoirs)
    axis = GeneratorFrequencyAxis([1e6], "test")
    good = (atom.generator, atom.stationary_state, [down], [1e3], [1], axis)
    kwargs = dict(linear_density_m_inverse=1e7, mode_labels=("a",))
    with pytest.raises(ValueError, match="not stationary"):
        adjoint_field_generator(good[0], np.diag([1., 0]), *good[2:], **kwargs)
    with pytest.raises(TypeError):
        adjoint_field_generator(*good[:5], [1e6], **kwargs)
    with pytest.raises(ValueError, match="density"):
        adjoint_field_generator(*good, linear_density_m_inverse=-1., mode_labels=("a",))
    solutions = adjoint_port_solutions(atom.generator, down.T.reshape(1, -1), [1e6],
                                       stationary=(np.eye(2).reshape(-1), atom.stationary_state.reshape(-1)))
    kernels = port_kernels(np.ones((1, 4)), np.ones((1, 4)), solutions)
    with pytest.raises(ValueError, match="coupling"):
        field_generator(kernels, [1], [0.], axis, linear_density_m_inverse=1., mode_labels=("a",))


def test_phenomenological_decay_without_a_reservoir_is_refused():
    """Coherence that decays slower than half the population decay has no positive bath."""
    h, reservoirs, down = _two_level(TWO_PI*9e6, 0., 0.)
    generator = np.array(reservoirs.generator(h))
    for k in (1, 2):
        generator[k, k] = -.05*TWO_PI*6e6
    values, vectors = np.linalg.eig(generator)
    rho = vectors[:, np.argmin(np.abs(values))].reshape(2, 2)
    rho = rho/np.trace(rho)
    rho = (rho+rho.conj().T)/2
    axis = GeneratorFrequencyAxis(TWO_PI*np.linspace(-20e6, 20e6, 41), "test")
    with pytest.raises(ValueError, match="audit"):
        adjoint_field_generator(generator, rho, [down, down.T], [1e3, 1e3], [1, -1], axis,
                                linear_density_m_inverse=1e7, mode_labels=("a", "b"))
