"""Direct variation and a projected adjoint for a complex slab readout."""

import numpy as np

from gabes.feedback import ProjectedFeedback
from gabes.fwm_spatial_noise import solve_slabs


def test_slab_tangent_includes_incident_field_force_and_receiver_phase():
    # Two slabs with both directions coupled, one complex field per slab.
    drive = np.array([[.06j, -.08], [.04-.03j, .12]])
    mean = np.array([[.5, 0.], [1., .5]])
    incident, receiver = .3-.4j, .7+.5j
    force = np.array([.2+.1j, -.3j])

    def observe(phase):
        slab = solve_slabs(drive*np.exp(.5j*phase), 2)
        output = (slab.transfer[0, 0]*incident*np.exp(1j*phase)
                  + slab.green[0]@(force*np.exp(-.7j*phase)))
        return (receiver*np.exp(.3j*phase)).conjugate()*output

    # Differentiate d = drive (incident + mean d) + force at zero phase.
    system = ProjectedFeedback(drive, mean)
    entry = np.full(2, incident)
    d = system.solve(drive@entry + force)
    rhs = .5j*drive@(entry + mean@d) + drive@(1j*entry) - .7j*force
    obs = np.full((1, 2), receiver.conjugate())
    direct = receiver.conjugate()*1j*incident - .3j*observe(0.)
    tangent = direct + (obs@system.solve(rhs))[0]
    adjoint = np.linalg.solve((np.eye(2) - drive@mean).conj().T, obs[0].conj())
    np.testing.assert_allclose(system.project(obs)[0], adjoint.conj(), rtol=1e-12)
    np.testing.assert_allclose(tangent, direct + np.vdot(adjoint, rhs), rtol=1e-12)
    h = .0001
    central = (observe(h) - observe(-h))/(2*h)
    np.testing.assert_allclose(central, tangent, atol=2e-9, rtol=2e-6)
