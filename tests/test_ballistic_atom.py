"""Isotope-resolved, zero-field beam crossings for both rubidium D lines."""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import expm

from gabes import ballistic_pumping, constants, kernels, species
from gabes.ballistic_atom import BallisticProbe
from gabes.ballistic_pumping import BallisticProbe85D1, TrajectoryGrid


@pytest.fixture(params=[(species.RB85, "D1"), (species.RB87, "D1"), (species.RB85, "D2"), (species.RB87, "D2")],
                ids=["85-D1", "87-D1", "85-D2", "87-D2"])
def atom(request):
    isotope, line = request.param
    return BallisticProbe(isotope, line, 372.15)


def test_thermal_atom_recovers_hyperfine_lorentzian_absorption(atom):
    m = atom.manifold
    areas = species.line_integrated_alpha(m.iso, m.line, 1.0)
    detuning = np.unique(np.r_[m.omega, 0.0, m.omega + 5 * atom.width])
    expected = np.zeros_like(detuning)
    for (ground, excited), area in areas.items():
        center = m.e_excited[m.Fe.index(excited)] - m.e_ground[m.Fg.index(ground)]
        expected += (area / np.pi) * atom.width / ((detuning - center)**2 + atom.width**2)
    np.testing.assert_allclose(atom.weak_cross_sections(detuning), expected, rtol=3e-13, atol=0)
    assert atom.speed_sigma == constants.thermal_speed(372.15, m.iso.mass)
    density = species.number_density(m.iso, 372.15)
    assert atom.width == 0.5 * (m.gamma + species.self_broadening(m.iso, density, m.line, per_line=True))


def _constant_light(atom):
    intensity = 60.0
    duration = 0.32e-6
    steps = 200
    drive = np.full(steps, intensity)
    detuning = atom.manifold.omega[-1] + 0.5 * atom.width
    return intensity, duration, steps, drive, detuning


def test_native_history_matches_dense(atom, monkeypatch):
    """In-process parity only when both branches are shown to run (DAG XT).

    test_accelerated_and_dense_dispatch checks the same in separate processes."""
    _, duration, steps, drive, detuning = _constant_light(atom)
    used = []
    for name in ("integrate_native", "_integrate_dense"):
        original = getattr(ballistic_pumping, name)

        def recorder(*args, _original=original, _name=name, **kwargs):
            used.append(_name)
            return _original(*args, **kwargs)
        monkeypatch.setattr(ballistic_pumping, name, recorder)
    native = atom.path(detuning, drive, drive, duration / steps)
    ran_native, used[:] = set(used), []
    dense = atom.path(detuning, drive, drive, duration / steps, accelerated=False)
    assert set(used) == {"_integrate_dense"}
    if ran_native != {"integrate_native"}:
        assert ran_native == {"_integrate_dense"}
        pytest.skip("not run: Numba is unavailable, so both calls ran the dense fallback")
    np.testing.assert_allclose(native.populations, dense.populations, atol=1e-13, rtol=0)
    np.testing.assert_allclose(native.absorbed_photons_per_step, dense.absorbed_photons_per_step,
                               rtol=2e-12, atol=0)


def test_constant_light_propagator(atom):
    intensity, duration, steps, drive, detuning = _constant_light(atom)
    path = atom.path(detuning, drive, drive, duration / steps)
    rate, _ = atom._drive(detuning)
    exact = expm(duration * (atom._free + intensity * rate)) @ atom.thermal
    np.testing.assert_allclose(path.populations[-1], exact, atol=2e-6, rtol=0)
    np.testing.assert_allclose(path.populations.sum(axis=-1), 1, atol=2e-13, rtol=0)
    np.testing.assert_array_equal(atom._free @ atom.thermal, 0)


def test_rb85_d1_keeps_v2_trajectory_bytes():
    original = BallisticProbe85D1(370.0, 2e7)
    generic = BallisticProbe(species.RB85, "D1", 370.0, 2e7)
    delta = original.manifold.omega[:2] + 1e7
    grid = TrajectoryGrid(nx=24, nb=4, nv=4)
    args = (delta, [0., 3.], 0.53e-3)
    np.testing.assert_array_equal(generic.cross_sections(*args, grid=grid),
                                  original.cross_sections(*args, grid=grid))


def test_domain_and_width_contract():
    for isotope, line in ((species.CS133, "D1"), (species.RB87, "D3")):
        with pytest.raises(ValueError, match="Rb85 or Rb87"):
            BallisticProbe(isotope, line, 370.0)
    with pytest.raises(ValueError, match="below the natural HWHM"):
        BallisticProbe(species.RB87, "D2", 370.0, 10.0)


_DISPATCH_PROBE = r"""
import json, sys
import numpy as np
from gabes import kernels, species
from gabes import ballistic_pumping as bp
from gabes.ballistic_atom import BallisticProbe

used = []
for name in ("integrate_native", "_integrate_dense"):
    original = getattr(bp, name)
    def recorder(*args, _original=original, _name=name, **kwargs):
        used.append(_name)
        return _original(*args, **kwargs)
    setattr(bp, name, recorder)
isotope, line = getattr(species, sys.argv[1]), sys.argv[2]
atom = BallisticProbe(isotope, line, 372.15)
drive = np.full(200, 60.0)
detuning = atom.manifold.omega[-1] + 0.5 * atom.width
path = atom.path(detuning, drive, drive, 0.32e-6 / 200)
print(json.dumps(dict(numba=bool(kernels.NUMBA_AVAILABLE), branches=sorted(set(used)),
                      populations=path.populations.tolist(),
                      absorbed=path.absorbed_photons_per_step.tolist())))
"""


def _dispatch(isotope, line, *, disable_numba):
    """Run one accelerated=True path in a fresh process and report the branch taken."""
    env = {key: value for key, value in os.environ.items() if key != "GABES_DISABLE_NUMBA"}
    if disable_numba:
        env["GABES_DISABLE_NUMBA"] = "1"
    root = Path(__file__).resolve().parents[1]
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(root), env.get("PYTHONPATH")]))
    done = subprocess.run([sys.executable, "-c", _DISPATCH_PROBE, isotope, line], cwd=root, env=env,
                          capture_output=True, text=True, timeout=600, check=True)
    return json.loads(done.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("isotope, line", [("RB85", "D1"), ("RB87", "D2")])
def test_accelerated_and_dense_dispatch(isotope, line):
    """Each branch runs in its own process; parity is checked only across real branches."""
    dense = _dispatch(isotope, line, disable_numba=True)
    assert dense["numba"] is False and dense["branches"] == ["_integrate_dense"]
    accelerated = _dispatch(isotope, line, disable_numba=False)
    if importlib.util.find_spec("numba") is None:
        assert accelerated["branches"] == ["_integrate_dense"]
        pytest.skip("Numba is not installed: both processes ran the same dense fallback")
    assert accelerated["numba"] is True and accelerated["branches"] == ["integrate_native"]
    np.testing.assert_allclose(accelerated["populations"], dense["populations"], atol=1e-13, rtol=0)
    np.testing.assert_allclose(accelerated["absorbed"], dense["absorbed"], rtol=2e-12, atol=0)
