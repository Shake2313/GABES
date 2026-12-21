"""A15: a real noncollinear geometry is qualified only in the model that supports it.

Stationary-center spatial cell: collinear limit vs the uniform beta readout,
signed mismatch and mirror symmetry for +/-0.32 deg, aperture and
longitudinal refinement. No velocity refinement exists for an unclosed
geometry; nothing falls back to the collinear solve.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from gabes.fwm_quantum import kinetic
from gabes.fwm_quantum import spatial_cell as sp
from gabes.fwm_quantum.inputs import ReducedPowerInputs
from gabes.quantum.contracts import AnalysisFrequencyAxis
from gabes.quantum.readout import DetectorResponse

TWO_PI = 2 * np.pi
THETA = np.radians(0.32)


def _inputs():
    return ReducedPowerInputs(
        pump_power_W=.6, pump_waist_m=530e-6, number_density_m3=1e18,
        uniform_area_m2=np.pi * (330e-6) ** 2 / 2, length_m=.0125, seed_power_W=8e-6,
        one_photon_rad_s=TWO_PI * .9e9, two_photon_rad_s=TWO_PI * 8e6,
        transit_rate_s_inverse=TWO_PI * 100e3)


def _detector():
    return DetectorResponse(AnalysisFrequencyAxis.from_hz([1e6]), [1.0, 1.0],
                            np.ones((1, 2), complex), 1.0, np.zeros(1), "test")


@pytest.fixture(scope="module")
def qualified():
    return sp.qualify_noncollinear_geometry(_inputs(), _detector(), probe_angle_rad=THETA,
                                            conjugate_angle_rad=-THETA, temperature_K=393.0)


def test_signed_mismatch_and_its_mirror():
    audit = kinetic.signed_geometry_audit(_inputs(), probe_angle_rad=THETA,
                                          conjugate_angle_rad=-THETA, temperature_K=393.0)
    assert not audit["closure"]["passed"]
    assert audit["axial_mismatch_rad_m"] > 0          # cos(theta) < 1 on both arms
    assert audit["closure"]["axial_mismatch_phase_rad"] == pytest.approx(
        audit["axial_mismatch_rad_m"] * 0.0125)
    assert audit["mirror_flips_transverse"]
    assert audit["mirror_closure"]["mismatch_rad_m"][0] == pytest.approx(
        -audit["transverse_mismatch_rad_m"])
    collinear = kinetic.signed_geometry_audit(_inputs(), probe_angle_rad=0.0, conjugate_angle_rad=0.0)
    assert collinear["closure"]["passed"]


def test_geometry_is_qualified_for_stationary_centers_only(qualified):
    assert qualified["status"] == sp.QUALIFIED_STATIONARY_ONLY and qualified["reasons"] == []
    assert qualified["thermal_vapor_qualified"] is False
    assert qualified["collinear_substitute"] is None
    assert qualified["velocity_refinement"]["available"] is False


def test_collinear_limit_matches_the_uniform_beta_readout(qualified):
    closed = qualified["closed_limit"]
    assert closed["passed"]
    assert closed["max_gain_relative_difference"] < 1e-3
    assert closed["max_quantum_db_difference"] < 1e-3


def test_refinements_and_mirror_converge_and_no_collinear_value_is_reported(qualified):
    for name in ("aperture", "longitudinal", "mirror"):
        assert qualified["refinement"][name]["passed"], name
    assert qualified["refinement"]["mirror"]["max_gain_relative_change"] < 1e-12
    values, collinear = qualified["values"], qualified["closed_limit"]["stationary_collinear"]
    # The 0.32 deg mismatch (axial phase ~3 rad) visibly lowers gain and squeezing.
    assert values["probe_power_gain"] < collinear["probe_power_gain"] - 0.05
    assert values["quantum_db"][0] > collinear["quantum_db"][0] + 0.3


def test_a_failed_check_is_not_qualified(monkeypatch):
    calls = iter(range(100))

    def fake(medium, detector, *, propagation_rtol):
        n = next(calls)
        spectrum = SimpleNamespace(quantum_db=np.array([-1.0 - 1e-3 * n]))
        return {"probe_power_gain": 1.1 + 1e-3 * n, "conjugate_power_gain": 0.1,
                "spectrum": spectrum}

    monkeypatch.setattr(sp, "stationary_spatial_cell", fake)
    out = sp.qualify_noncollinear_geometry(_inputs(), _detector(), probe_angle_rad=THETA,
                                           conjugate_angle_rad=-THETA)
    assert out["status"] == sp.NOT_QUALIFIED
    assert any("aperture" in reason for reason in out["reasons"])
    assert out["collinear_substitute"] is None
