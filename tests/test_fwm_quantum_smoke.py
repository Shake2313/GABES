"""Direct loading and minimal solves of every fwm_quantum module (DAG R21a, A05, A09).

No archive input: the test refuses any file read under an archive folder.
"""
import builtins
import importlib
import pkgutil
from pathlib import Path

import numpy as np
import pytest

import gabes.fwm_quantum as package
from gabes.fwm_quantum.inputs import (
    ReducedPowerInputs, beta_contract, power_normalized_readout, signed_rf_axis)
from gabes.fwm_quantum.kinetic import CarrierGeometry
from gabes.fwm_quantum.normalization import normalization_audit
from gabes.quantum.contracts import AnalysisFrequencyAxis
from gabes.quantum.readout import DetectorResponse

TWO_PI = 2 * np.pi
RF_HZ = (1e6, 2e6)
MODULES = sorted(name for _, name, _ in pkgutil.iter_modules(package.__path__))


@pytest.fixture(autouse=True)
def no_archive_reads(monkeypatch):
    original = builtins.open

    def guarded(file, *args, **kwargs):
        if isinstance(file, (str, Path)) and "archive" in Path(file).parts:
            raise AssertionError(f"fwm_quantum smoke test read the archive: {file}")
        return original(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded)


def inputs(density=1e17, mismatch=0.0):
    return ReducedPowerInputs(
        pump_power_W=.6, pump_waist_m=530e-6, number_density_m3=density,
        uniform_area_m2=np.pi * (330e-6) ** 2 / 2, length_m=.0125, seed_power_W=8e-6,
        one_photon_rad_s=TWO_PI * .9e9, two_photon_rad_s=TWO_PI * 8e6,
        transit_rate_s_inverse=TWO_PI * 100e3, phase_mismatch_rad_m=mismatch)


def detector(eta=1.0):
    return DetectorResponse(AnalysisFrequencyAxis.from_hz(RF_HZ), (eta, eta), np.ones((2, 2), complex),
                            1., np.zeros(2), "ideal unit detector (test)")


def test_package_lists_all_seventeen_modules():
    assert len(MODULES) == 17


@pytest.mark.parametrize("name", MODULES)
def test_every_module_imports_directly(name):
    module = importlib.import_module(f"gabes.fwm_quantum.{name}")
    public = [key for key in vars(module) if not key.startswith("_")
              and getattr(vars(module)[key], "__module__", None) == module.__name__]
    assert public, f"{name} defines no public function or class"


def test_normalization_audit_runs_without_data_files():
    assert normalization_audit()


def test_zero_density_is_the_sql_on_both_rf_signs():
    readout = power_normalized_readout(inputs(0.0), signed_rf_axis(RF_HZ), detector())
    np.testing.assert_allclose(readout.spectrum.analysis_axis.frequency_hz, RF_HZ)
    np.testing.assert_allclose(readout.spectrum.quantum_ratio, 1.0, atol=1e-12)
    assert readout.probe_power_gain == pytest.approx(1.0, abs=1e-12)
    assert readout.conjugate_power_gain == pytest.approx(0.0, abs=1e-12)


def test_finite_density_solve_is_finite_and_sub_unity():
    readout = power_normalized_readout(inputs(), signed_rf_axis(RF_HZ), detector())
    ratio = readout.spectrum.quantum_ratio
    assert np.all(np.isfinite(ratio)) and np.all((ratio > 0) & (ratio < 1))
    assert readout.probe_power_gain > 1 and readout.conjugate_power_gain > 0


def test_rf_axis_without_both_signs_is_refused():
    with pytest.raises(ValueError):
        power_normalized_readout(inputs(), AnalysisFrequencyAxis.from_hz((0.0, 1e6, 2e6)), detector())


def test_zero_sql_is_an_explicit_failure_not_a_ratio():
    with pytest.raises(ValueError, match="SQL"):
        power_normalized_readout(inputs(), signed_rf_axis(RF_HZ), detector(eta=0.0))


def test_supported_geometry_is_collinear_and_angles_are_refused():
    supported = inputs()
    collinear = CarrierGeometry.vacuum_beams(supported)
    collinear.require_closed()
    assert beta_contract(supported, signed_rf_axis(RF_HZ), detector())["geometry"]["status"] == "supported"
    angled = CarrierGeometry.vacuum_beams(supported, probe_angle_rad=.005, conjugate_angle_rad=-.005)
    with pytest.raises(ValueError, match="closure"):
        angled.require_closed()
    record = beta_contract(supported, signed_rf_axis(RF_HZ), detector(), geometry_angle_deg=.3)
    assert record["geometry"]["status"] == "unsupported"
    # A scalar axial mismatch is the supported geometry input and changes the solve.
    shifted = power_normalized_readout(inputs(mismatch=200.0), signed_rf_axis(RF_HZ), detector())
    base = power_normalized_readout(supported, signed_rf_axis(RF_HZ), detector())
    assert shifted.conjugate_power_gain < base.conjugate_power_gain
