"""Freeze of the SABES math that was held twice, before it moved to one place.

The fixture holds what the callers of the five copies returned on public main da33057:
decibel conversions, the photodiode's values, Gaussian propagation, the covariance of
weighted fits and the Jones matrices of the polarization optics. Regenerate only on a
recorded decision: ``PYTHONPATH=. python tests/test_sabes_shared_math_snapshot.py --write``.

The move changed no bit when both versions ran on one computer (Linux and Windows). The
stored values come from Linux, and other math libraries round differently, so the test
allows the measured spread between the two systems. Zeros, infinities, NaN and signs are
compared exactly. A merge that would move a value
(the thin-lens law, tests/test_sabes_gaussian_lens_split.py) needs a user decision.

Regenerated 2026-12-31 on the user's request to correct the electronic noise to
A + B f^2: only the clearance of the decibel section and the photodiode's amplifier
noise and clearance moved.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from gabes import electro_optic as eo
from gabes import optical_amplifier as oa
from gabes import spectrum_analyzer as sa
from gabes.vapor_cell import fit_effective_temperature_calibration
from sabes import amplifier_scan, bpd_calibration, devices, noise, single_beam
from sabes import balanced_detector as B
from sabes import instruments as I
from sabes.beamline import SetupSettings, build_source_chain
from sabes.beamstate import GaussianMode, linear_jones, normalize_jones
from sabes.calibration import default_calibration
from sabes.detection import DetectionSettings, geometry
from sabes.eom_scan import DriveScan, fit_drive_scan, fit_line_powers
from sabes.etalon_scan import Estimate, StageScan, fit_stage
from sabes.instruments.base import to_dbm
from sabes.sim_gold_gaussian import live_sim_gold_gaussian, trace_sim_gold_gaussian

FIXTURE = Path(__file__).parent/"fixtures"/"sabes_shared_math_snapshot"/"main_da33057.json"


def _q(mode):
    q = mode.q
    return [q.real, q.imag, mode.radius_m, mode.waist_m, mode.z_m, mode.m2]


# ---------------------------------------------------------------- decibels

def _decibels():
    levels = [-140.0, -73.3, -20.0, -3.0103, 0.0, 0.5, 13.0, 27.0]
    powers = [1e-15, 3.3e-9, 1e-3, 0.0123, 1.0]
    calibration = default_calibration()
    chain = build_source_chain(SetupSettings(), calibration)
    det = geometry(chain, SetupSettings(), DetectionSettings(), calibration)
    bpd = B.BalancedPhotodetector.from_calibration(calibration)
    axis = np.linspace(1e5, 5e6, 7)
    return {
        "db_to_fraction": [devices.db_to_fraction(v) for v in levels],
        "loss_element": [devices.LossElement.from_db(v).transmission for v in levels],
        "noise_db_to_linear": [noise._db_to_linear(v) for v in levels],
        "noise_linear_to_db": [noise._linear_to_db(v) for v in powers + [0.0, -1.0]],
        "dbm_to_watt": [eo.dbm_to_watt(v) for v in levels],
        "rf_peak_volts": [eo.rf_peak_volts(v) for v in levels],
        "watts_to_dbm": sa.watts_to_dbm(np.array(powers + [0.0, -1.0, np.nan])).tolist(),
        "ratio_db": [sa._ratio_db(a, b) for a, b in ((2.0, 1.0), (1.0, 3.0), (0.0, 1.0))],
        "to_dbm": to_dbm(np.array(powers + [0.0])).tolist(),
        "clearance": bpd.clearance_db(axis, (60e-6, 58e-6)).tolist(),
        "squeezing_floor": det.squeezing_floor_db if hasattr(det, "squeezing_floor_db") else None,
    }


# ---------------------------------------------------------------- photodiode

def _photodiode():
    diode = I.Photodiode()
    chain = build_source_chain()
    reading = diode.measure(chain.seed.scaled(14.0), reference_current_a=1e-5)
    return {
        "fields": [diode.responsivity_a_per_w, diode.transimpedance_v_per_a,
                   diode.bandwidth_hz, diode.nep_w_per_rthz, diode.rf_max_swing_v,
                   diode.monitor_gain_v_per_a, diode.monitor_max_v,
                   diode.monitor_bandwidth_hz, diode.monitor_noise_rms_v],
        "reading": [[q.label, q.value, q.unit] for q in reading.quantities],
        "warnings": list(reading.warnings),
    }


# ---------------------------------------------------------------- Gaussian

def _trace(trace):
    planes = list(trace.planes) + list(trace.samples(4))
    return {"planes": [[p.z_m, *_q(p.mode), p.curvature_m, p.inverse_curvature_per_m]
                       for p in planes],
            "entrance_q_error_m": trace.entrance_q_error_m}


def _gaussian():
    out = {}
    for arm in ("pump", "seed"):
        out[f"{arm}_fixed"] = _trace(trace_sim_gold_gaussian(arm))
        out[f"{arm}_scenario"] = _trace(trace_sim_gold_gaussian(
            arm, waist_m=0.41e-3, telescope_gap_m=0.47, m2=1.3))
        for name, case in trace_sim_gold_gaussian(
                arm, waist_uncertainty_m=0.05e-3).sensitivity_cases():
            out[f"{arm}_case_{name}"] = _trace(case)
        for key, changes in (("default", {}), ("lens", {"pump_telescope_f1_mm": 200.0,
                                                         "seed_telescope_f1_mm": 300.0})):
            settings = SetupSettings(**changes)
            out[f"{arm}_live_{key}"] = _trace(
                live_sim_gold_gaussian(arm, build_source_chain(settings), settings))
    beam = build_source_chain().pump
    modes = [GaussianMode(1.0e-3, 795e-9), GaussianMode(0.4e-3, 795e-9, z_m=0.3, m2=1.4),
             GaussianMode(0.2e-3, 795e-9, z_m=-0.15)]
    out["lens"] = [_q(mode.through_thin_lens(f)) for mode in modes
                   for f in (0.05, 0.3, -0.1, 2.0)]
    out["telescope"] = [_q(devices.Telescope(f1, f2).apply(beam.with_mode(mode)).mode)
                        for mode in modes for f1, f2 in ((0.3, 0.15), (0.4, 0.15), (0.1, -0.05))]
    chain = build_source_chain()
    inputs = []
    for arm in ("pump", "seed"):
        made = single_beam.cell_beam_input(chain, arm, 0.075)
        inputs.append([made.radius_m, made.curvature_radius_m, made.cell_centre_radius_m,
                       made.cell_centre_curvature_radius_m])
    out["single_beam"] = inputs
    out["planar"] = [single_beam._curvature_radius(GaussianMode(0.5e-3, 795e-9))]
    return out


# ---------------------------------------------------------------- fits

def _estimate(e):
    return [e.value, e.sigma]


def _etalon(seed):
    stage = devices.EtalonFilter(17e9, 0.95e9, peak_transmission=0.80, leak=0.0765)
    frequency = np.linspace(-20e9, 20e9, 401)
    draw = np.random.default_rng(seed)
    scans = [StageScan(frequency, np.array([stage.transmission(nu + 3e9 + 2.39e9*(t - 40.0))
                                            for nu in frequency])
                       + draw.normal(0.0, 0.01, frequency.size), t, 0.01)
             for t in (40.0, 40.5, 41.0, 41.5)]
    fit = fit_stage(scans)
    return {"shared": [_estimate(e) for e in (fit.fsr_hz, fit.fwhm_hz, fit.peak_transmission,
                                             fit.floor, fit.temperature_rate)],
            "chi": fit.reduced_chi_square}


def _eom(seed):
    true = eo.DriveScale(3.4, 3.0277e9, "port", 0.0)
    reading = true.reading_dbm(eo.FIRST_ORDER_MAXIMUM) + np.linspace(-10.0, 3.0, 9)
    power = np.array([5.0*10**(-0.4)*eo.bessel_j(1, true.index(v))**2 for v in reading])
    draw = np.random.default_rng(seed).normal(0.0, 0.02, 9)
    fit = fit_drive_scan(DriveScan(reading, power*(1 + draw), 0.02*power, 3.0277e9, "bench"),
                         input_power=Estimate(5.0, 0.0))
    arms = eo.two_arm_lines(1.3, -1.3, math.radians(60.0), 20.0)
    draw = np.random.default_rng(seed + 50)
    powers = {n: 7.3*arms.powers[n] for n in range(-3, 4)}
    sigma = {n: 0.02*v + 1e-4 for n, v in powers.items()}
    lines = fit_line_powers({n: powers[n] + draw.normal(0.0, sigma[n]) for n in powers}, sigma,
                            extinction_db=20.0)
    return {"drive": [_estimate(fit.v_pi_v), _estimate(fit.loss_db)],
            "lines": json.loads(json.dumps(lines, default=lambda o: getattr(o, "__dict__", repr(o))))}


def _amplifier(seed):
    out = {}
    for name, law in (("one-pole", oa.OnePoleLaw(0.5, 1.05, 0.0064)),
                      ("distributed", oa.DistributedLaw(0.5, 1.05, 0.35))):
        grid = [(i, p) for i in (0.8, 1.2, 1.6, 2.0, 2.4) for p in (0.002, 0.010, 0.040)]
        clean = np.array([law.output_w(i, p) for i, p in grid])
        draw = np.random.default_rng(seed).normal(0.0, 0.02, clean.size)
        current, power = np.array(grid).T
        fit = amplifier_scan.fit_output(
            amplifier_scan.OutputScan(current, power, clean*(1.0 + draw), 0.02*clean))
        out[name] = json.loads(json.dumps(fit, default=lambda o: getattr(o, "__dict__", repr(o))))
    return out


def _bpd():
    axis = np.linspace(1e5, 5e6, 25)
    own = B.BalancedPhotodetector.from_calibration(
        stage=B.AmplifierStage(9.1e6, 2.6, 3.1e-24, 1.9e-37),
        probe=B.DiodeArm(responsivity_a_per_w=0.581, time_constant_s=1.4e-9))
    powers = np.array([20e-6, 50e-6, 90e-6, 140e-6, 200e-6])
    current = own.responsivities_a_per_w[0]*powers
    transfer = own.power_gain(axis)*np.abs(own.arm_response(axis)[:, 0])**2
    dark = own.power_gain(axis)*own.dark_psd(axis)
    light = 2*1.602176634e-19*current[:, None] + 3e-15*current[:, None]**2
    spectra = dark + transfer*light
    noisy = spectra*(1 + 0.004*np.random.default_rng(7).normal(size=spectra.shape))
    out = {}
    for name, data, relative in (("exact", spectra, None), ("noisy", noisy, 0.004)):
        scale, fit, sigma = bpd_calibration._power_fit(current, data, relative)
        out[name] = [scale, fit.tolist(), sigma.tolist()]
    return out


def _vapor():
    out = []
    for setpoint, effective, std in (
            ((80.0, 90.0, 100.0, 110.0), (78.1, 87.9, 98.2, 107.7), None),
            ((80.0, 90.0, 100.0, 110.0), (78.1, 87.9, 98.2, 107.7), (0.2, 0.3, 0.2, 0.4)),
            ((100.0, 100.5), (97.0, 97.6), None),
            ((60.0, 75.0, 90.0, 105.0, 120.0), (59.0, 73.1, 88.8, 102.0, 117.5), None)):
        fit = fit_effective_temperature_calibration(setpoint, effective, effective_temp_std_c=std)
        out.append([fit.intercept_c, fit.slope, np.asarray(fit.covariance).tolist(), fit.rmse_c])
    return out


def _fits():
    return {"etalon": [_etalon(seed) for seed in range(3)],
            "eom": [_eom(seed) for seed in range(2)],
            "amplifier": [_amplifier(seed) for seed in range(2)],
            "bpd": _bpd(), "vapor_cell": _vapor()}


# ---------------------------------------------------------------- Jones

def _jones():
    beam = build_source_chain().pump
    inputs = [linear_jones(a) for a in (0.0, 17.0, 45.0, 90.0, 133.0)]
    inputs.append(normalize_jones((1.0, 0.3 + 0.8j)))
    optics = ([devices.HalfWavePlate(a, z) for a, z in ((0.0, 0.0), (22.5, 0.0), (31.0, 3.0))]
              + [devices.QuarterWavePlate(a, z) for a, z in ((0.0, 0.0), (45.0, 0.0), (-12.0, 2.0))]
              + [devices.Polarizer(a, e, l) for a, e, l in ((0.0, 1e5, 0.0), (37.0, 3e3, 0.02))])
    out = []
    for jones in inputs:
        start = beam.with_jones(jones)
        for optic in optics:
            after = optic.apply(start)
            out.append([after.total_power_w, [[v.real, v.imag] for v in after.jones]])
        for t in devices.PolarizingBeamSplitter(3000.0, 0.01).split(start):
            out.append([t.total_power_w, [[v.real, v.imag] for v in t.jones]])
    return out


def snapshot():
    record = {"decibels": _decibels(), "photodiode": _photodiode(), "gaussian": _gaussian(),
              "fits": _fits(), "jones": _jones()}
    return json.loads(json.dumps(record))


def _differences(old, new, rtol, path=""):
    if isinstance(old, dict):
        assert isinstance(new, dict) and old.keys() == new.keys(), path
        for key in old:
            yield from _differences(old[key], new[key], rtol, f"{path}/{key}")
    elif isinstance(old, list):
        assert isinstance(new, list) and len(old) == len(new), path
        for index, (a, b) in enumerate(zip(old, new)):
            yield from _differences(a, b, rtol, f"{path}[{index}]")
    elif isinstance(old, float) and isinstance(new, float) and math.isfinite(old) and old != 0.:
        if rtol == 0.:
            if old != new:
                yield path, old, new
        elif not (math.copysign(1., old) == math.copysign(1., new)
                  and abs(new - old) <= rtol*abs(old)):
            yield path, old, new
    elif isinstance(old, float) and isinstance(new, float):
        # Zeros keep their sign, infinities and NaN stay what they were.
        if not (old == new and math.copysign(1., old) == math.copysign(1., new)
                or (math.isnan(old) and math.isnan(new))):
            yield path, old, new
    elif old != new:
        yield path, old, new


@pytest.fixture(scope="module")
def frozen_and_now():
    return json.loads(FIXTURE.read_text(encoding="utf-8")), snapshot()


#: Largest relative spread Linux/Windows: 1.9e-16, 0, 0, 4.6e-8 (iterative fits), 2.0e-15.
RTOL = {"decibels": 4e-16, "photodiode": 0., "gaussian": 0., "fits": 2e-7, "jones": 1e-14}


@pytest.mark.parametrize("section", RTOL)
def test_sections_keep_their_values(frozen_and_now, section):
    frozen, now = json.loads(json.dumps(frozen_and_now))
    if section == "fits":
        # Noise-free data: this covariance is round-off alone and has no stable digits.
        for record in (frozen, now):
            assert np.max(np.abs(record["fits"]["bpd"]["exact"].pop())) < 1e-26
    assert list(_differences(frozen[section], now[section], RTOL[section])) == []


def test_the_comparison_notices_a_change():
    frozen = json.loads(FIXTURE.read_text(encoding="utf-8"))
    moved = json.loads(json.dumps(frozen))
    moved["gaussian"]["pump_fixed"]["planes"][3][1] *= 1 + 1e-11
    moved["jones"][0][0] = math.nextafter(moved["jones"][0][0], math.inf)
    assert len(list(_differences(frozen["gaussian"], moved["gaussian"], 1e-12))) == 1
    assert len(list(_differences(frozen["jones"], moved["jones"], 0.))) == 1
    assert list(_differences([0.0], [-0.0], 1.)) and list(_differences([1.0], [-1.0], 3.))


if __name__ == "__main__" and "--write" in sys.argv:
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE.write_text(json.dumps(snapshot(), indent=1) + "\n", encoding="utf-8")
