"""Freeze of every detector caller before the balanced-detector module (BD02, constraint C17).

The fixture holds what the SABES readout, the spectrum-analyser traces, the bridge
budgets and the product detector of the FWM path returned on main 54b2d1b. Regenerate
only on a recorded decision (node BD10 of ``docs/sabes_bpd/dag.json``):
``PYTHONPATH=. python tests/test_sabes_bpd_snapshot.py --write``.

Regenerated 2026-12-31 on the user's request to correct the electronic noise to
A + B f^2 (data-sheet NEP as the band figure, noise corner of Sim et al. 2025 Fig. 3(a)).
Only electronic noise, clearances, dark floors and their warnings moved; the FWM rows
are the values of main 54b2d1b.
"""
import json
import math
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gabes.fwm_experiment_noise import experimental_jasperse_readout
from gabes.quantum.contracts import AnalysisFrequencyAxis
from gabes.schemes.fwm.readout import _beta_detector
from sabes import bridge, detection
from sabes import instruments as I
from sabes.beamline import SetupSettings, build_source_chain
from sabes.calibration import default_calibration

FIXTURE = Path(__file__).parent/"fixtures"/"sabes_bpd_snapshot"/"main_54b2d1b.json"
#: Post-cell settings and twin gains. The third one meets the limits of the detector.
CASES = {
    "default": ({}, (14.0, 13.0)),
    "recorded": (dict(pump_leakage_dbm=-42.0, post_cell_transmission_override=0.9,
                      qe_pct_override=95.0, eom_unwanted_rin_db_per_hz=-90.0,
                      pd_defocus_mm=30.0), (6.5, 5.2)),
    "overload": (dict(pump_leakage_dbm=-20.0, probe_lens_focal_mm=30.0), (150.0, 20.0)),
}
FWM_CASES = {
    "default": {},
    "direct": {"detection_eff_pct": 86.5},
    "separate": {"after_cell_eff_pct": 93.0, "qe_pct": 90.0, "seed_classical_rin_scaled": 2.0},
}


def _reading(reading):
    trace = reading.trace
    return {
        "quantities": [[q.label, q.value, q.unit] for q in reading.quantities],
        "warnings": list(reading.warnings),
        "trace": None if trace is None else {
            name: np.asarray(values)[::40].tolist() for name, values in trace.series.items()},
    }


def _sabes(changes, gains):
    calibration, settings = default_calibration(), SetupSettings()
    settings_d = detection.DetectionSettings(**changes)
    chain = build_source_chain(settings, calibration)
    geometry = detection.geometry(chain, settings, settings_d, calibration)
    readout = detection.readout(geometry, chain, gains, settings, settings_d, calibration)
    diode = I.Photodiode(responsivity_a_per_w=geometry.responsivity_a_per_w)
    beam = chain.seed.scaled(gains[0])
    with_light = SimpleNamespace(readout=readout, geometry=geometry)
    dark = SimpleNamespace(readout=None, geometry=geometry)
    return {
        "arms": [[a.name, a.power_w, a.power_density_w_per_cm2, a.spot_radius_m,
                  a.fills_active_area] for a in readout.arms],
        "readout": [readout.total_power_w, readout.shot_noise_a_per_rthz,
                    readout.electronic_noise_a_per_rthz, readout.clearance_db],
        "warnings": list(readout.warnings),
        "photodiode": _reading(diode.measure(beam, reference_current_a=1e-5)),
        "analyser": _reading(I.SpectrumAnalyzer().analyze(
            diode.convert(beam), -5.0, total_power_w=readout.total_power_w,
            pump_leakage_dbm=settings_d.pump_leakage_dbm, pump_rin_db_per_hz=-120.0,
            eom_noise=readout.eom_noise)),
        "bench": bridge.sa_bench_reference(with_light, settings_d, calibration).to_dict(),
        "bench_dark": bridge.sa_bench_reference(dark, settings_d, calibration).to_dict(),
    }


def _fwm(changes):
    detector = _beta_detector(changes, AnalysisFrequencyAxis.from_hz([5e5, 1e6, 3e6]))
    raw = {"G_s": np.array([14.0, 4.0, 1.2]), "G_c": np.array([13.0, 3.1, 0.3])}
    noise = experimental_jasperse_readout(raw, changes)
    return {
        "transmissions": detector.transmissions.tolist(),
        "response": [[z.real, z.imag] for z in detector.current_response.ravel().tolist()],
        "electronics": detector.electronics_difference_psd_A2_Hz.tolist(),
        "balance": detector.balance,
        "source": detector.source,
        "efficiency": noise["eta_after_cell_QE"],
        "noise": np.asarray(noise["NF"]).tolist(),
    }


def snapshot():
    record = {name: _sabes(*case) for name, case in CASES.items()}
    record["power_for_clearance"] = [detection.power_for_clearance(db) for db in (0, 10, 15)]
    record["fwm"] = {name: _fwm(changes) for name, changes in FWM_CASES.items()}
    return json.loads(json.dumps(record))


def differences(old, new, path=""):
    if isinstance(old, dict):
        assert old.keys() == new.keys(), path
        for key in old:
            yield from differences(old[key], new[key], f"{path}/{key}")
    elif isinstance(old, list):
        assert len(old) == len(new), path
        for index, (a, b) in enumerate(zip(old, new)):
            yield from differences(a, b, f"{path}[{index}]")
    elif isinstance(old, float) and isinstance(new, (int, float)):
        # Last-digit freedom of the platform's libm, nothing more.
        if not (old == new or math.isclose(old, new, rel_tol=1e-12)
                or math.isnan(old) and math.isnan(new)):
            yield path, old, new
    elif old != new:
        yield path, old, new


def test_c17_every_detector_caller_keeps_its_values():
    frozen = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert list(differences(frozen, snapshot())) == []


def test_the_snapshot_reaches_the_limits_and_notices_a_change():
    frozen = json.loads(FIXTURE.read_text(encoding="utf-8"))
    text = " ".join(frozen["overload"]["warnings"])
    assert "RF output saturation" in text and "linearity limit" in text
    moved = json.loads(json.dumps(frozen))
    moved["default"]["readout"][2] *= 0.53/0.58
    assert [path for path, *_ in differences(frozen, moved)] == ["/default/readout[2]"]
    with pytest.raises(AssertionError):
        list(differences(frozen, {}))


def test_every_constraint_of_the_design_has_its_named_test():
    root = Path(__file__).parents[1]
    design = (root/"docs/sabes_bpd/design.md").read_text(encoding="utf-8")
    defined = "".join((root/"tests"/f"test_{name}.py").read_text(encoding="utf-8") for name in (
        "detection_bpd", "sabes_bpd", "sabes_bpd_limits", "sabes_bpd_calibration",
        "sabes_bpd_snapshot", "sabes_bpd_published"))
    table = dict(re.findall(r"^\| (C\d\db?) \| (`test_.*`) \|$", design, re.M))
    assert sorted(table) == sorted([f"C{number:02d}" for number in range(1, 23)] + ["C04b"])
    for names in table.values():
        for name in re.findall(r"`(\w+)`", names):
            assert f"def {name}(" in defined, name


if __name__ == "__main__":
    import sys

    if "--write" in sys.argv:
        FIXTURE.parent.mkdir(exist_ok=True)
        FIXTURE.write_text(json.dumps(snapshot(), indent=1)+"\n", encoding="utf-8", newline="\n")
