"""Rewrite lines.json from the current code. Run by hand, only for a decided value change:

    python -m tests.fixtures.sabes_eom_lines.capture
"""
import json
from pathlib import Path

# The default drive, then modulation indices near 0.5, 1.841 and 7.1.
RF_DBM = (18.0, 6.906, 18.2274, 29.951)
MISALIGNED = dict(axis_deg=20.0, orthogonal_leakage=0.1)


def modulator(rf_dbm, **changes):
    """The modulator of the default source chain at another drive."""
    from sabes.beamline import SetupSettings
    from sabes.calibration import default_calibration
    from sabes.devices import PhaseModulator

    value = default_calibration().value
    return PhaseModulator(
        frequency_hz=SetupSettings().eom_frequency_hz, v_pi_v=value("eom_v_pi_v"),
        rf_power_dbm=rf_dbm, insertion_loss_db=value("eom_insertion_loss_db"), **changes)


def output_powers(rf_dbm, **changes):
    from sabes.beamstate import monochromatic

    beam = monochromatic(0.01, 795e-9, 5e-4)
    return [line.power_w for line in modulator(rf_dbm, **changes).apply(beam).lines]


def record():
    cases = []
    for rf_dbm in RF_DBM:
        eom = modulator(rf_dbm)
        cases.append(dict(
            rf_power_dbm=rf_dbm, modulation_index=eom.modulation_index,
            max_order=eom.resolved_max_order,
            fractions=list(eom.sideband_fractions().values()),
            output_w=output_powers(rf_dbm),
            misaligned_output_w=output_powers(rf_dbm, **MISALIGNED)))
    return cases


if __name__ == "__main__":
    target = Path(__file__).with_name("lines.json")
    target.write_bytes((json.dumps(dict(
        source="SABES PhaseModulator with the default calibration, public main b71c562",
        misaligned=MISALIGNED, cases=record()), indent=1) + "\n").encode("ascii"))
