"""Build the balanced-detector evidence views without importing the solver.

Canonical input: papers/*.json. Run --check to validate and detect stale views
without writing files. Paths resolve from this file, independent of cwd.
"""
from __future__ import annotations

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

ROOT = Path(__file__).resolve().parent
AS_OF = "2026-12-30"

# Direct CLI invocation must also work outside the repository, without a path mutation.
_spec = spec_from_file_location("_experiment_db", ROOT.parent / "_experiment_db.py")
_shared = module_from_spec(_spec)
_spec.loader.exec_module(_shared)


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


class Database(_shared.ExperimentDatabase):
    topic = "balanced_detectors"
    line = "not_applicable"
    measurement = "detector_response"
    purpose = "Balanced-detector evidence for the SABES readout"
    constrained_quantities = {"transimpedance_gain", "bandwidth", "cmrr", "capacitance", "responsivity"}
    quantity_error = "gain positive V/A; bandwidth positive MHz; CMRR positive dB; capacitance positive pF; responsivity 0-1 A/W"
    extra_members = ("NOTES.md", "reference_values.json")

    @staticmethod
    def valid_quantity(unit, values):
        if not all(_number(v) and v > 0 for v in values):
            return False
        return unit in ("V/A", "MHz", "dB", "pF") or (unit == "A/W" and all(v <= 1 for v in values))

    @staticmethod
    def invalid_quantity_checks(q):
        return [
            ("responsivity_above_one_rejected", lambda r: q(r).update(quantity="responsivity", value=1.2, unit="A/W")),
            ("negative_capacitance_rejected", lambda r: q(r).update(quantity="capacitance", value=-6, unit="pF")),
            ("bandwidth_in_hz_rejected", lambda r: q(r).update(quantity="bandwidth", value=4e6, unit="Hz")),
        ]


db = Database(ROOT, AS_OF, __doc__)
main = db.main


if __name__ == "__main__":
    raise SystemExit(main())
