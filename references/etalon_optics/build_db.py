"""Build the etalon-optics evidence views without importing the solver.

Canonical input: papers/*.json. Run --check to validate and detect stale views
without writing files. Paths resolve from this file, independent of cwd.
"""
from __future__ import annotations

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

ROOT = Path(__file__).resolve().parent
AS_OF = "2026-12-28"

# Direct CLI invocation must also work outside the repository, without a path mutation.
_spec = spec_from_file_location("_experiment_db", ROOT.parent / "_experiment_db.py")
_shared = module_from_spec(_spec)
_spec.loader.exec_module(_shared)


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


class Database(_shared.ExperimentDatabase):
    topic = "etalon_optics"
    line = "not_applicable"
    measurement = "spectral_transmission"
    purpose = "Etalon optics evidence for the SABES seed filter"
    constrained_quantities = {"peak_transmission", "free_spectral_range", "fwhm", "net_finesse"}
    quantity_error = "transmission must be 0-100 percent; FSR and FWHM positive GHz; finesse positive and dimensionless"
    extra_members = ("NOTES.md", "calculator_readings.json")

    @staticmethod
    def valid_quantity(unit, values):
        if not all(_number(v) and v > 0 for v in values):
            return False
        return unit in ("GHz", "1") or (unit == "percent" and all(v <= 100 for v in values))

    @staticmethod
    def invalid_quantity_checks(q):
        return [
            ("transmission_above_unity_rejected", lambda r: q(r).update(quantity="peak_transmission", value=101, unit="percent")),
            ("negative_fsr_rejected", lambda r: q(r).update(quantity="free_spectral_range", value=-17, unit="GHz")),
            ("fwhm_in_wavelength_rejected", lambda r: q(r).update(quantity="fwhm", value=2, unit="pm")),
        ]


db = Database(ROOT, AS_OF, __doc__)
main = db.main


if __name__ == "__main__":
    raise SystemExit(main())
