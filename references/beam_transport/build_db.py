"""Build the beam-transport evidence views without importing the solver.

Canonical input: papers/*.json. Run --check to validate and detect stale views
without writing files. Paths resolve from this file, independent of cwd.
"""
from __future__ import annotations

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

ROOT = Path(__file__).resolve().parent
AS_OF = "2026-12-29"

# Direct CLI invocation must also work outside the repository, without a path mutation.
_spec = spec_from_file_location("_experiment_db", ROOT.parent / "_experiment_db.py")
_shared = module_from_spec(_spec)
_spec.loader.exec_module(_shared)


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


class Database(_shared.ExperimentDatabase):
    topic = "beam_transport"
    line = "not_applicable"
    measurement = "beam_transport"
    purpose = "Beam propagation evidence for the SABES beam module"
    constrained_quantities = {"focus_distance", "beam_waist", "transport_length", "beam_quality_m2"}
    quantity_error = "lengths positive um, mm or m; beam quality M2 at least 1"
    extra_members = ("NOTES.md", "reference_values.json")

    @staticmethod
    def valid_quantity(unit, values):
        if not all(_number(v) and v > 0 for v in values):
            return False
        return unit in ("um", "mm", "m") or (unit == "1" and all(v >= 1 for v in values))

    @staticmethod
    def invalid_quantity_checks(q):
        return [
            ("m2_below_one_rejected", lambda r: q(r).update(quantity="beam_quality_m2", value=0.9, unit="1")),
            ("negative_waist_rejected", lambda r: q(r).update(quantity="beam_waist", value=-0.5, unit="mm")),
            ("focus_in_diopters_rejected", lambda r: q(r).update(quantity="focus_distance", value=3.3, unit="1/m")),
        ]


db = Database(ROOT, AS_OF, __doc__)
main = db.main


if __name__ == "__main__":
    raise SystemExit(main())
