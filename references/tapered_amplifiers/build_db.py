"""Build the tapered-amplifier evidence views without importing the solver.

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
    topic = "tapered_amplifiers"
    line = "not_applicable"
    measurement = "amplifier_output"
    purpose = "Tapered-amplifier evidence for the SABES pump and seed"
    constrained_quantities = {"ase_density", "ase_fraction", "seed_power", "output_power"}
    quantity_error = "powers positive uW, mW or W; ASE fraction 0-100 percent; ASE density positive nW per 6 MHz or mW/nm"
    extra_members = ("NOTES.md", "reference_values.json")

    @staticmethod
    def valid_quantity(unit, values):
        if not all(_number(v) and v > 0 for v in values):
            return False
        return unit in ("uW", "mW", "W", "nW per 6 MHz", "mW/nm") or (unit == "percent" and all(v <= 100 for v in values))

    @staticmethod
    def invalid_quantity_checks(q):
        return [
            ("ase_fraction_above_unity_rejected", lambda r: q(r).update(quantity="ase_fraction", value=101, unit="percent")),
            ("negative_seed_power_rejected", lambda r: q(r).update(quantity="seed_power", value=-20, unit="mW")),
            ("ase_density_in_db_rejected", lambda r: q(r).update(quantity="ase_density", value=72, unit="dB")),
        ]


db = Database(ROOT, AS_OF, __doc__)
main = db.main


if __name__ == "__main__":
    raise SystemExit(main())
