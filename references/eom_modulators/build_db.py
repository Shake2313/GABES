"""Build the electro-optic modulator evidence views without importing the solver.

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
    topic = "eom_modulators"
    line = "not_applicable"
    measurement = "sideband_spectrum"
    purpose = "Electro-optic modulator evidence for the SABES seed"
    constrained_quantities = {"half_wave_voltage", "insertion_loss", "line_power_share", "modulation_index"}
    quantity_error = "half-wave voltage positive V; insertion loss positive dB; line share 0-100 percent; index positive and dimensionless"
    extra_members = ("NOTES.md", "reference_values.json")

    @staticmethod
    def valid_quantity(unit, values):
        if not all(_number(v) and v > 0 for v in values):
            return False
        return unit in ("V", "dB", "1") or (unit == "percent" and all(v <= 100 for v in values))

    @staticmethod
    def invalid_quantity_checks(q):
        return [
            ("line_share_above_unity_rejected", lambda r: q(r).update(quantity="line_power_share", value=101, unit="percent")),
            ("negative_vpi_rejected", lambda r: q(r).update(quantity="half_wave_voltage", value=-4, unit="V")),
            ("vpi_in_dbm_rejected", lambda r: q(r).update(quantity="half_wave_voltage", value=18, unit="dBm")),
        ]


db = Database(ROOT, AS_OF, __doc__)
main = db.main


if __name__ == "__main__":
    raise SystemExit(main())
