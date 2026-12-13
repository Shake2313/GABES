"""Build the PSR literature evidence views without importing the solver.

Canonical input: papers/*.json. Run --check to validate and detect stale views
without writing files. Paths resolve from this file, independent of cwd.
"""
from __future__ import annotations

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
AS_OF = "2026-10-30"
REDUCTIONS = {"squeezing_measured", "squeezing_electronic_noise_subtracted", "squeezing_loss_corrected"}

# Direct CLI invocation must also work outside the repository, without a path mutation.
_spec = spec_from_file_location("_experiment_db", ROOT.parent / "_experiment_db.py")
_shared = module_from_spec(_spec)
_spec.loader.exec_module(_shared)


class Database(_shared.ExperimentDatabase):
    topic = "PSR"
    line = "D1"
    measurement = "quadrature"
    purpose = "PSR literature evidence and model-development context"
    constrained_quantities = REDUCTIONS
    quantity_error = "squeezing reduction must be nonnegative dB below SQL"

    @staticmethod
    def valid_quantity(unit, values):
        return unit == "dB" and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0 for v in values)

    @staticmethod
    def invalid_quantity_checks(q):
        return [
            ("negative_squeezing_reduction_rejected", lambda r: q(r).update(quantity="squeezing_measured", value=-3, unit="dB")),
            ("nonnumeric_squeezing_reduction_rejected", lambda r: q(r).update(quantity="squeezing_measured", value="three", unit="dB")),
        ]


db = Database(ROOT, AS_OF, __doc__)

# Preserve the folder-level Python API used by curation and verification tools.
UNIT_ALIASES = _shared.UNIT_ALIASES
json_bytes = _shared.json_bytes
quantities = _shared.quantities
finite_numbers = _shared.finite_numbers
evidence_verification = _shared.evidence_verification
display_value = _shared.display_value
csv_bytes = _shared.csv_bytes
source_columns = _shared.source_columns
read_records = db.read_records
source_path = db.source_path
validate = db.validate
export_tables = db.export_tables
build_outputs = db.build_outputs
stale_outputs = db.stale_outputs
main = db.main


if __name__ == "__main__":
    raise SystemExit(main())
