"""Build the Rydberg-EIT literature evidence views without importing the solver.

Canonical input: papers/*.json. Run --check to validate and detect stale views
without writing files. Paths resolve from this file, independent of cwd.
"""
from __future__ import annotations

from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
AS_OF = "2026-11-03"
SENSITIVITIES = {"field_sensitivity", "psn_field_sensitivity", "sql_field_sensitivity"}

# Direct CLI invocation must also work outside the repository, without a path mutation.
_spec = spec_from_file_location("_experiment_db", ROOT.parent / "_experiment_db.py")
_shared = module_from_spec(_spec)
_spec.loader.exec_module(_shared)


class Database(_shared.ExperimentDatabase):
    topic = "Rydberg-EIT"
    line = "D2"
    measurement = "rf_field"
    purpose = "Rydberg-EIT electrometry literature evidence"
    constrained_quantities = SENSITIVITIES
    quantity_error = "field sensitivity must be positive numeric field per sqrt(Hz)"
    extra_members = ("reference_policy.json", "research_sources.json", "_collect_sources.py", "_curate_records.py")
    extra_columns = ("reference_role",)

    @staticmethod
    def valid_quantity(unit, values):
        return "/sqrt(Hz)" in unit and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 for v in values)

    def database_metadata(self):
        policy = json.loads((self.root / "reference_policy.json").read_text(encoding="utf-8"))
        return {"reference_policy": policy}

    def check_policy(self, papers, payload, check):
        policy = self.database_metadata()["reference_policy"]
        gold = [p for p in papers if p["scope"].get("reference_role") == "gold_reference"]
        check("user_adopted_gold_reference_preserved", len(gold) == 1
              and gold[0]["paper_id"] == policy["gold_reference_paper_id"] == "ju_2026_preprint"
              and gold[0].get("reference_designation") == policy
              and policy["origin"] == "direct_user_request"
              and payload["reference_policy"] == policy)

    @staticmethod
    def invalid_quantity_checks(q):
        return [
            ("negative_sensitivity_rejected", lambda r: q(r).update(quantity="field_sensitivity", value=-3, unit="nV/cm/sqrt(Hz)")),
            ("nonnumeric_sensitivity_rejected", lambda r: q(r).update(quantity="field_sensitivity", value="three", unit="nV/cm/sqrt(Hz)")),
            ("minimum_field_as_sensitivity_rejected", lambda r: q(r).update(quantity="field_sensitivity", value=3, unit="nV/cm")),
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
