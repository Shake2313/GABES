"""Build and verify paper evidence databases without importing the solver.

The folder adapters supply the scientific constraints and fixture cases.
Paths, source checks, serialization and content hashes have a single owner.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import io
import json
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path


UNIT_ALIASES = {"µW": "uW", "μW": "uW", "µm": "um", "μm": "um", "°C": "degC", "%": "percent"}


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def quantities(exp):
    for role in ("conditions", "results"):
        for index, item in enumerate(exp.get(role, [])):
            yield role, index, item


def finite_numbers(value):
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(finite_numbers(v) for v in value.values())
    if isinstance(value, list):
        return all(finite_numbers(v) for v in value)
    return True


def evidence_verification(item, source):
    return item.get("verification", "full_text_checked" if source.get("access") == "full_text" else "metadata_only")


def display_value(q):
    if q["value_type"] == "not_reported":
        return "미보고"
    value = f"{q['lower']} … {q['upper']}" if q["value_type"] == "range" else str(q["value"])
    prefix = {"approximate": "≈", "lower_bound": "≥", "upper_bound": "≤"}.get(q["value_type"], "")
    return f"{prefix}{value} {q['unit']}".strip()


def csv_bytes(rows, preferred):
    fields = preferred + sorted(set().union(*(r.keys() for r in rows)) - set(preferred)) if rows else preferred
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: json.dumps(v, ensure_ascii=False, allow_nan=False) if isinstance(v, (dict, list)) else v for k, v in row.items()})
    return stream.getvalue().encode("utf-8-sig")


def source_columns(source):
    return {"source_url": source.get("url"), "source_path": source.get("path"),
            "source_sha256": source.get("sha256"), "source_access": source.get("access"),
            "source_version": source.get("version")}


def cell(value):
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, allow_nan=False)
    return str(value)


class ExperimentDatabase:
    """One evidence collection. Subclasses supply its quantity and export rules."""

    extra_members = ()
    extra_columns = ()

    def __init__(self, root, as_of, description):
        self.root = root
        self.repo = root.parents[1]
        self.as_of = as_of
        self.description = description

    def database_metadata(self):
        return {}

    def check_policy(self, papers, payload, check):
        """Collections with a user-designated reference check it here."""

    def read_records(self):
        records = []
        for path in sorted((self.root / "papers").glob("*.json")):
            paper = json.loads(path.read_text(encoding="utf-8-sig"))
            if path.stem != paper.get("paper_id"):
                raise ValueError(f"{path.name}: filename must match paper_id")
            records.append(paper)
        return records

    def source_path(self, path):
        """Allow repository-local reuse, including ../, but no external paths."""
        if not isinstance(path, str) or not path or "\\" in path or ":" in path:
            raise ValueError("source path must be a relative POSIX path")
        relative = Path(path)
        target = (self.root / relative).resolve()
        if relative.is_absolute() or not target.is_relative_to(self.repo):
            raise ValueError("source path outside repository")
        return target

    def validate(self, papers, *, check_files=True):
        import jsonschema

        schema = json.loads((self.root / "schema.json").read_text(encoding="utf-8"))
        validator = jsonschema.Draft202012Validator(schema)
        errors, warnings = [], []
        ids, exp_ids, finding_ids = set(), set(), set()
        experiment_count = quantity_count = source_count = finding_count = 0
        if not papers:
            errors.append("no canonical paper records")
        for paper in papers:
            pid = paper.get("paper_id", "MISSING") if isinstance(paper, dict) else "MISSING"
            if pid in ids:
                errors.append(f"duplicate paper_id {pid}")
            ids.add(pid)
            schema_errors = list(validator.iter_errors(paper))
            errors.extend(f"{pid}/{'.'.join(map(str, e.absolute_path))}: {e.message}" for e in schema_errors)
            if schema_errors:
                continue
            if not finite_numbers(paper):
                errors.append(f"{pid}: nonfinite numeric value")
            source_map = {s["source_id"]: s for s in paper["sources"]}
            if len(source_map) != len(paper["sources"]):
                errors.append(f"{pid}: duplicate source_id")
            source_count += len(paper["sources"])
            for source in paper["sources"]:
                label = f"{pid}/{source['source_id']}"
                path = source.get("path")
                if source["access"] != "full_text":
                    warnings.append(f"{label}: {source['access']}; evidence must be marked metadata_only")
                if not path:
                    if source["access"] == "full_text":
                        warnings.append(f"{label}: full text inspected online; no local snapshot")
                        if not source.get("access_method") or not source.get("access_note"):
                            errors.append(f"{label}: online full text needs access_method and access_note")
                    continue
                try:
                    target = self.source_path(path)
                except ValueError as exc:
                    errors.append(f"{label}: {exc}")
                    continue
                if not source.get("sha256"):
                    errors.append(f"{label}: local source lacks checksum")
                if not check_files:
                    continue
                if not target.is_file():
                    errors.append(f"{label}: source missing {path}")
                    continue
                content = target.read_bytes()
                if hashlib.sha256(content).hexdigest() != source.get("sha256"):
                    errors.append(f"{label}: checksum mismatch {path}")
                if target.suffix.lower() == ".pdf":
                    if not content[:1024].lstrip().startswith(b"%PDF"):
                        errors.append(f"{label}: invalid PDF header")
                        continue
                    try:
                        import pymupdf
                        with pymupdf.open(target) as document:
                            if source.get("pages") != len(document):
                                errors.append(f"{label}: PDF page count mismatch ({source.get('pages')} != {len(document)})")
                    except Exception as exc:
                        errors.append(f"{label}: PDF unreadable: {exc}")

            def check_evidence(item, label):
                source = source_map.get(item.get("source_id"))
                if source is None:
                    errors.append(f"{label}: unknown source")
                    return
                if not item.get("locator", "").strip():
                    errors.append(f"{label}: missing locator")
                if source["access"] != "full_text" and item.get("verification") != "metadata_only":
                    errors.append(f"{label}: non-full-text evidence requires explicit metadata_only verification")

            for exp in paper["experiments"]:
                experiment_count += 1
                eid = f"{pid}/{exp['experiment_id']}"
                if eid in exp_ids:
                    errors.append(f"duplicate experiment_id {eid}")
                exp_ids.add(eid)
                for role, index, q in quantities(exp):
                    quantity_count += 1
                    label = f"{eid}/{role}/{index} {q['quantity']}"
                    if q["value_type"] == "not_reported":
                        if q.get("source_id"):
                            check_evidence(q, label)
                        continue
                    check_evidence(q, label)
                    if q["value_type"] == "range" and q["lower"] > q["upper"]:
                        errors.append(f"{label}: reversed interval")
                    if q["quantity"] in self.constrained_quantities:
                        values = (q.get("lower"), q.get("upper")) if q["value_type"] == "range" else (q["value"],)
                        if not self.valid_quantity(q["unit"], values):
                            errors.append(f"{label}: {self.quantity_error}")
            for finding in paper["findings"]:
                finding_count += 1
                fid = f"{pid}/{finding['finding_id']}"
                if fid in finding_ids:
                    errors.append(f"duplicate finding_id {fid}")
                finding_ids.add(fid)
                check_evidence(finding, fid)
        valid_objects = [p for p in papers if isinstance(p, dict)]
        return {
            "schema_version": 1, "validation_date": self.as_of,
            "status": "PASS" if not errors else "FAIL", "paper_count": len(papers),
            "experiment_count": experiment_count, "quantity_count": quantity_count,
            "finding_count": finding_count, "source_count": source_count,
            "study_type_counts": dict(Counter(p.get("study_type", "missing") for p in valid_objects)),
            "full_text_paper_count": sum(any(s.get("access") == "full_text" for s in p.get("sources", []) if isinstance(s, dict)) for p in valid_objects),
            "errors": errors, "warnings": warnings,
            "scope": "Structure, evidence links, source bytes and page counts; scientific interpretation requires source review.",
        }

    def export_tables(self, papers):
        paper_rows, experiment_rows, observation_rows, finding_rows = [], [], [], []
        for p in papers:
            pid = p["paper_id"]
            paper_rows.append(dict(paper_id=pid, title=p["title"], authors=p["authors"], year=p["year"],
                study_type=p["study_type"], topics=p["topics"], **p["publication"], **p["scope"],
                apparatus_group=p.get("apparatus_group"), experiment_count=len(p["experiments"]),
                finding_count=len(p["findings"]), source_urls=[s["url"] for s in p["sources"]],
                full_text_available=any(s["access"] == "full_text" for s in p["sources"])))
            sm = {s["source_id"]: s for s in p["sources"]}
            for exp in p["experiments"]:
                row = dict(paper_id=pid, experiment_id=exp["experiment_id"], title=p["title"], study_type=p["study_type"],
                           label=exp["label"], kind=exp["kind"], inclusion=p["scope"]["inclusion"], notes=exp.get("notes", []))
                for key in ("species", "line", "configuration", "measurement", "seed_mode", *self.extra_columns):
                    row[key] = exp.get(key, p["scope"].get(key))
                row["apparatus_group"] = exp.get("apparatus_group", p.get("apparatus_group"))
                verifications = set()
                for role, index, q in quantities(exp):
                    name = q["quantity"]
                    source = sm.get(q.get("source_id"), {})
                    verification = evidence_verification(q, source) if q["value_type"] != "not_reported" else "not_reported"
                    verifications.add(verification)
                    value = display_value(q) + (" [metadata_only]" if verification == "metadata_only" else "")
                    row[name] = " | ".join(filter(None, (row.get(name, ""), value)))
                    observation_rows.append({"paper_id": pid, "experiment_id": exp["experiment_id"],
                        "observation_id": f"{pid}/{exp['experiment_id']}/{role}/{index}", "role": role, **q,
                        "normalized_unit": UNIT_ALIASES.get(q["unit"], q["unit"]),
                        "verification": verification,
                        **source_columns(source)})
                row["evidence_verification"] = sorted(verifications)
                experiment_rows.append(row)
            for finding in p["findings"]:
                source = sm[finding["source_id"]]
                finding_rows.append({"paper_id": pid, "title": p["title"], "study_type": p["study_type"], **finding,
                    "verification": evidence_verification(finding, source), **source_columns(source)})
        return {
            "papers.csv": csv_bytes(paper_rows, ["paper_id", "title", "authors", "year", "study_type", "topics", "journal", "doi", "arxiv_id", "status", "inclusion", "full_text_available", "experiment_count", "finding_count"]),
            "experiments.csv": csv_bytes(experiment_rows, ["paper_id", "experiment_id", "title", "study_type", "label", "kind", "inclusion", "species", "line", "configuration", "measurement", "seed_mode", "apparatus_group", "evidence_verification"]),
            "observations.csv": csv_bytes(observation_rows, ["paper_id", "experiment_id", "observation_id", "role", "quantity", "value", "lower", "upper", "unit", "normalized_unit", "value_type", "verification", "basis", "reference", "plane", "locator", "evidence", "notes", "source_id", "source_url", "source_path", "source_sha256", "source_access"]),
            "findings.csv": csv_bytes(finding_rows, ["paper_id", "finding_id", "title", "study_type", "category", "claim", "model_implication", "verification", "source_id", "locator", "source_url", "source_path", "source_sha256", "source_access"]),
        }

    def build_outputs(self, papers, receipt):
        outputs = self.export_tables(papers)
        outputs["database.json"] = json_bytes({"schema_version": 1, "as_of": self.as_of,
            "purpose": self.purpose, **self.database_metadata(), "unit_aliases": UNIT_ALIASES, "papers": papers})
        outputs["validation.json"] = json_bytes(receipt)
        template = (self.root / "viewer.html").read_text(encoding="utf-8")
        data = json.dumps(papers, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c").replace("&", "\\u0026")
        receipt_data = json.dumps(receipt, ensure_ascii=False).replace("<", "\\u003c").replace("&", "\\u0026")
        outputs["index.html"] = template.replace("__DB_DATA__", data).replace("__DB_RECEIPT__", receipt_data).encode("utf-8")
        members = sorted((self.root / "papers").glob("*.json")) + [self.root / name for name in (
            "SCHEMA.md", "schema.json", "build_db.py", "verify_db.py", "viewer.html", "README.md", "SEARCH.md", "REVIEW.md",
            *self.extra_members)]
        hashes = {p.relative_to(self.root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in members if p.is_file()}
        shared = Path(__file__).resolve()
        hashes[f"../{shared.name}"] = hashlib.sha256(shared.read_bytes()).hexdigest()
        hashes.update({name: hashlib.sha256(content).hexdigest() for name, content in outputs.items()})
        outputs["manifest.json"] = json_bytes({"as_of": self.as_of, "files": dict(sorted(hashes.items())),
            "sources": {s["path"]: s.get("sha256") for p in papers for s in p["sources"] if s.get("path")}})
        return outputs

    def stale_outputs(self, outputs):
        return [name for name, content in outputs.items() if not (self.root / name).is_file() or (self.root / name).read_bytes() != content]

    def main(self):
        parser = argparse.ArgumentParser(description=self.description)
        parser.add_argument("--check", action="store_true", help="Validate and compare generated bytes; write nothing")
        args = parser.parse_args()
        try:
            papers = self.read_records()
            receipt = self.validate(papers)
            if receipt["status"] == "PASS":
                outputs = self.build_outputs(papers, receipt)
                if args.check:
                    stale = self.stale_outputs(outputs)
                    receipt = {**receipt, "stale_outputs": stale}
                    if stale:
                        receipt["status"] = "FAIL"
                        receipt["errors"] = ["stale or missing generated views: " + ", ".join(stale)]
                else:
                    for name, content in outputs.items():
                        (self.root / name).write_bytes(content)
            print(json.dumps(receipt, ensure_ascii=False, indent=2))
            return 0 if receipt["status"] == "PASS" else 1
        except (ValueError, OSError) as exc:
            print(json.dumps({"status": "FAIL", "errors": [str(exc)]}, ensure_ascii=False))
            return 1

    def fixture(self):
        """Small validation fixture, never emitted into the literature database."""
        return [{
            "schema_version": 1, "paper_id": "validation_fixture", "title": "Validation fixture",
            "authors": ["Fixture"], "year": 2000, "publication": {"status": "fixture"},
            "study_type": "theory", "topics": ["validator_fixture"],
            "scope": {"species": "Rb", "line": self.line, "configuration": self.topic,
                      "measurement": self.measurement,
                      "inclusion": "context_only", "reason": "Validation fixture only"},
            "sources": [{"source_id": "main", "url": "https://example.invalid/fixture", "access": "full_text",
                         "version": "fixture", "path": None, "access_method": "fixture", "access_note": "Fixture only"}],
            "experiments": [{"experiment_id": "case", "label": "Fixture case", "kind": "theory_prediction",
                "conditions": [{"quantity": "pump_power", "value": 1, "unit": "mW", "value_type": "reported",
                                "source_id": "main", "locator": "Fixture p. 1"}], "results": []}],
            "findings": [{"finding_id": "result", "claim": "Fixture claim", "source_id": "main",
                          "locator": "Fixture p. 1", "category": "fixture", "model_implication": "Fixture only"}],
        }]

    def verify(self):
        papers = self.read_records()
        checks = []

        def check(name, okay, detail=None):
            checks.append({"id": name, "status": "PASS" if okay else "FAIL", "detail": detail})

        receipt = self.validate(papers)
        check("schema_evidence_source_hashes_pdf_pages", receipt["status"] == "PASS", receipt)
        if receipt["status"] != "PASS":
            result = {"date": self.as_of, "origin": f"⟦AI⟧ Focused {self.topic} DB verification", "status": "FAIL", "checks": checks}
            (self.root / "validation_detail.json").write_bytes(json_bytes(result))
            print(json.dumps({"status": "FAIL", "failed": [c["id"] for c in checks]}))
            return 1

        payload = json.loads((self.root / "database.json").read_text(encoding="utf-8"))
        check("combined_json_lossless", payload["papers"] == papers)
        outputs = self.build_outputs(papers, receipt)
        stale = self.stale_outputs(outputs)
        check("all_generated_views_and_manifest_fresh", not stale, stale)
        tables = {}
        expected_counts = {"papers.csv": len(papers), "experiments.csv": receipt["experiment_count"],
                           "observations.csv": receipt["quantity_count"], "findings.csv": receipt["finding_count"]}
        for name, expected in expected_counts.items():
            content = (self.root / name).read_bytes()
            tables[name] = list(csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline="")))
            check(name + "_encoding_and_row_count", content.startswith(b"\xef\xbb\xbf") and len(tables[name]) == expected,
                  {"expected": expected, "actual": len(tables[name])})

        errors = []
        rows = {row["observation_id"]: row for row in tables["observations.csv"]}
        for p in papers:
            sources = {s["source_id"]: s for s in p["sources"]}
            for exp in p["experiments"]:
                for role, index, q in quantities(exp):
                    key = f"{p['paper_id']}/{exp['experiment_id']}/{role}/{index}"
                    row = rows.get(key, {})
                    for field, value in q.items():
                        if field == "verification" and q["value_type"] == "not_reported":
                            continue
                        if row.get(field) != cell(value):
                            errors.append(f"{key}: {field}")
                    source = sources.get(q.get("source_id"), {})
                    verification = evidence_verification(q, source) if q["value_type"] != "not_reported" else "not_reported"
                    if row.get("normalized_unit") != UNIT_ALIASES.get(q["unit"], q["unit"]) or row.get("verification") != verification:
                        errors.append(f"{key}: normalized unit or evidence status")
                    if row.get("source_sha256") != cell(source.get("sha256")):
                        errors.append(f"{key}: source checksum")
        check("observations_all_fields_roundtrip", not errors, errors)

        errors = []
        rows = {(r["paper_id"], r["finding_id"]): r for r in tables["findings.csv"]}
        for p in papers:
            sources = {s["source_id"]: s for s in p["sources"]}
            for finding in p["findings"]:
                row = rows.get((p["paper_id"], finding["finding_id"]), {})
                if any(row.get(key) != cell(value) for key, value in finding.items()):
                    errors.append(f"{p['paper_id']}/{finding['finding_id']}: fields")
                if row.get("verification") != evidence_verification(finding, sources[finding["source_id"]]):
                    errors.append(f"{p['paper_id']}/{finding['finding_id']}: evidence status")
        check("findings_all_fields_and_verification_roundtrip", not errors, errors)

        # A changed expected view must be detected without touching the actual file.
        changed = dict(outputs)
        changed["index.html"] += b"\nSTALE PROBE"
        check("stale_html_detected", "index.html" in self.stale_outputs(changed))
        before = {name: (self.root / name).stat().st_mtime_ns for name in outputs}
        command = subprocess.run([sys.executable, str(self.root / "build_db.py"), "--check"],
                                 cwd=self.root, capture_output=True, text=True, encoding="utf-8")
        after = {name: (self.root / name).stat().st_mtime_ns for name in outputs}
        check("check_command_read_only", command.returncode == 0 and before == after,
              {"returncode": command.returncode, "output_files_untouched": before == after})

        nominal = self.fixture()
        check("minimal_fixture_valid", self.validate(nominal, check_files=False)["status"] == "PASS")

        configurations = copy.deepcopy(nominal)
        parent_scope = {"species": "87Rb", "line": "D1", "configuration": self.topic,
                        "measurement": "vacuum_quadrature", "seed_mode": "vacuum_input"}
        configurations[0]["scope"].update(parent_scope)
        configurations[0]["apparatus_group"] = "source_lab"
        override = copy.deepcopy(configurations[0]["experiments"][0])
        override.update(experiment_id="seeded_case", species="85Rb", line="D2",
                        configuration="seeded_sensor", measurement="polarization_noise",
                        seed_mode="squeezed_input", apparatus_group="sensor_lab")
        configurations[0]["experiments"].append(override)
        exported = self.export_tables(configurations)["experiments.csv"].decode("utf-8-sig")
        rows = {r["experiment_id"]: r for r in csv.DictReader(io.StringIO(exported, newline=""))}
        fields = [*parent_scope, "apparatus_group"]
        expected_parent = {**parent_scope, "apparatus_group": "source_lab"}
        check("experiment_metadata_inheritance_and_overrides",
              all(rows["case"][key] == expected_parent[key] and rows["seeded_case"][key] == override[key] for key in fields))

        def q(records):
            return records[0]["experiments"][0]["conditions"][0]

        mutations = [
            ("duplicate_papers_rejected", lambda r: r.append(copy.deepcopy(r[0]))),
            ("duplicate_experiments_rejected", lambda r: r[0]["experiments"].append(copy.deepcopy(r[0]["experiments"][0]))),
            ("duplicate_findings_rejected", lambda r: r[0]["findings"].append(copy.deepcopy(r[0]["findings"][0]))),
            ("duplicate_sources_rejected", lambda r: r[0]["sources"].append(copy.deepcopy(r[0]["sources"][0]))),
            ("unknown_quantity_source_rejected", lambda r: q(r).update(source_id="missing")),
            ("unknown_finding_source_rejected", lambda r: r[0]["findings"][0].update(source_id="missing")),
            ("absent_value_rejected", lambda r: q(r).update(value=None)),
            ("missing_is_not_zero", lambda r: q(r).update(value_type="not_reported", value=0)),
            ("derived_formula_required", lambda r: q(r).update(value_type="derived", derivation={})),
            ("reversed_interval_rejected", lambda r: q(r).update(value_type="range", value=None, lower=2, upper=1)),
            ("nonfinite_value_rejected", lambda r: q(r).update(value=float("nan"))),
            ("empty_locator_rejected", lambda r: q(r).update(locator="")),
            *self.invalid_quantity_checks(q),
            ("repository_escape_rejected", lambda r: r[0]["sources"][0].update(path="../../../../outside.pdf", sha256="0" * 64)),
            ("abstract_not_fulltext_rejected", lambda r: r[0]["sources"][0].update(access="abstract_only")),
            ("online_fulltext_audit_required", lambda r: r[0]["sources"][0].pop("access_note")),
        ]
        for name, mutate in mutations:
            bad = copy.deepcopy(nominal)
            mutate(bad)
            rejected = self.validate(bad, check_files=False)
            check(name, rejected["status"] == "FAIL", rejected["errors"])

        metadata = copy.deepcopy(nominal)
        metadata[0]["sources"][0]["access"] = "abstract_only"
        q(metadata)["verification"] = "metadata_only"
        metadata[0]["findings"][0]["verification"] = "metadata_only"
        check("explicit_metadata_only_supported", self.validate(metadata, check_files=False)["status"] == "PASS")
        metadata_exports = self.build_outputs(metadata, self.validate(metadata, check_files=False))
        check("metadata_only_visible_in_experiment_summary", b"[metadata_only]" in metadata_exports["experiments.csv"])
        theory = copy.deepcopy(nominal)
        theory[0]["experiments"] = []
        check("theory_without_experiments_supported", self.validate(theory, check_files=False)["status"] == "PASS")

        local = next(((pi, si) for pi, p in enumerate(papers) for si, s in enumerate(p["sources"]) if s.get("path")), None)
        if local:
            bad = copy.deepcopy(papers)
            bad[local[0]]["sources"][local[1]]["sha256"] = "0" * 64
            invalid = self.validate(bad)
            check("source_checksum_corruption_rejected", invalid["status"] == "FAIL" and any("checksum mismatch" in e for e in invalid["errors"]))
        else:
            check("source_checksum_corruption_rejected", False, "No local source available to exercise checksum validation")

        self.check_policy(papers, payload, check)
        result = {"date": self.as_of, "origin": f"⟦AI⟧ Focused {self.topic} DB verification",
                  "status": "PASS" if all(c["status"] == "PASS" for c in checks) else "FAIL", "checks": checks,
                  "scope": "Data structure, evidence provenance and exports only; no solver, fit or scientific acceptance test."}
        (self.root / "validation_detail.json").write_bytes(json_bytes(result))
        print(json.dumps({"status": result["status"], "checks": len(checks), "failed": [c["id"] for c in checks if c["status"] != "PASS"]}, ensure_ascii=False))
        return 0 if result["status"] == "PASS" else 1
