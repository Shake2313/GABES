"""Each menu entry and alias has one home, regardless of publication status."""
import json
from pathlib import Path

from gabes import schemes


def test_registered_theory_volumes():
    folder = Path(__file__).resolve().parents[1] / "docs" / "theory"
    books = json.loads((folder / "volumes.json").read_text(encoding="utf-8"))["volumes"]
    keys = {row["key"] for row in books}
    assert len(keys) == len(books)
    assert {r["key"] for r in books if r["kind"] == "standalone"} == {"AutoOD"}
    names = {entry.name for entry in schemes.choices()}
    assert names == {r["key"] for r in books if r["kind"] == "scheme"}
    assert keys == names | {"AutoOD"}
    aliases = [(a, r["key"]) for r in books for a in r["aliases"]]
    assert sorted(aliases) == sorted(schemes._ALIAS_PARENT.items())
    assert not keys.intersection(a for a, _ in aliases)
    for book in books:
        assert book["modes"] and book["title"]
        if book["edition_scope"]:
            assert {book["edition_scope"], *book.get("deferred", [])} == set(book["modes"])
    assert {r["key"] for r in books if r["edition_scope"]} == {"AutoOD", "fwm"}
