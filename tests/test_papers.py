"""docs/papers holds the current scientific editions shipped with GABES main.

Repository split, user decision R4 (docs/repo_restructure/README.md): main
keeps only the latest editions; sources, history and the publication policy
live in the archive repository.
"""
import re
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
PAPERS = ROOT / "docs" / "papers"


def _listed():
    table = (PAPERS / "README.md").read_text(encoding="utf-8")
    return {unquote(m) for m in re.findall(r"\]\(([^)/]+\.(?:pdf|html))\)", table)}


def test_every_listed_edition_exists_and_nothing_else_ships():
    listed = _listed()
    assert len(listed) == 3
    present = {p.name for p in PAPERS.iterdir() if p.suffix in (".pdf", ".html")}
    assert present == listed


def test_readme_links_each_current_edition():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for name in _listed():
        assert f"(docs/papers/{name})" in readme


def test_published_physics_map_covers_registered_schemes_and_outputs():
    """Catch drift in the public checkout even before the next archive release."""
    import json
    from graphlib import TopologicalSorter

    from gabes.schemes import choices

    page, = PAPERS.glob("*quotient_structure*.html")
    text = page.read_text(encoding="utf-8")
    data = json.loads(text.split('id="physics-data">', 1)[1].split("</script>", 1)[0])
    entries = {node["id"]: node for node in data["nodes"]}
    assert len(entries) == len(data["nodes"])
    parents = {k: node["parents"] for k, node in entries.items()}
    assert set(TopologicalSorter(parents).static_order()) == set(entries)
    results = [k for k, node in entries.items() if node["kind"] == "result"]
    published = re.findall(r'<a class="phy endpoint"[^>]* href="#p-([^"]+)"', text)
    assert sorted(published) == sorted(results)
    aliases = {"rydberg_eit": "rydberg"}
    scheme_groups = {aliases.get(choice.name, choice.name) for choice in choices()}
    assert scheme_groups | {"sfwm", "sabes", "beam"} <= {entries[k]["group"] for k in results}
    assert all((ROOT / file).is_file() for n in entries.values() for file in n["sources"])
    assert "(docs/ai_documentation.md)" in (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert (ROOT / "docs/ai_documentation.md").is_file()
