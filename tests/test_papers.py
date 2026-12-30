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
    named = {file for n in entries.values() for file in n["sources"]}
    assert all((ROOT / file).is_file() for file in named)
    # The first view must cover every scheme and every node, including those
    # outside the registered front-end choices and those with no OBE ancestor.
    landing = text.split('class="phy endpoint"', 1)[0].split('id="map"', 1)[1]
    assert {"path", "ops", "quotient", "loop"} <= set(re.findall(r'data-mode="([^"]+)"', landing))
    zoom = json.loads(text.split('id="zp-dataset">', 1)[1].split("</script>", 1)[0])
    assert list(zoom["tabs"])[:2] == ["all", "common"]
    assert set(zoom["tabs"]) == {"all", *data["groups"]}
    schemes = [g for _, groups, _ in zoom["families"].values() for g in groups]
    assert sorted(schemes) == sorted(data["groups"].keys() - {"common"})
    bundles = zoom["clusters"].values()
    assert sorted(k for b in bundles for k in b["members"]) == sorted(entries)
    for b in bundles:
        assert {entries[k]["group"] for k in b["members"]} == {b["g"]}, b["title"]
    assert "(docs/ai_documentation.md)" in (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert (ROOT / "docs/ai_documentation.md").is_file()


def test_atlas_control_keys_and_worked_example():
    """Keep the experimentalist notes tied to editable scheme inputs."""
    import json
    import math

    from gabes.jasperse import jasperse_distributed_noise
    from gabes.schemes import all_schemes

    page, = PAPERS.glob("*quotient_structure*.html")
    html = page.read_text(encoding="utf-8")
    data = json.loads(html.split('id="physics-data">', 1)[1].split("</script>", 1)[0])
    available = {scheme.name: {p.name for p in scheme.param_schema()
                               if not p.hidden and p.control != "derived_slider"}
                 for scheme in all_schemes()}
    aliases = {"rydberg": "rydberg_eit", "sfwm": "fwm", "sabes": "fwm", "beam": "fwm"}
    for node in data["nodes"]:
        group = node["group"]
        keys = set(node["controls"])
        assert len(keys) == len(node["controls"])
        if group == "common":
            assert any(keys <= valid for valid in available.values()), node["id"]
        else:
            assert keys <= available.get(aliases.get(group, group), set()), node["id"]
    example = html.split('<section id="example"', 1)[1].split("</section>", 1)[0]
    rows = re.findall(r'<td>([\d.]+)</td><td>([\d.]+)</td><td>−([\d.]+) dB</td>', example)
    assert len(rows) == 3
    response = jasperse_distributed_noise(math.acosh(math.sqrt(3)), .8, .8)
    predicted = [1 / 5, float(response["NF"]), .2 + .8 / 5]
    for (cell, detected, magnitude), noise in zip(rows, predicted):
        assert float(cell) == round(noise, 6)
        assert float(detected) == round(.2 + .8 * noise, 6)
        assert -float(magnitude) == round(10 * math.log10(.2 + .8 * noise), 2)


def test_edition_digests_and_offline_book_links():
    """The public inventory and the atlas must select the same exact copy."""
    from hashlib import sha256

    index = (PAPERS / "README.md").read_text(encoding="utf-8")
    files = _listed()
    for name in files:
        row, = (line for line in index.splitlines() if line.startswith(f"| `{name}` |"))
        digest = sha256((PAPERS / name).read_bytes()).hexdigest()
        assert f'`{digest[:16]}…`' in row
    book, = (name for name in files if name.startswith("squeezing_analytic_reconstruction_"))
    atlas, = (name for name in files if name.endswith(".html"))
    page = (PAPERS / atlas).read_text(encoding="utf-8")
    references = re.findall(r'href="([^"]*squeezing_analytic_reconstruction_[^"]+\.pdf)"', page)
    assert set(references) == {book}
