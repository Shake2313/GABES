"""Inspect a local SABES bench without registering a UI profile.

    python -m gabes_lab.tools.sabes_setup [--route probe] [--json]

Reads runs/sabes_private/setup.json or --setup PATH. Prints geometry to stdout.
Each route is its own Layout: overlapping beams can cross different planes on
the same optic, and a bypass is an alternative to the main path.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

from gabes_lab.blocks.io import dumps_json, read_json
from gabes_lab.blocks.paths import REPO_ROOT
from sabes.layout import BEAM_REFERENCE, Layout, Link, Node, link_inventory
from sabes.layout.lab_sim_gold import SIM_GOLD_PHYSICAL_LAYOUT, load_sim_gold_geometry
from sabes.layout.table import GEOMETRIC_CENTERLINE, PROVENANCE_DIAGRAM_ESTIMATE

DEFAULT_SETUP = REPO_ROOT / "runs" / "sabes_private" / "setup.json"


def load_setup(path=DEFAULT_SETUP) -> dict[str, Layout]:
    """Extend the dated physical routes, excluding the schematic continuation.

    A route lists the last shared optic followed by local stops. A reference
    starts at the input PBS. Only xy_pitch gives a geometric coordinate.
    A symbol_xy_pitch places a glyph with an unknown physical plane.
    """
    data = read_json(path)
    geometry = load_sim_gold_geometry()
    if data["base_record"] != geometry.record_id:
        raise ValueError("local setup and SABES geometry records differ")
    base = SIM_GOLD_PHYSICAL_LAYOUT
    coords = {optic.id: optic.xy_pitch for optic in geometry.optics}
    nodes = {key: base.node(key) for key in coords}
    planes = {}
    # Keep the existing display transform. Never infer distance from pixels.
    scale = base.display_grid[0]
    anchor = nodes["pbs_in"]
    x0, y0 = coords[anchor.id]
    for key, raw in data["optics"].items():
        if key in nodes:
            raise ValueError(f"cannot replace shared optic {key}")
        xy = raw.get("xy_pitch")
        x, y = xy if xy is not None else raw["symbol_xy_pitch"]
        if not all(math.isfinite(v) for v in (x, y)):
            raise ValueError(f"invalid coordinates for {key}")
        coords[key] = xy
        nodes[key] = Node(key, raw["label"], anchor.x + (x - x0) * scale,
                          anchor.y + (y - y0) * scale, kind=raw.get("kind", "optic"),
                          angle=raw.get("angle_deg", 0), note=raw.get("note", ""))
        planes[key] = f"{key}:{raw['plane']}"

    # Reuse the dated links, including beam-specific offsets and uncertainty.
    shared = {(link.beam, link.a, link.b): link for link in base.links
              if link.length_kind == GEOMETRIC_CENTERLINE}
    layouts = {}
    for name, stops in data["routes"].items():
        if name.startswith("sql_"):
            beam = BEAM_REFERENCE
            links = []
            first = "pbs_in"
            start_plane = "pbs_in:reference_output"
        else:
            beam = name
            links = [shared[name, seg.a, seg.b] for seg in geometry.route(name)]
            first = links[-1].b
            start_plane = links[-1].end_plane
        if not stops or stops[0] != first or (not links and len(stops) < 2):
            raise ValueError(f"{name} continuation must start at {first}")
        for a, b in zip(stops, stops[1:]):
            if b not in data["optics"]:
                raise ValueError(f"{name}: unknown local stop {b}")
            length = None
            if coords[a] is not None and coords[b] is not None:
                length = math.dist(coords[a], coords[b]) * geometry.pitch_mm / 1000
            links.append(Link(
                a, b, beam, path_m=length, provenance=PROVENANCE_DIAGRAM_ESTIMATE,
                length_kind=GEOMETRIC_CENTERLINE if length is not None else "",
                start_plane=start_plane, end_plane=planes[b],
                note=nodes[b].note,
            ))
            start_plane = planes[b]
        ordered = (nodes[links[0].a], *(nodes[link.b] for link in links))
        layouts[name] = Layout(
            key=f"local_{data['id']}_{name}", title=name,
            width=max(base.width, max(n.x + n.w for n in ordered)),
            height=max(base.height, max(n.y + n.h for n in ordered)),
            nodes=ordered, links=tuple(links), display_grid=base.display_grid,
        )
    return layouts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", type=Path, default=DEFAULT_SETUP)
    parser.add_argument("--route", help="show one arm, e.g. probe")
    parser.add_argument("--json", action="store_true", help="emit SABES link inventories")
    args = parser.parse_args(argv)
    try:
        routes = load_setup(args.setup)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    if args.route:
        if args.route not in routes:
            parser.error("available routes: " + ", ".join(routes))
        routes = {args.route: routes[args.route]}
    if args.json:
        print(dumps_json({k: [entry.as_dict() for entry in link_inventory(route)]
                          for k, route in routes.items()}), end="")
        return
    print("Diagram estimates in mm. Unknown planes have no assigned distance.")
    for name, route in routes.items():
        print(f"\n{name} from {route.nodes[0].id}      step / cumulative")
        total = 0.0
        for link in route.links:
            total = None if total is None or link.path_m is None else total + link.path_m
            node = route.node(link.b)
            print(f"  {node.id:<21} {_mm(link.path_m):>8} / {_mm(total):>8}  {node.label}")


def _mm(metres):
    return "unknown" if metres is None else f"{metres * 1000:.1f}"


if __name__ == "__main__":
    # Windows pipes may otherwise use CP949 for Unicode labels and JSON.
    sys.stdout.reconfigure(encoding="utf-8")
    main()
