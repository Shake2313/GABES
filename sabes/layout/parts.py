"""
The Sim et al. table, as two layouts matching `references/IDS setup part *.png`.

Part 1 follows the order of the setup drawing with approximate spacing, and its
beams are traced (`trace.py`). Part 2 here is the schematic that carries the lengths
of the calculation; the table on screen is `lab_sim_gold.py`. Display positions
never enter the physics in either part.

Path lengths are the opposite: every one that carries physics is either a design
value (a telescope is afocal, so its lenses sit `f1 + f2` apart by definition) or
a measurement (about 23 inch from the output cell end to the D-shaped mirrors), and the ones that
are neither say `nominal` out loud. Segments where the beam does not meaningfully
diverge carry `None` and exist only for the eye.

Corrections applied here against the part 1 drawing, which the earlier linear
model got wrong or omitted:
  - a Glan-Taylor after the three etalons and before the delivery fiber (the
    model had only the one in part 2, so it was incomplete rather than misplaced)
  - a half-wave plate between etalon 1 and etalon 2
  - distinct collimators: F230 on the pump, F220 on the seed
  - the noise eater, the optical isolators, the MOPA's cylindrical lens and the
    Rb-natural locking arm now exist as nodes, drawn but not modelled
"""
from dataclasses import replace
import math

from .trace import Ray, links_along
from .table import (BEAM_COMMON, BEAM_CONJUGATE, BEAM_PROBE, BEAM_PUMP,
                    BEAM_REFERENCE, BEAM_SEED, Layout, Link, Node,
                    PROVENANCE_DESIGN, PROVENANCE_MEASURED, PROVENANCE_NOMINAL)

# Distances the detection model needs. Kept here so the layout owns the
# geometry and `sabes.detection` stops carrying loose coefficients.
CELL_TO_DMIRROR_M = 0.5842        # about 23 inch, output cell end -> D-mirror
DMIRROR_TO_IRIS_M = 0.10          # nominal
IRIS_TO_LENS_M = 0.2158           # nominal; cell->lens then totals 0.90 m


def _optic(node_id, label, x, y, **kw):
    return Node(node_id, label, x, y, **kw)


def _decor(node_id, label, x, y, **kw):
    """Drawn, but the physics does not know about it -- so not clickable."""
    kw.setdefault("modelled", False)
    return Node(node_id, label, x, y, **kw)


def _mirror(node_id, x, y, angle=45.0, **kw):
    """A steering mirror: it shapes the path and costs a little transmission."""
    return _decor(node_id, "", x, y, shape="rect", w=22, h=6, angle=angle,
                  kind="mirror", **kw)


# ---------------------------------------------------------------------------
# Part 1 -- source, amplifier, split, seed modulation and filtering
# ---------------------------------------------------------------------------

_PITCH = 25.4 * 1.36                 # display units per 25.4 mm hole pitch


def _at(x, y):
    """Display point of a table hole. Same scale as the part 2 table."""
    return round(590 + x * _PITCH, 2), round(655 + y * _PITCH, 2)


# The order follows the setup drawing. Spacing is approximate: it starts from
# photograph estimates of the present source board, not from a record of Sim's,
# and is adjusted so that every ray runs straight between its mirrors. None of
# these positions supplies a path length.
_PART1_NODES = (
    # --- master laser and the locking arm ---
    _optic("ecdl", "795 nm ECDL", *_at(11.76, -17.1), kind="source", w=106, h=52,
           modelled=True, params=("ecdl_power_mw",),
           note="SAS reference arm is read by eye; no active SAS lock on "
                "2026-10-16. Current/temperature/PZT are recorded controls, "
                "not a predictive frequency calibration.", label_dy=-38),
    _decor("oi_ecdl", "OI", *_at(11.76, -14.4), shape="circle", w=22, h=22,
           note="Optical isolator. Loss only; not modelled.",
           lumped=True, label_dx=26, label_dy=4, label_anchor="start", angle=90),
    _optic("hwp_ecdl", "HWP", *_at(11.76, -12.4), w=8, h=24, modelled=False,
           lumped=True, angle=90, label_dx=26, label_dy=4, label_anchor="start"),
    _optic("bs_lock", "Pick-off", *_at(11.76, -10), w=34, h=5, modelled=False,
           note="Sends a small part of the ECDL light to the reference cell.",
           lumped=True, angle=-45, label_dx=26, label_dy=4, label_anchor="start"),
    _mirror("m_lock_in", *_at(8.6, -10), angle=45, lumped=True),
    _optic("hwp_lock", "HWP", *_at(10.2, -10), w=8, h=24, modelled=False,
           lumped=True, label_dy=-26),
    _optic("pbs_lock", "PBS", *_at(8.6, -11.4), w=26, h=26, modelled=False,
           lumped=True, label_dx=-28, label_dy=-28, label_anchor="end"),
    _decor("lens_lock", "f=300", *_at(8.6, -13), shape="circle", w=10, h=34,
           lumped=True, angle=90, label_dx=-26, label_dy=4, label_anchor="end"),
    _decor("rb_ref", "Rb natural", *_at(-9.22, -14.6), kind="cell", w=74, h=26,
           note="Saturated-absorption reference. The oscilloscope demo lives "
                "here: this trace is what the detuning is actually set by.",
           lumped=True, label_dy=-27),
    _decor("pbs_ref", "PBS", *_at(-11.4, -14.6), w=22, h=22,
           lumped=True, label_dy=-26),
    _decor("pd_ref", "PD", *_at(-13.4, -14.6), kind="detector", w=24, h=34,
           lumped=True, label_dy=-29),
    _mirror("m_lock", *_at(8.6, -14.6), angle=45,
           lumped=True),

    # --- amplifier chain ---
    _mirror("m_ecdl_1", *_at(11.76, -8), angle=45,
           lumped=True),
    _optic("hwp_mopa", "HWP", *_at(13.2, -8), w=8, h=24, modelled=True,
           params=("hwp_ta_deg",), label_dy=-26),
    _mirror("m_ecdl_2", *_at(14.6, -8), angle=45,
           lumped=True),
    _mirror("m_ecdl_3", *_at(14.6, -3.9), angle=-45,
           lumped=True),
    _decor("cl", "CL", *_at(-0.93, -3.9), shape="circle", w=10, h=28,
           note="Cylindrical lens shaping the amplifier output.",
           lumped=True, label_dy=32),
    _optic("mopa", "MOPA", *_at(3.73, -3.9), kind="source", w=110, h=54, modelled=True,
           params=("ta_current_a",), label_dy=-39),
    _mirror("m_mopa_out", *_at(-3.7, -3.9), angle=-45,
           transmission_key="t_m_mopa_out", lumped=True),
    _mirror("m_mopa_row", *_at(-3.7, 4.3), angle=-45, lumped=True),
    _decor("oi_mopa", "OI", *_at(-5.26, 4.3), shape="circle", w=22, h=22,
           transmission_key="t_oi_mopa", lumped=True, label_dy=32, angle=180),
    _optic("hwp_split", "HWP", *_at(-6.79, 4.3), w=8, h=24, modelled=True,
           params=("hwp_split_deg",),
           note="The pump-power knob: it sets how the amplifier output divides.",
           transmission_key="t_hwp_split", label_dy=32),
    _mirror("m_split_1", *_at(-8.1, 4.3), angle=45,
           transmission_key="t_m_split_1", lumped=True),
    _mirror("m_split_2", *_at(-8.1, -0.4), angle=45,
           transmission_key="t_m_split_2", lumped=True),
    _optic("pbs_split", "PBS", *_at(-11.45, -0.4), w=26, h=26, modelled=False,
           note="Pump transmits, seed reflects.",
           transmission_key="t_pbs_split", lumped=True,
           label_dx=-28, label_dy=42, label_anchor="end"),

    # --- pump arm out of part 1 ---
    _optic("f230_pump", "F230", *_at(-14.01, -0.4), kind="fiber", w=30, h=40,
           modelled=False, note="Pump delivery collimator; continues in part 2.",
           transmission_key="t_f230_pump", lumped=True, label_dy=40),

    # --- seed arm: attenuate, modulate, filter ---
    _optic("pol_seed", "Polarizer", *_at(-11.45, -6.4), w=10, h=28, modelled=True,
           params=("seed_polarizer_deg",),
           note="Holds the fiber EOM under its ~10 mW rating. The split alone "
                "cannot satisfy both that and the pump power.",
           transmission_key="t_pol_seed", angle=90, label_dx=-24, label_dy=4, label_anchor="end"),
    _mirror("m_seed_1", *_at(-11.45, -9.9), angle=-45,
           transmission_key="t_m_seed_1", lumped=True),
    _optic("hwp_eom", "HWP", *_at(-9.3, -9.9), w=8, h=24, modelled=True,
           params=("hwp_eom_deg",),
           transmission_key="t_hwp_eom", label_dy=-29),
    _optic("f220_eom_in", "F220", *_at(-7.15, -9.9), kind="fiber", w=26, h=34,
           modelled=False,
           transmission_key="t_f220_eom_in", lumped=True, label_dy=-25),
    _optic("eom", "fiber EOM", *_at(-14.32, -7.5), w=92, h=22, modelled=True,
           params=("eom_offset_mhz", "eom_rf_dbm",
                   "eom_unwanted_rin_db_per_hz"),
           note="EOSPACE PM-0S5-10-PFA-PFA-780-UL, replacing the paper EOM. "
                "E8257D -> N-to-SMA adapter -> SMA cable -> EOM. "
                "The RF offset from the ground-"
                "state splitting sets the two-photon detuning. Unwanted-mode "
                "RIN is a detector-level input.", label_dy=-25),
    _optic("f220_eom_out", "F220", *_at(-4.12, -11.7), kind="fiber", w=26, h=34,
           modelled=False,
           transmission_key="t_f220_eom_out", lumped=True, label_dy=-30),
    _optic("etalon_1", "Etalon 1", *_at(-0.71, -11.7), w=48, h=30, modelled=True,
           params=("etalon_detune_ghz_1",), label_dy=-30),
    _mirror("m_et_1", *_at(2.7, -11.7), angle=45,
           transmission_key="t_m_et_1", lumped=True),
    _optic("hwp_etalon", "HWP", *_at(2.7, -9.7), w=8, h=24, modelled=False,
           note="Between etalon 1 and etalon 2 in the drawing.",
           transmission_key="t_hwp_etalon", lumped=True, angle=90,
           label_dx=-26, label_dy=4, label_anchor="end"),
    _mirror("m_et_2", *_at(2.7, -7.7), angle=-45,
           transmission_key="t_m_et_2", lumped=True),
    _optic("etalon_2", "Etalon 2", *_at(0.54, -7.7), w=48, h=30, modelled=True,
           params=("etalon_detune_ghz_2",), label_dy=35),
    _optic("etalon_3", "Etalon 3", *_at(-3.85, -7.7), w=48, h=30, modelled=True,
           params=("etalon_detune_ghz_3",), label_dy=35),
    _optic("gt_seed", "GT", *_at(-7.12, -7.7), w=18, h=28, modelled=True,
           params=("seed_gtp_deg",),
           note="Glan-Taylor after the filter chain. Part 2 has further GTPs on "
                "each arm; the model previously had only one.",
           transmission_key="t_gt_seed", label_dy=-29),
    _decor("noise_eater", "Noise eater", *_at(-9.05, -5.75), w=62, h=24, angle=90,
           note="Thorlabs NEL03A/M, after etalon 3 / GT and before the seed "
                "output fiber. Inserted and powered on, not optimized "
                "(2026-10-16): transmission only; no noise suppression claim.",
           transmission_key="t_noise_eater", lumped=True,
           label_dx=43, label_dy=4, label_anchor="start"),
    _mirror("m_seed_out", *_at(-9.05, -7.7), angle=-45,
           transmission_key="t_m_seed_out", lumped=True),
    _mirror("m_seed_down", *_at(-9.05, -3.85), angle=-45,
           transmission_key="t_m_seed_down", lumped=True),
    _optic("f220_seed", "F220", *_at(-15.7, -3.85), kind="fiber", w=30, h=40,
           modelled=False, note="Seed delivery collimator; continues in part 2.",
           transmission_key="t_f220_seed", lumped=True, label_dy=-42),
)



def true_size(node):
    """One-inch optics at the scale of the table; housings keep their symbol."""
    if node.kind == "mirror":
        return replace(node, w=_PITCH)
    if node.id.startswith(("pbs", "bs_sql")):
        return replace(node, w=_PITCH, h=_PITCH)
    if node.id.startswith(("hwp", "qwp")):
        return replace(node, h=_PITCH)
    return node


_PART1_NODES = tuple(true_size(node) for node in _PART1_NODES)


def _fibre(*holes, radius=14.0):
    """Cable points through table holes, with rounded corners."""
    points = [_at(*hole) for hole in holes]
    route = [points[0]]
    for before, corner, after in zip(points, points[1:], points[2:]):
        ends = []
        for other in (before, after):
            span = math.dist(corner, other)
            reach = min(radius, span / 2) / span
            ends.append(tuple(c + reach * (o - c) for c, o in zip(corner, other)))
        for step in range(7):
            t = step / 6
            route.append(tuple((1 - t) ** 2 * p + 2 * t * (1 - t) * c + t * t * q
                               for p, c, q in zip(ends[0], corner, ends[1])))
    return (*route, points[-1])


_PART1_LINKS = (
    *links_along(_PART1_NODES, Ray(
        BEAM_COMMON, "ecdl", 90, "mopa",
        stages=(("ecdl", "ECDL output"), ("m_ecdl_1", "to amplifier")))),
    *links_along(_PART1_NODES, Ray(BEAM_REFERENCE, "bs_lock", 180, "pd_ref")),
    *links_along(_PART1_NODES, Ray(
        BEAM_COMMON, "mopa", 180, "pbs_split", stages=(("mopa", "tapered amplifier"),))),
    *links_along(_PART1_NODES, Ray(
        BEAM_PUMP, "pbs_split", 180, "f230_pump",
        stages=(("pbs_split", "PBS transmitted"),))),
    *links_along(_PART1_NODES, Ray(
        BEAM_SEED, "pbs_split", 270, "f220_eom_in",
        stages=(("pbs_split", "PBS reflected"), ("pol_seed", "input polarizer")))),
    Link("f220_eom_in", "eom", BEAM_SEED, carries="into fiber EOM", guided=True,
         via=_fibre((-7.15, -9.9), (-6.1, -9.9), (-6.1, -12.6), (-12.4, -12.6),
                    (-12.4, -7.5), (-13, -7.5))),
    Link("eom", "f220_eom_out", BEAM_SEED, carries="EOM sidebands", guided=True,
         via=_fibre((-15.7, -7.5), (-16.4, -7.5), (-16.4, -13.3), (-5.2, -13.3),
                    (-5.2, -11.7), (-4.12, -11.7))),
    *links_along(_PART1_NODES, Ray(
        BEAM_SEED, "f220_eom_out", 0, "f220_seed",
        stages=(("f220_eom_out", "EOM sidebands"), ("etalon_1", "etalon 1"),
                ("etalon_2", "etalon 2"), ("etalon_3", "etalon 3"),
                ("gt_seed", "after seed GT"), ("m_seed_out", "before noise eater"),
                ("noise_eater", "noise eater")))),
)

PART1 = Layout(
    key="part1",
    title="Part 1 — source, amplifier, seed modulation and filtering",
    width=1200, height=850,
    nodes=_PART1_NODES,
    links=_PART1_LINKS,
    display_grid=(_PITCH, 590 % _PITCH, 655 % _PITCH),
)


# ---------------------------------------------------------------------------
# Part 2 -- delivery, the cell, and detection
# ---------------------------------------------------------------------------

_PART2_NODES = (
    # --- seed delivery (red in the drawing) ---
    _optic("col_seed", "5724 · 1.6 mm", 1080, 90, kind="fiber", w=34, h=42,
           modelled=False, note="Seed collimator. Its diameter times the "
                                "telescope magnification is the cell waist.",
           transmission_key="t_col_seed", lumped=True, label_dy=-32),
    _optic("qwp_seed", "QWP", 960, 90, w=8, h=24, modelled=True,
           params=("seed_trim_qwp_deg",),
           transmission_key="t_qwp_seed", label_dy=-28),
    _optic("hwp_seed", "HWP", 880, 90, w=8, h=24, modelled=True,
           params=("seed_trim_hwp_deg",),
           note="With the Glan-Taylor, sets the seed power at the cell.",
           transmission_key="t_hwp_seed", label_dy=-28),
    _optic("seed_l1", "f=400", 760, 90, shape="circle", w=10, h=34,
           modelled=True, params=("seed_telescope_f1_mm",),
           transmission_key="t_seed_l1", label_dy=-29),
    _optic("seed_l2", "f=150", 350, 90, shape="circle", w=10, h=34,
           modelled=True, params=("seed_telescope_f2_mm", "seed_waist_override_um"),
           transmission_key="t_seed_l2", label_dy=-29),
    _mirror("m_seed_a", 260, 90, angle=-45,
           transmission_key="t_m_seed_a", lumped=True),
    _optic("gtp_seed", "GTP", 260, 210, w=18, h=28, modelled=False,
           transmission_key="t_gtp_seed", lumped=True, angle=90,
           label_dx=-26, label_dy=4, label_anchor="end"),

    # --- pump delivery (orange in the drawing) ---
    _optic("col_pump", "5725 · 2.0 mm", 1080, 185, kind="fiber", w=34, h=42,
           modelled=False,
           transmission_key="t_col_pump", lumped=True, label_dy=-32),
    _optic("qwp_pump", "QWP", 960, 185, w=8, h=24, modelled=False,
           transmission_key="t_qwp_pump", lumped=True, label_dy=-28),
    _optic("hwp_pump", "HWP", 880, 185, w=8, h=24, modelled=False,
           transmission_key="t_hwp_pump", lumped=True, label_dy=-28),
    _optic("pump_l1", "f=300", 760, 185, shape="circle", w=10, h=34,
           modelled=True, params=("pump_telescope_f1_mm",),
           transmission_key="t_pump_l1", label_dy=-29),
    _optic("pump_l2", "f=150", 440, 185, shape="circle", w=10, h=34,
           modelled=True, params=("pump_telescope_f2_mm", "pump_waist_override_um"),
           transmission_key="t_pump_l2", label_dy=-29),
    _mirror("m_pump_a", 340, 185, angle=-45,
           transmission_key="t_m_pump_a", lumped=True),
    _optic("gtp_pump", "GTP", 340, 270, w=18, h=28, modelled=False,
           transmission_key="t_gtp_pump", lumped=True, angle=90,
           label_dx=-26, label_dy=4, label_anchor="end"),

    # --- the cell ---
    _optic("pbs_in", "PBS", 340, 330, w=26, h=26, modelled=False,
           note="Combines pump and seed at the crossing angle.",
           transmission_key="t_pbs_in", lumped=True,
           label_dx=-28, label_dy=-28, label_anchor="end"),
    _optic("cell", "Rb cell", 470, 330, kind="cell", w=76, h=32, modelled=True,
           params=("cell_temp_c", "opd_ghz"),
           note="Where the four-wave mixing happens. 12.5 mm.",
           transmission_key="t_cell", label_dy=-31),
    _optic("pbs_out", "PBS", 610, 330, w=26, h=26, modelled=True,
           params=(), note="Polarization rejection of the pump, 3000:1.",
           transmission_key="t_pbs_out", lumped=True, label_dy=-29),
    _decor("dump", "Beam block", 610, 410, w=54, h=22, label_dy=32),

    # Alternative SQL route from the pump, bypassing the atomic cell. Display
    # placement follows the user's reference diagram; no path was surveyed.
    _mirror("m_sql_bypass", 340, 510, angle=45,
           note="Alternative pump bypass for SQL; not a simultaneous split "
                "of the FWM pump. Optical distance unmeasured."),
    _decor("hwp_sql", "SQL HWP", 510, 510, w=8, h=24,
           note="SQL reference HWP. Its setting and delivered detector powers "
                "have not been calibrated; no automatic power matching.", label_dy=-30),
    _decor("bs_sql", "SQL PBS (ideal equal outputs)", 670, 510, w=26, h=26,
           note="Second PBS for the SQL reference; HWP balances its outputs. "
                "Equal coherent branches are a model assumption, not measured "
                "splitting, throughput, or the current HWP setting.", label_dy=-30),
    _decor("flip_sql_probe", "Flip mirror", 860, 290, kind="mirror",
           w=22, h=6, angle=-45,
           note="SQL reference injection into probe detection arm. Alternative "
                "to the FWM beam; individual path length unmeasured.", label_dy=-47),
    _decor("flip_sql_conj", "Flip mirror", 920, 370, kind="mirror",
           w=22, h=6, angle=-45,
           note="SQL reference injection into conjugate detection arm. "
                "Alternative to the FWM beam; path length unmeasured.",
           label_dx=28, label_dy=35, label_anchor="start"),

    # --- twin-beam separation and detection ---
    _optic("dm_probe", "D-mirror", 700, 290, w=24, h=8, angle=45,
           modelled=True, params=("dmirror_separation_mm",),
           note="Approximate 23 inch from the output cell end. Angle uses "
                "probe-pump gap here after checking overlap at that exit plane; "
                "the crossing point inside the cell has not been measured.",
           transmission_key="t_dm_probe", lumped=True, label_dy=-28),
    _optic("dm_conj", "D-mirror", 700, 370, w=24, h=8, angle=-45,
           modelled=True, params=("dmirror_separation_mm",),
           transmission_key="t_dm_conj", lumped=True, label_dy=-28),
    _optic("iris_probe", "Iris", 800, 290, shape="circle", w=16, h=16,
           modelled=False,
           note="Opened past the twin beam. Pump rejection is not derived from "
                "it -- see the detector's observed pump leakage.",
           transmission_key="t_iris_probe", lumped=True, label_dy=-27),
    _optic("iris_conj", "Iris", 800, 370, shape="circle", w=16, h=16,
           modelled=False,
           note="Opened past the twin beam. Pump rejection is not derived from "
                "it -- see the detector's observed pump leakage.",
           transmission_key="t_iris_conj", lumped=True, label_dy=-27),
    _optic("lens_probe", "f=75", 972, 290, shape="circle", w=10, h=34,
           modelled=True, params=("probe_lens_focal_mm",),
           transmission_key="t_lens_probe", label_dy=-29),
    _optic("lens_conj", "f=100", 1000, 370, shape="circle", w=10, h=34,
           modelled=True, params=("conjugate_lens_focal_mm",),
           transmission_key="t_lens_conj", label_dy=-29),
    _optic("bpd", "Balanced detector", 1100, 330, kind="detector", w=110, h=160,
           modelled=True, params=("pd_defocus_mm", "pump_leakage_dbm",
                                  "post_cell_transmission_override",
                                  "qe_pct_override"),
           note="PDB450A with Hamamatsu S3883 photodiodes fitted.",
           transmission_key="t_bpd", label_dy=-94),
)

_PART2_LINKS = (
    # seed delivery
    Link("col_seed", "qwp_seed", BEAM_SEED, carries="delivery fiber + collimator"),
    Link("qwp_seed", "hwp_seed", BEAM_SEED, carries="delivery fiber + collimator"),
    Link("hwp_seed", "seed_l1", BEAM_SEED, path_m=0.400,
         provenance=PROVENANCE_DESIGN, carries="collimator",
         note="Waist sits at L1's front focal plane in the afocal arrangement."),
    Link("seed_l1", "seed_l2", BEAM_SEED, path_m=0.550,
         provenance=PROVENANCE_DESIGN, carries="telescope L1",
         note="f1 + f2 = 400 + 150 mm, by definition of an afocal telescope."),
    Link("seed_l2", "m_seed_a", BEAM_SEED, path_m=0.150,
         provenance=PROVENANCE_DESIGN, carries="trim + telescope"),
    Link("m_seed_a", "gtp_seed", BEAM_SEED, carries="at cell"),
    Link("gtp_seed", "pbs_in", BEAM_SEED, carries="at cell",
         via=((260, 330),)),

    # pump delivery
    Link("col_pump", "qwp_pump", BEAM_PUMP, carries="delivery fiber"),
    Link("qwp_pump", "hwp_pump", BEAM_PUMP, carries="delivery fiber"),
    Link("hwp_pump", "pump_l1", BEAM_PUMP, path_m=0.300,
         provenance=PROVENANCE_DESIGN, carries="collimator"),
    Link("pump_l1", "pump_l2", BEAM_PUMP, path_m=0.450,
         provenance=PROVENANCE_DESIGN, carries="telescope L1",
         note="f1 + f2 = 300 + 150 mm."),
    Link("pump_l2", "m_pump_a", BEAM_PUMP, path_m=0.150,
         provenance=PROVENANCE_DESIGN, carries="collimator + telescope"),
    Link("m_pump_a", "gtp_pump", BEAM_PUMP, carries="at cell"),
    Link("gtp_pump", "pbs_in", BEAM_PUMP, carries="at cell"),

    # through the cell
    Link("pbs_in", "cell", BEAM_PUMP, path_m=0.05,
         provenance=PROVENANCE_NOMINAL, carries="at cell"),
    Link("cell", "pbs_out", BEAM_PUMP, path_m=0.10,
         provenance=PROVENANCE_NOMINAL, carries="at cell"),
    Link("pbs_out", "dump", BEAM_PUMP, carries="at cell"),

    # SQL uses the same detector eyes via the two flip mirrors. The normal
    # iris-to-lens links retain their aggregate nominal distances; these new
    # unmeasured branches do not split that number into invented subsegments.
    Link("pbs_in", "m_sql_bypass", BEAM_REFERENCE, carries="SQL bypass",
         note="Alternative SQL configuration; bypasses cell, available pump "
              "power before uncalibrated SQL attenuation."),
    Link("m_sql_bypass", "hwp_sql", BEAM_REFERENCE, carries="SQL bypass"),
    Link("hwp_sql", "bs_sql", BEAM_REFERENCE, carries="SQL HWP balanced"),
    Link("bs_sql", "flip_sql_probe", BEAM_REFERENCE, carries="SQL BS probe",
         via=((860, 510),),
         note="Ideal equal-output HWP/PBS branch; no measured SQL power matching."),
    Link("bs_sql", "flip_sql_conj", BEAM_REFERENCE, carries="SQL BS conjugate",
         via=((670, 580), (920, 580)),
         note="Ideal equal-output HWP/PBS branch; no measured SQL power matching."),
    # twins to the detector
    Link("pbs_out", "dm_probe", BEAM_PROBE, path_m=CELL_TO_DMIRROR_M - 0.10,
         provenance=PROVENANCE_MEASURED, carries="probe",
         note="About 23 inch from the output cell end to the D-shaped mirrors; "
              "the exit-to-PBS allocation remains nominal."),
    Link("pbs_out", "dm_conj", BEAM_CONJUGATE, path_m=CELL_TO_DMIRROR_M - 0.10,
         provenance=PROVENANCE_MEASURED, carries="conjugate"),
    Link("dm_probe", "iris_probe", BEAM_PROBE, path_m=DMIRROR_TO_IRIS_M,
         provenance=PROVENANCE_NOMINAL, carries="probe"),
    Link("dm_conj", "iris_conj", BEAM_CONJUGATE, path_m=DMIRROR_TO_IRIS_M,
         provenance=PROVENANCE_NOMINAL, carries="conjugate"),
    Link("iris_probe", "lens_probe", BEAM_PROBE, path_m=IRIS_TO_LENS_M,
         provenance=PROVENANCE_NOMINAL, carries="probe"),
    Link("iris_conj", "lens_conj", BEAM_CONJUGATE, path_m=IRIS_TO_LENS_M,
         provenance=PROVENANCE_NOMINAL, carries="conjugate"),
    Link("lens_probe", "bpd", BEAM_PROBE, carries="probe", b_offset=(-55, -40)),
    Link("lens_conj", "bpd", BEAM_CONJUGATE, carries="conjugate", b_offset=(-55, 40)),
    # Shared collection segments favour the normal FWM route when probing an
    # overlapping stroke; SQL branches are independently probeable before the
    # flip-mirror joins. No detector switching state is inferred from a sketch.
    Link("flip_sql_probe", "lens_probe", BEAM_REFERENCE,
         carries="SQL BS probe"),
    Link("flip_sql_conj", "lens_conj", BEAM_REFERENCE,
         carries="SQL BS conjugate"),
)

PART2 = Layout(
    key="part2",
    title="Part 2 — delivery, the vapour cell, and detection",
    width=1200, height=640,
    nodes=_PART2_NODES,
    links=_PART2_LINKS,
)


LAYOUTS = (PART1, PART2)


def get(key) -> Layout:
    for layout in LAYOUTS:
        if layout.key == key:
            return layout
    raise KeyError(f"no layout {key!r}; have {[l.key for l in LAYOUTS]}")


#: Node route from the cell to each detection landmark. The detection model asks
#: the layout for these rather than carrying loose distance coefficients, so a
#: table change and a physics change are the same edit.
ROUTE_TO_DMIRROR = ("cell", "pbs_out", "dm_probe")
ROUTE_TO_LENS = ("cell", "pbs_out", "dm_probe", "iris_probe", "lens_probe")

# --- transmission routes -----------------------------------------------------
# Each route lists the optics included in its transmission product. Routes may
# span both layout drawings.
ROUTE_TA_TO_SPLIT = ("m_mopa_out", "oi_mopa", "hwp_split", "m_split_1",
                     "m_split_2")
ROUTE_PUMP_TO_FIBER = ("pbs_split", "f230_pump")
ROUTE_PUMP_DELIVERY = ("col_pump", "qwp_pump", "hwp_pump", "pump_l1", "pump_l2",
                       "m_pump_a", "gtp_pump", "pbs_in", "cell")
ROUTE_SEED_TO_EOM = ("pbs_split", "pol_seed", "m_seed_1",
                     "hwp_eom", "f220_eom_in")
ROUTE_SEED_FILTERS_TO_GT = ("f220_eom_out", "m_et_1", "hwp_etalon", "m_et_2",
                            "gt_seed")
ROUTE_SEED_FILTERS_AFTER_NEL = ("m_seed_down", "f220_seed")
ROUTE_SEED_FILTERS = (ROUTE_SEED_FILTERS_TO_GT
                      + ("m_seed_out", "noise_eater")
                      + ROUTE_SEED_FILTERS_AFTER_NEL)
ROUTE_SEED_DELIVERY = ("col_seed", "qwp_seed", "hwp_seed", "seed_l1", "seed_l2",
                       "m_seed_a", "gtp_seed", "pbs_in", "cell")
ROUTE_POST_CELL_PROBE = ("pbs_out", "dm_probe", "iris_probe", "lens_probe",
                         "bpd")
ROUTE_POST_CELL_CONJUGATE = ("pbs_out", "dm_conj", "iris_conj", "lens_conj",
                             "bpd")
# Compatibility for callers that used the original single, probe-arm route.
ROUTE_POST_CELL = ROUTE_POST_CELL_PROBE


def find_node(node_id):
    """Return a node from either layout drawing."""
    for layout in LAYOUTS:
        try:
            return layout.node(node_id)
        except KeyError:
            continue
    raise KeyError(f"no node {node_id!r} in any layout")


def transmission_of(route, calibration):
    """Return the product of calibrated transmissions along a route."""
    total = 1.0
    for node_id in route:
        key = find_node(node_id).transmission_key
        if key:
            total *= calibration.value(key)
    return total


def route_through(route, node_id=None):
    """The optics of ``route`` up to and including ``node_id`` (None: none passed)."""
    route = tuple(route)
    if node_id is None:
        return ()
    if node_id not in route:
        raise KeyError(f"{node_id!r} is not on the route {route}")
    return route[:route.index(node_id) + 1]


def cell_to_dmirror_m(layout=None):
    """Output-end to D-mirror distance (about 23 inch), excluding half-cell.

    The historical helper name is retained. The cell node marks the output
    plane for these route lengths, not a measured in-cell crossing point.
    """
    return (layout or PART2).path_length_m(*ROUTE_TO_DMIRROR)


def cell_to_lens_m(layout=None):
    """Output cell end to focusing lens; downstream allocations are nominal."""
    return (layout or PART2).path_length_m(*ROUTE_TO_LENS)


def with_detection_distances(cell_to_dmirror=None, dmirror_to_iris=None,
                             iris_to_lens=None, layout=None):
    """PART2 with the post-cell distances replaced.

    Two of these three are nominal today, so this is how a measurement gets
    folded in -- and, in the meantime, how their influence is swept.
    """
    from dataclasses import replace as _replace

    base = layout or PART2
    overrides = {}
    if cell_to_dmirror is not None:
        # The approximate 23 inch starts at the output end, through the PBS, so the
        # override has to land on the segment after it.
        after_pbs = base.link_between("cell", "pbs_out").path_m or 0.0
        overrides[("pbs_out", "dm_probe")] = float(cell_to_dmirror) - after_pbs
        overrides[("pbs_out", "dm_conj")] = float(cell_to_dmirror) - after_pbs
    if dmirror_to_iris is not None:
        overrides[("dm_probe", "iris_probe")] = float(dmirror_to_iris)
        overrides[("dm_conj", "iris_conj")] = float(dmirror_to_iris)
    if iris_to_lens is not None:
        overrides[("iris_probe", "lens_probe")] = float(iris_to_lens)
        overrides[("iris_conj", "lens_conj")] = float(iris_to_lens)

    links = tuple(
        _replace(link, path_m=overrides[(link.a, link.b)],
                 provenance=PROVENANCE_MEASURED)
        if (link.a, link.b) in overrides else link
        for link in base.links
    )
    return _replace(base, links=links)
