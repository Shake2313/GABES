"""Readout strip, chips and captions (gabes_ui.readout)."""
from copy import deepcopy
from xml.etree import ElementTree

import pytest

from gabes_ui.readout import (
    caption_html,
    clean_choice_label,
    metrics_table_markdown,
    magneto_status_summary,
    partition_readout,
    present_metrics,
    status_tone,
    strip_html,
)


MAGNETO_STATUSES = [
    dict(label="Width status", value="sample-grid consistent", kind="status"),
    dict(label="Absolute contrast status", value="external validation required", kind="status",
         help="Absolute contrast requires an independent measurement."),
    dict(label="Model scope", value="closed hyperfine pair; open-channel leakage and repump omitted",
         kind="status", help="Other ground-F leakage and repumping are omitted."),
]


def test_magneto_statuses_become_one_closed_disclosure_without_losing_details():
    before = deepcopy(MAGNETO_STATUSES)
    html = strip_html([], [], MAGNETO_STATUSES, compact_statuses=True)
    root = ElementTree.fromstring(html)
    details, = root.findall(".//details")
    assert "open" not in details.attrib
    assert "Model estimate" in "".join(details.find("summary").itertext())
    assert len(details.findall(".//dt")) == len(MAGNETO_STATUSES)
    text = "".join(details.itertext())
    for metric in MAGNETO_STATUSES:
        assert metric["label"] in text and metric["value"] in text
        if metric.get("help"):
            assert metric["help"] in text
    assert "not experimentally validated" in text
    assert "g-chip" not in html
    assert MAGNETO_STATUSES == before


@pytest.mark.parametrize("status, label", [
    ({"label": "Status", "value": "invalid transition"}, "Check transition"),
    ({"label": "Rotation readout status", "value": "undefined for circular input"}, "Check polarization"),
    ({"label": "Rotation readout status", "value": "unsupported for elliptical input"}, "Check polarization"),
    ({"label": "Width status", "value": "physical zero outside scan"}, "Check field range"),
    ({"label": "Slope status", "value": "nonconverged on sampled grid"}, "Check resolution"),
    ({"label": "Peak shot-noise SNR", "value": "unavailable"}, "Check detection"),
    ({"label": "Atomic solver", "value": "steady-state validation failed"}, "Check atomic solve"),
    ({"label": "Optimum status", "value": "no valid sensitivity samples"}, "Check sensitivity"),
    ({"label": "Optimum status", "value": "sampled model minimum at scan edge; expand optical scan"}, "Expand optical scan"),
    ({"label": "Signal linearity", "value": "signal peak exceeds tested local field interval"}, "Reduce field signal"),
    ({"label": "Optical excitation", "value": "optical elimination requires full-OBE validation"}, "Check model range"),
    ({"label": "Propagation scope", "value": "OD > 0.1: homogeneous intensity"}, "Check propagation"),
])
def test_compact_summary_surfaces_actionable_conditions(status, label):
    assert magneto_status_summary([status]) == (label, "warn")
    root = ElementTree.fromstring(strip_html([], [], [status], compact_statuses=True))
    assert label in "".join(root.find(".//summary").itertext())


def test_compact_status_details_escape_user_content_and_do_not_change_numeric_cells():
    metric = dict(label="Peak shot-noise SNR", value="1172 ×")
    status = dict(label="<scope>", value="<unsafe>", help="<script>alert('x')</script>")
    compact = ElementTree.fromstring(strip_html([metric], [], [status], compact_statuses=True))
    normal = ElementTree.fromstring(strip_html([metric], [], [status]))
    assert ElementTree.tostring(compact[0]) == ElementTree.tostring(normal[0])
    assert compact.find(".//script") is None
    assert "<unsafe>" in "".join(compact.itertext())

SAS_LIKE = [
    dict(label="SAS resolution", value="resolution-limited", tier="hero", kind="status",
         help="Fewer than six sample intervals span the FWHM."),
    dict(label="Sub-Doppler FWHM", value="18.87 MHz"),
    dict(label="Half-height edges", value="-1304.16 to -1285.29 MHz"),
    dict(label="Samples / FWHM", value="2.3"),
    dict(label="Scan-edge distance", value="3505.6 MHz"),
    dict(label="Peak OD", value="0.93"),
    dict(label="Gaussian Doppler FWHM", value="518.7 MHz"),
    dict(label="Peak phase shift", value="688.3 mrad"),
]


def test_status_never_takes_a_value_cell():
    heroes, secondary, statuses, overflow = partition_readout(SAS_LIKE, hero_count=1)
    assert [m["label"] for m in statuses] == ["SAS resolution"]
    assert [m["label"] for m in heroes] == ["Sub-Doppler FWHM"]
    assert len(secondary) == 4
    assert [m["label"] for m in overflow] == ["Gaussian Doppler FWHM", "Peak phase shift"]


def test_every_metric_lands_somewhere_exactly_once():
    parts = partition_readout(SAS_LIKE, hero_count=1)
    placed = [m["label"] for part in parts for m in part]
    assert sorted(placed) == sorted(m["label"] for m in SAS_LIKE)


def test_hero_tier_is_honoured_among_values():
    metrics = [dict(label="a", value="1"), dict(label="b", value="2", tier="hero")]
    heroes, secondary, _, _ = partition_readout(metrics, hero_count=1)
    assert heroes[0]["label"] == "b" and secondary[0]["label"] == "a"


def test_strip_markup_splits_number_and_unit_and_escapes():
    html = strip_html([dict(label="<FWHM>", value="18.87 MHz", help="a 'b'")], [], [])
    assert "&lt;FWHM&gt;" in html
    assert "18.87<span class='g-unit'>MHz</span>" in html
    assert "g-num" in html and "&#x27;b&#x27;" in html


def test_text_values_are_not_monospaced_and_status_becomes_a_chip():
    html = strip_html([dict(label="Zero-field feature", value="crossover")], [],
                      [SAS_LIKE[0]])
    assert "g-cell-value'>crossover" in html
    assert "g-chip g-chip--warn" in html and ">resolution-limited<" in html


@pytest.mark.parametrize("tone,value", [("ok", "not required"), ("warn", "70%"), ("danger", "E03")])
def test_status_chips_use_declared_tone_including_nested_status(tone, value):
    status = dict(label="Quality", value=value, tone=tone)
    root = ElementTree.fromstring(strip_html([dict(label="Gain", value="2", status=status)], [], [status]))
    chips = root.findall(".//span[@class='g-chip g-chip--" + tone + "']")
    assert len(chips) == 2 and all(chip.text == value for chip in chips)
    assert status_tone("unresolved", "unrecognized") == "warn"


def test_compact_status_uses_declared_severity_and_preserves_details():
    statuses = [dict(label="Quality", value="C1", tone="warn"),
                dict(label="Solution", value="E03", tone="danger")]
    html = ElementTree.fromstring(strip_html([], [], statuses, compact_statuses=True))
    assert "E03" in "".join(html.find(".//summary").itertext())
    assert "g-model-status--danger" in html.find(".//details").get("class")
    assert len(html.findall(".//dd")) == 2


def test_status_tone_reads_caveats():
    assert status_tone("resolution-limited") == "warn"
    assert status_tone("external validation required") == "warn"
    assert status_tone("resolved") == "neutral"


@pytest.mark.parametrize("noise, expected, direction", [
    (0.0, "0.00 dB", "at shot noise"),
    (0.00042, "+0.00042 dB", "above shot noise"),
    (-0.00042, "-0.00042 dB", "below shot noise"),
    (float("nan"), "unavailable", None),
])
def test_noise_rounding_preserves_side_of_reference_and_missing_values(noise, expected, direction):
    metric = dict(label="Squeezing [dB]", value="0.00 dB", numeric_value=noise,
                  quantity="intensity_difference_noise_db", delta="effective Jasperse model")
    shown, = present_metrics([metric], scheme_name="fwm")
    assert shown["label"] == "Intensity-difference noise [dB]"
    assert shown["value"] == expected
    if direction is None:
        assert "shot noise" not in shown["delta"]
    else:
        assert shown["delta"] == f"{direction} · effective Jasperse model"


def test_retired_legacy_and_passive_l1_ui_branches_removed():
    metric = dict(label="Squeezing [dB]", numeric_value=-1.0, value="-1.00 dB",
                  quantity="intensity_difference_noise_db",
                  delta="legacy data; physical squeezing unavailable")
    shown, = present_metrics([metric], scheme_name="fwm")
    # DAG XL: retired "Legacy diagnostic" / passive-completion display labels are removed.
    assert shown["label"] == "Intensity-difference noise [dB]"
    assert shown["status"]["value"] == "NF unavailable · physical squeezing unavailable"
    assert "Legacy diagnostic" not in shown["status"]["value"]
    assert "conditional passive completion" not in shown["status"]["value"]


def test_delta_becomes_a_subline():
    html = strip_html([dict(label="G", value="15.50", delta="semi-empirical estimate")], [], [])
    assert "<div class='g-cell-sub'>semi-empirical estimate</div>" in html


def test_metrics_table_keeps_notes_and_escapes_pipes():
    md = metrics_table_markdown([dict(label="a|b", value="1", delta="d", help="h")])
    assert "| a\\|b | 1 | d h |" in md


def test_clean_choice_label_drops_leading_emoji_only():
    assert clean_choice_label("🕳️ EIT dip") == "EIT dip"
    assert clean_choice_label("✖️ Buffer LCA") == "Buffer LCA"
    assert clean_choice_label("(CPT) scan") == "(CPT) scan"
    assert clean_choice_label("⁸⁵Rb") == "⁸⁵Rb"


def test_caption_restores_physics_symbols():
    assert caption_html("85Rb Rydberg-EIT: Omega_c = 3.00 MHz, probe = 6.0 uW") == (
        "85Rb Rydberg-EIT: Ω<sub>c</sub> = 3.00 MHz, probe = 6.0 µW")
    assert caption_html("Delta = 0.9 GHz,  T = 121 C,  eta = 0.869") == (
        "Δ = 0.9 GHz, T = 121 °C, η = 0.869")
    assert caption_html("F=2 -> F'=1,  QWP=0.0 deg, I=0.80 mW/cm^2") == (
        "F=2 → F&#x27;=1, QWP=0.0°, I=0.80 mW/cm²")
    assert caption_html("beta decay <b>") == "beta decay &lt;b&gt;"
    assert caption_html(None) == ""


def test_p4_readout_contract_tier_detail_attach_to_and_evidence():
    metrics = [
        dict(label="Window FWHM", value="1.20 MHz", tier="hero"),
        dict(label="Window status", value="under resolved", kind="status", tone="warn",
             attach_to="Window FWHM", evidence="lambda_window_resolution"),
        dict(label="Group delay", value="12 ns", tier="key"),
        dict(label="Coupling Rabi", value="3.0 MHz", tier="detail", evidence="anchored_beam_rabi"),
        dict(label="Experimental visibility", value="Not assessed", kind="status",
             evidence="detector_noise_threshold"),
    ]
    before = deepcopy(metrics)
    heroes, secondary, statuses, overflow = partition_readout(metrics, hero_count=1)
    assert metrics == before
    assert [m["label"] for m in heroes] == ["Window FWHM"]
    assert [m["label"] for m in secondary] == ["Group delay"]
    # Attached status leaves standalone statuses and renders inside the target cell.
    assert [m["label"] for m in statuses] == ["Experimental visibility"]
    assert [m["label"] for m in overflow] == ["Coupling Rabi"]
    html = strip_html(heroes, secondary, statuses)
    assert "under resolved" in html
    assert "g-cell--hero" in html
    md = metrics_table_markdown(metrics)
    assert "[anchored_beam_rabi]" in md and "[lambda_window_resolution]" in md


def test_r3_readout_css_gives_values_stronger_weight_than_muted_labels():
    from gabes_ui.paths import asset_text

    css = asset_text("ui/gabes.css")
    label_block = css.split(".g-cell-label {", 1)[1].split("}", 1)[0]
    value_block = css.split(".g-cell-value {", 1)[1].split("}", 1)[0]
    assert "color: var(--g-muted);" in label_block
    assert "font-weight: 400;" in label_block
    assert "font-weight: 600;" in value_block


def test_legacy_approximate_gain_uses_r4_display_number():
    metric = dict(label="Seed gain G_s", value="0.00014564")
    shown, = present_metrics([metric], scheme_name="fwm", raw={})
    assert shown["approximate"] is True
    assert shown["value"] == "1.46 × 10⁻⁴"
