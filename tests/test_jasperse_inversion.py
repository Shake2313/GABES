"""Jasperse OE 2011 Eq. (15) gain-pair inversion: round trip and anchors."""

import numpy as np
import pytest

from gabes.jasperse import invert_jasperse_gains, jasperse_distributed_noise


@pytest.mark.parametrize("squeeze", [0.4, 1.2, 2.3])
@pytest.mark.parametrize("ta", [0.35, 0.82, 1.0])
@pytest.mark.parametrize("tb,eta_p,eta_c", [
    (1.0, 1.0, 1.0), (1.0, 0.9, 0.9), (0.93, 0.85, 0.95)])
def test_round_trip_recovers_parameters(squeeze, ta, tb, eta_p, eta_c):
    fwd = jasperse_distributed_noise(squeeze, ta, tb, probe_efficiency=eta_p,
                                     conjugate_efficiency=eta_c)
    inv = invert_jasperse_gains(
        fwd["detected_probe_gain"], fwd["detected_conjugate_gain"],
        probe_efficiency=eta_p, conjugate_efficiency=eta_c,
        conjugate_transmission=tb)
    assert inv["solvable"]
    assert inv["squeeze_parameter"] == pytest.approx(squeeze, rel=1e-7)
    assert inv["probe_transmission"] == pytest.approx(ta, rel=1e-7, abs=1e-9)
    assert inv["predicted_NF"] == pytest.approx(float(fwd["NF"]), rel=1e-6)


def test_lossless_pair_gives_unit_transmission():
    inv = invert_jasperse_gains(5.0, 4.0)
    assert inv["solvable"]
    assert inv["probe_transmission"] == pytest.approx(1.0, abs=1e-9)
    assert inv["intrinsic_gain"] == pytest.approx(5.0, rel=1e-9)
    assert inv["predicted_NF"] == pytest.approx(1.0 / 9.0, rel=1e-8)


def test_sim_fig3a_anchor_matches_independent_inversion():
    # Sim paper Fig. 3(a) arm gains; Codex/Gemini 11-sim-jasperse inverse.json.
    inv = invert_jasperse_gains(13.875, 13.625)
    assert inv["solvable"]
    assert inv["probe_transmission"] == pytest.approx(0.82116, abs=2e-5)
    assert inv["intrinsic_gain"] == pytest.approx(16.02594, abs=2e-4)
    eta = invert_jasperse_gains(13.875, 13.625, probe_efficiency=0.9,
                                conjugate_efficiency=0.9)
    assert eta["probe_transmission"] == pytest.approx(0.83842, abs=2e-5)
    assert eta["intrinsic_gain"] == pytest.approx(17.52495, abs=2e-4)


def test_pair_outside_model_is_flagged_not_forced():
    # Difference above eta with Tb=1 needs probe gain or conjugate loss.
    inv = invert_jasperse_gains(15.18, 13.87)
    assert not inv["solvable"]
    assert inv["unclipped_probe_transmission"] > 1.0
    assert inv["probe_transmission"] == 1.0


def test_diagnostic_excess_noise():
    inv = invert_jasperse_gains(5.0, 4.0, measured_squeezing_dB=-6.0)
    expected = -6.0 - 10.0 * np.log10(1.0 / 9.0)
    assert inv["excess_noise_dB"] == pytest.approx(expected, rel=1e-8)


@pytest.mark.parametrize("kwargs", [
    dict(probe_gain=0.0, conjugate_gain=1.0),
    dict(probe_gain=2.0, conjugate_gain=np.nan),
    dict(probe_gain=2.0, conjugate_gain=1.0, probe_efficiency=1.2),
    dict(probe_gain=2.0, conjugate_gain=1.0, conjugate_transmission=0.0),
])
def test_invalid_inputs(kwargs):
    with pytest.raises(ValueError):
        invert_jasperse_gains(**kwargs)


def test_cli_table_and_json(capsys):
    from gabes_lab.tools.jasperse_invert import main
    rows = main(["13.875", "13.625", "--eta", "1", "0.9", "--json"])
    assert [r["solvable"] for r in rows] == [True, True]
    assert rows[1]["probe_transmission"] == pytest.approx(0.83842, abs=2e-5)
    main(["5", "4", "--measured-db", "-6"])
    assert "excess_dB" in capsys.readouterr().out
