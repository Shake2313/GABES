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


def test_seeded_textbook_frequency_planes_and_balanced_counts():
    """Synthetic optical beat, power conversion and the equal-loss example."""
    import math

    import numpy as np

    from gabes import species
    from gabes.jasperse import jasperse_distributed_noise
    from gabes.optical_frequency import transition_offset_from_centroid_hz
    from gabes.schemes.fwm.frequency import seeded_frequency

    beat = seeded_frequency({"f_eom_mhz": 3027.732439})
    assert beat["branch"] == -1
    assert beat["internal_delta_mhz"] == 8 == -beat["lab_tpd_mhz"]
    pump = 900.
    pair = pump + np.array([-1., 1.])*beat["f_eom_mhz"]
    np.testing.assert_allclose(pair, [-2127.732439, 3927.732439], rtol=1.e-12)
    assert pair.mean() == pump
    origin = transition_offset_from_centroid_hz(species.RB85, "D1", 2, 3)
    assert math.isclose(origin, 1921502672.75, rel_tol=1.e-12)
    rounded = (7*3035.732439 + 5*361.580)*1.e6/12
    assert round(origin-rounded, 1) == 416.7

    # The unit is the mean incident seed count. Pair creation conserves
    # the difference. Its input variance is one in these units.
    eta = .8
    shot = 4 + 3
    variance = eta**2 + eta*(1-eta)*shot
    assert math.isclose(variance, 1.76)
    assert math.isclose(variance/(eta*shot), 11/35)
    for efficiency, expected in ((1., 1/7), (eta, 11/35), (0., None)):
        result = jasperse_distributed_noise(
            math.acosh(2.), probe_efficiency=efficiency, conjugate_efficiency=efficiency)
        np.testing.assert_allclose(
            [result["detected_probe_gain"], result["detected_conjugate_gain"]],
            np.array([4., 3.])*efficiency, rtol=1.e-12)
        if expected is None:
            assert np.isnan(result["NF"])
        else:
            assert math.isclose(result["NF"], expected, rel_tol=1.e-12)
            db = -5.027 if efficiency == eta else -8.451
            assert round(float(result["squeezing_degree_dB"]), 3) == db
