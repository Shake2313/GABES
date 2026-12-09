import numpy as np
import pytest
from scipy.signal import find_peaks

from sabes.sim_gold_profiler import appearance_signal, sim_gold_profiler


def test_profiler_is_a_relative_map_at_the_likely_camera_plane():
    profile = sim_gold_profiler()
    assert profile.distance_m == pytest.approx(0.3048)
    assert profile.reference_face == "85Rb cell atomic exit face"
    assert "Likely" in profile.distance_provenance
    assert profile.intensity.shape == (profile.y_mm.size, profile.x_mm.size)
    assert np.all(np.isfinite(profile.intensity))
    assert profile.intensity.min() >= 0
    assert profile.intensity.max() == 1
    assert np.array_equal(profile.horizontal, profile.intensity[profile.y_mm == 0][0])
    assert np.array_equal(profile.vertical, profile.intensity[:, profile.x_mm == 0][:, 0])


def test_profiler_has_three_spots_in_the_recorded_order_and_a_pump_annulus():
    profile = sim_gold_profiler()
    assert [spot.name for spot in profile.spots] == ["probe", "pump", "conjugate"]
    peaks, _ = find_peaks(profile.horizontal, prominence=.17)
    assert profile.x_mm[peaks] == pytest.approx([-1.659, 0, 1.803], abs=.02)
    probe, pump, conjugate = profile.spots
    assert probe.width_mm[0] > conjugate.width_mm[0] > pump.width_mm[0]
    assert probe.width_mm[1] > conjugate.width_mm[1] > pump.width_mm[1]
    gray = appearance_signal([0, .20, .32, .55], 0, (pump,))
    assert gray[2] > gray[1] > gray[3]
    assert gray[2] / gray[0] == pytest.approx(.13, abs=.02)
    assert pump.ring_radius_mm == pytest.approx(.317, abs=.002)
