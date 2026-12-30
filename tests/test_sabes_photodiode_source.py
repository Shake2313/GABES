"""The photodiode takes its values from the balanced detector (one source).

Before (public main da33057) ``instruments.Photodiode`` wrote the default detector's
numbers out as literals, and the page copied a ``BalancedPhotodetector`` field by field.
"""
from dataclasses import fields

import pytest

from gabes_ui.sabes import page
from sabes import instruments as I
from sabes.balanced_detector import BalancedPhotodetector
from sabes.beamline import SetupSettings, build_source_chain
from sabes.calibration import default_calibration
from sabes.detection import DetectionSettings, geometry


def test_defaults_are_the_numbers_written_out_before():
    diode = I.Photodiode()
    old = (0.58, 1e5, 4.0e6, 3.3e-12, None)
    assert (diode.responsivity_a_per_w, diode.transimpedance_v_per_a, diode.bandwidth_hz,
            diode.nep_w_per_rthz, diode.rf_max_swing_v) == old
    own = BalancedPhotodetector.from_calibration()
    assert diode.responsivity_a_per_w == own.responsivity_a_per_w
    assert diode.nep_w_per_rthz == own.setting.nep_w_per_rthz


@pytest.mark.parametrize("gain", (1e3, 1e4, 1e5, 1e6, 1e7))
@pytest.mark.parametrize("with_geometry", (False, True))
def test_from_detector_is_the_page_copy(gain, with_geometry):
    calibration, settings = default_calibration(), SetupSettings()
    detection = DetectionSettings(bpd_gain_v_per_a=gain, qe_pct_override=95.0)
    chain = build_source_chain(settings, calibration)
    shape = geometry(chain, settings, detection, calibration) if with_geometry else None
    c = calibration.value
    made = I.Photodiode.from_detector(
        BalancedPhotodetector.from_calibration(calibration, detection, shape),
        monitor_bandwidth_hz=c("bpd_monitor_bandwidth_hz"),
        monitor_noise_rms_v=c("bpd_monitor_noise_rms_v"))
    old = page._detector_from_calibration(calibration, shape, detection)
    assert [getattr(made, f.name) for f in fields(made)] == [getattr(old, f.name) for f in fields(old)]
