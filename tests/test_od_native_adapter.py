"""The AutoOD callback can supply only the already selected display samples."""
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from gabes.experimental_alignment import AxisAlignment
from gabes.od_profile_fit import ODFitCancelled, fit_native_od_profile


@dataclass(frozen=True)
class Settings:
    probe_mw: float = 0.


def _fit(*, relative=False, metadata=None, **options):
    grid = np.linspace(-2., 2., 201)
    theory = 1 - .4 * np.exp(-((grid + .5) / .17)**2) - .2 * np.exp(-((grid - .8) / .3)**2)
    sample = slice(20, -20)
    trace = SimpleNamespace(detuning=grid[sample],
                            transmission=((theory - .1) / 2 if relative else theory)[sample],
                            is_absolute_transmission=not relative)
    if metadata is not None:
        trace.transmission_provenance = metadata
    return fit_native_od_profile(
        trace, Settings(), AxisAlignment(), (-1.6, 1.6), {},
        evaluate=lambda _: (grid, theory), window=lambda x: (x[0], x[-1]),
        power_field="probe_mw", **options)


@pytest.mark.parametrize("relative", [False, True])
def test_native_display_fits_supplied_signal_without_assuming_provenance(relative):
    result = _fit(relative=relative)
    assert result.relative is relative
    assert result.input_provenance is None
    assert result.rmse < 1e-12
    assert result.alignment.signal_scale == pytest.approx(2. if relative else 1.)
    assert result.alignment.signal_offset == pytest.approx(.1 if relative else 0.)
    metadata = {"source": "desktop measurement"}
    with_metadata = _fit(relative=relative, metadata=metadata, fit_input="display")
    assert with_metadata.input_provenance == metadata
    assert with_metadata.alignment == result.alignment


@pytest.mark.parametrize("fit_input", ["raw", "raw_denoised"])
def test_native_display_cannot_substitute_for_a_raw_fit(fit_input):
    with pytest.raises(ValueError, match="requires raw samples"):
        _fit(fit_input=fit_input)


def test_native_display_rejects_unknown_input_and_propagates_cancellation():
    with pytest.raises(ValueError, match="Unknown fit input"):
        _fit(fit_input="unknown")
    with pytest.raises(ODFitCancelled):
        _fit(cancelled=lambda: True)
