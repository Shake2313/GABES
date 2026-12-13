"""Per-isotope rest-frame trajectories for a single linear probe in a zero-field Rb cell.

Detunings are angular frequencies relative to this isotope's fine-structure centroid.
The magnetic-sublevel rate projection omits inter-transition coherences. A D2
trajectory from this solver therefore does not establish agreement with a full OBE.
"""
from . import species
from .ballistic_pumping import BallisticProbe85D1


class BallisticProbe(BallisticProbe85D1):
    """One Rb isotope and D line. Paths and phase-space quadratures use the v2 solver.

    The optional intrinsic optical HWHM includes natural and homogeneous
    broadening only. Its default assumes a pure saturated vapor at the kinetic
    temperature. Supply the cell's width for cold-spot or mixture calculations.
    """

    def __init__(self, isotope, line, temperature_k, optical_hwhm_rad_s=None):
        if isotope not in (species.RB85, species.RB87) or line not in ("D1", "D2"):
            raise ValueError("Rb beam-crossing histories require Rb85 or Rb87 and line D1 or D2.")
        self._initialize(isotope, line, temperature_k, optical_hwhm_rad_s)
