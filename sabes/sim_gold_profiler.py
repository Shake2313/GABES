"""Empirical 85Rb profiler appearance from Sim's setup manual, slide 16."""

from dataclasses import dataclass

import numpy as np


MODEL_ID = "sim_gold_85rb_slide16_relative_v1"
SOURCE = "Sim setup manual, slide 16, upper 85Rb panel"
SOURCE_MEDIA = "ppt/media/image13.png"
SOURCE_SHA256 = "39668801e1eb1422cc48671cae7109a4dadea9a799171843bd478f6e19f92473"
DISTANCE_M = 0.3048
REFERENCE_FACE = "85Rb cell atomic exit face"
DISTANCE_PROVENANCE = (
    "Likely 12 inches after the cell based on the retained mount. "
    "The model references distance along the pump axis from the cell's atomic "
    "exit face. The original camera position and intervening "
    "optics were not independently measured."
)
NORMALIZATION = (
    "Relative display signal with a common peak normalization. The axis scale "
    "is read from the screenshot ruler and the origin is the pump core."
)


@dataclass(frozen=True)
class Spot:
    name: str
    center_mm: tuple[float, float]
    width_mm: tuple[float, float]  # 1/e^2 radii of the fitted elliptical core
    amplitude: float
    ring_radius_mm: float = 0.0
    ring_width_mm: float = 0.0  # 1/e^2 radial half-width of the fitted annulus
    ring_amplitude: float = 0.0
    ring_y_over_x: float = 1.0


# Rounded fits from the source raster, in pump-centered screenshot coordinates.
SPOTS = (
    Spot("probe", (-1.659, 0.009), (0.420, 0.458), 0.304),
    Spot("pump", (0.0, 0.0), (0.159, 0.146), 0.948, 0.317, 0.161, 0.122, 1.023),
    Spot("conjugate", (1.803, 0.011), (0.263, 0.274), 0.847),
)


@dataclass(frozen=True)
class ProfilerAppearance:
    model_id: str
    source: str
    distance_m: float
    reference_face: str
    distance_provenance: str
    normalization: str
    x_mm: np.ndarray
    y_mm: np.ndarray
    intensity: np.ndarray
    horizontal: np.ndarray
    vertical: np.ndarray
    spots: tuple[Spot, ...]


def appearance_signal(x_mm, y_mm, spots=SPOTS):
    """Evaluate the display model on broadcastable transverse coordinates."""
    x, y = np.broadcast_arrays(x_mm, y_mm)
    signal = np.zeros_like(x, dtype=float)
    for spot in spots:
        dx, dy = x - spot.center_mm[0], y - spot.center_mm[1]
        wx, wy = spot.width_mm
        signal += spot.amplitude * np.exp(-2 * ((dx / wx) ** 2 + (dy / wy) ** 2))
        if spot.ring_amplitude:
            rho = np.hypot(dx, dy / spot.ring_y_over_x)
            signal += spot.ring_amplitude * np.exp(
                -2 * ((rho - spot.ring_radius_mm) / spot.ring_width_mm) ** 2
            )
    return signal


def sim_gold_profiler():
    """Return the empirical map and two cuts through the pump core."""
    x_mm = np.linspace(-2.5, 2.5, 401)
    y_mm = np.linspace(-1.0, 1.0, 161)
    intensity = appearance_signal(x_mm[None, :], y_mm[:, None])
    intensity /= intensity.max()
    return ProfilerAppearance(
        model_id=MODEL_ID, source=SOURCE, distance_m=DISTANCE_M,
        reference_face=REFERENCE_FACE,
        distance_provenance=DISTANCE_PROVENANCE, normalization=NORMALIZATION,
        x_mm=x_mm, y_mm=y_mm, intensity=intensity,
        horizontal=intensity[len(y_mm) // 2], vertical=intensity[:, len(x_mm) // 2],
        spots=SPOTS,
    )
