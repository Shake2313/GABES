"""One beam between optics: chief ray, Gaussian frame and, if distorted, a field.

Conventions: carrier exp(i*k*z - i*omega*t), 1/e^2 intensity radii, SI units.
q = z + i*z_R as in ``sabes.beamstate.GaussianMode``, so 1/q = 1/R -
i*lambda/(pi*w^2) and R > 0 diverges. (The field phase is exp(i*k*r^2/(2*q*))
with the conjugate q*.) A thin lens with positive focal length focuses.

    E(x, y) = u(x/w_x, y/w_y)/sqrt(w_x*w_y) * exp(i*k*(x^2/2R_x + y^2/2R_y))

One ray (ABCD) matrix acts on all three parts:

    ray     (x, theta)' = M (x, theta)
    frame   q' = (A q + B)/(C q + D),   A + B/q = (w'/w) exp(-i*psi)
    field   u' = fractional Fourier transform of u by the angle psi

The angle psi is the Gouy phase gained by the frame. In the coordinate x/w it is
everything the field needs to know about the optics, so a focus, an image plane
and a long stretch of air are the same regular step (Sziklas and Siegman 1975,
Collins 1970). Coordinates of the field are measured from the chief ray, which
is exact for ABCD optics.

An undistorted beam has ``field=None``. Then only the ray and q are computed.
Not included: rays through real glass, spherical aberration, coma, coatings,
polarization-dependent mirror phases, thermal lenses, pulses and cell windows.
"""
from dataclasses import dataclass, replace
import math

import numpy as np

from .paraxial import ParaxialGrid, _diffract, _edge_mask, _positive

#: Largest power share in the outer 5 percent strip of the window (design C27).
EDGE_LIMIT = 1e-5
#: Half-width of a new field window, in frame radii.
WINDOW = 5.
_MAX_SAMPLES = 4096
_WORKERS = 4


def free_space(distance_m):
    distance = float(distance_m)
    if not np.isfinite(distance):
        raise ValueError("distance must be finite")
    return np.array(((1., distance), (0., 1.)))


def thin_lens(focal_length_m):
    focal = float(focal_length_m)
    if not np.isfinite(focal) or focal == 0.:
        raise ValueError("focal length must be finite and nonzero")
    return np.array(((1., 0.), (-1./focal, 1.)))


def train(*elements):
    """Matrix of elements listed in the order in which the light meets them."""
    total = np.eye(2)
    for element in elements:
        total = np.asarray(element, float)@total
    return total


def q_through(q, matrix):
    """Beam parameter behind one ray matrix: q' = (A q + B)/(C q + D).

    The one law for q in GABES and SABES (``Frame.through``,
    ``sabes.beamstate.GaussianMode``). ``matrix`` is not checked here.
    """
    (a, b), (c, d) = matrix
    return (a*q+b)/(c*q+d)


def inverse_curvature_per_m(q):
    """Wavefront 1/R = Re(1/q) of one axis; negative converges, zero is planar."""
    return (1/q).real


def curvature_radius_m(q):
    """Wavefront radius R of one axis; infinite only where 1/R is exactly zero."""
    inverse = inverse_curvature_per_m(q)
    return math.inf if inverse == 0. else 1./inverse


def _matrix(value):
    m = np.asarray(value, float)
    if m.shape != (2, 2) or not np.isfinite(m).all():
        raise ValueError("an optical element is a finite 2x2 ray matrix")
    if abs(np.linalg.det(m)-1.) > 1e-9:
        raise ValueError("ray matrices between equal media have determinant 1")
    return m


@dataclass(frozen=True)
class Frame:
    """Complex beam parameters of the two transverse axes at one plane.

    ``m2`` widens the frame as an embedded Gaussian (lambda -> M^2 lambda). It
    says nothing about the field, so a sampled field needs ``m2 == 1``.
    """
    q_x: complex
    q_y: complex
    wavelength_m: float
    m2: float = 1.

    def __post_init__(self):
        _positive(self.wavelength_m, "wavelength_m")
        if not np.isfinite(self.m2) or self.m2 < 1.:
            raise ValueError("M^2 must be finite and at least 1")
        for name in ("q_x", "q_y"):
            q = complex(getattr(self, name))
            if not np.isfinite(q) or q.imag <= 0.:
                raise ValueError("a beam parameter needs a positive Rayleigh range")
            object.__setattr__(self, name, q)

    @classmethod
    def from_radius(cls, radius_m, wavelength_m, curvature_radius_m=np.inf, m2=1.):
        """Frame with the radius and wavefront curvature HERE; pairs give (x, y)."""
        wavelength = _positive(wavelength_m, "wavelength_m")
        radius = np.broadcast_to(np.asarray(radius_m, float), (2,))
        curvature = np.broadcast_to(np.asarray(curvature_radius_m, float), (2,))
        if np.any(np.isnan(curvature)) or np.any(curvature == 0.):
            raise ValueError("curvature radius must be nonzero or infinite")
        inverse = 1./curvature-1j*m2*wavelength/(np.pi*np.square(radius))
        return cls(1./inverse[0], 1./inverse[1], wavelength, m2)

    @classmethod
    def from_mode(cls, mode):
        """From a round Gaussian mode with ``q``, ``wavelength_m`` and ``m2``."""
        return cls(mode.q, mode.q, mode.wavelength_m, mode.m2)

    def _pair(self, value):
        return np.array((value(self.q_x), value(self.q_y)))

    @property
    def wavenumber_per_m(self):
        return 2*np.pi/self.wavelength_m

    @property
    def radius_m(self):
        """1/e^2 radii (x, y) at this plane."""
        return self._pair(lambda q: np.sqrt(self.m2*self.wavelength_m/(-np.pi*(1/q).imag)))

    @property
    def inverse_curvature_per_m(self):
        """Wavefront 1/R of (x, y); negative converges."""
        return self._pair(inverse_curvature_per_m)

    @property
    def distance_to_waist_m(self):
        """-Re q: how far ahead the smallest radius lies (negative: behind)."""
        return self._pair(lambda q: -q.real)

    @property
    def rayleigh_m(self):
        return self._pair(lambda q: q.imag)

    @property
    def waist_radius_m(self):
        return np.sqrt(self.m2*self.wavelength_m*self.rayleigh_m/np.pi)

    def through(self, matrix_x, matrix_y=None):
        """(frame behind the element, Gouy angles gained by the two axes)."""
        mx = _matrix(matrix_x)
        my = mx if matrix_y is None else _matrix(matrix_y)
        out, angles = [], []
        for q, ((a, b), (c, d)) in ((self.q_x, mx), (self.q_y, my)):
            out.append(q_through(q, ((a, b), (c, d))))
            angles.append(-float(np.angle(a+b/q)))
        return replace(self, q_x=out[0], q_y=out[1]), tuple(angles)


def _reflect(u, axis):
    """u(-x) on an even grid whose centre sample is n/2."""
    return np.roll(np.flip(u, axis), 1, axis)


def _rotate(u, extent, angles):
    """Fractional Fourier transform of u by (psi_x, psi_y) on a fixed grid.

    With xi = x/w the frame Gaussian is exp(-xi^2) and
    exp(-i psi N) = exp(-i t xi^2) exp(-i s kappa^2/4) exp(-i t xi^2),
    t = tan(psi/2), s = sin(psi). Turning the picture over first keeps
    |psi| <= pi/2, where every factor is regular, B = 0 included.
    """
    grid = _grid(u, extent)
    turned = []
    for axis, angle in ((1, angles[0]), (0, angles[1])):
        half_turns = int(np.rint(angle/np.pi))
        if half_turns % 2:
            u = _reflect(u, axis)
        turned.append(angle-np.pi*half_turns)
    if turned == [0., 0.]:
        return u
    kappa = [2*np.pi*np.fft.fftfreq(len(axis), axis[1]-axis[0]) for axis in (grid.x_m, grid.y_m)]
    lens = [np.exp(-1j*np.tan(psi/2)*axis**2) for psi, axis in zip(turned, (grid.x_m, grid.y_m))]
    air = [np.exp(-.25j*np.sin(psi)*k**2) for psi, k in zip(turned, kappa)]
    chirp = lens[1][:, None]*lens[0][None]
    return _diffract(u*chirp, air[1][:, None]*air[0][None], workers=_WORKERS)*chirp


def _grid(u, extent):
    ny, nx = u.shape
    return ParaxialGrid(*(np.linspace(-half, half, n, endpoint=False)
                          for half, n in ((extent[0], nx), (extent[1], ny))))


def _edge_share(u, extent):
    share = abs(u)**2
    total = share.sum()
    return float(share[_edge_mask(_grid(u, extent))].sum()/total) if total else 0.


@dataclass(frozen=True)
class Beam:
    """One monochromatic beam at one plane.

    ``ray`` is (x, theta_x, y, theta_y) of the chief ray in the plane of the
    optics. ``field`` holds u in sqrt(W) per unit of (x/w_x, y/w_y) with shape
    (y, x); ``extent`` is its half-width in frame radii. ``applied`` lists the
    named elements that already acted, so none can act twice (design C21).
    """
    frame: Frame
    power_w: float
    ray: tuple = (0., 0., 0., 0.)
    field: np.ndarray = None
    extent: tuple = None
    applied: tuple = ()

    def __post_init__(self):
        power = float(self.power_w)
        if not np.isfinite(power) or power < 0.:
            raise ValueError("power must be finite and nonnegative")
        ray = tuple(float(value) for value in self.ray)
        if len(ray) != 4 or not np.isfinite(ray).all():
            raise ValueError("ray is (x, theta_x, y, theta_y)")
        object.__setattr__(self, "ray", ray)
        if self.field is None:
            object.__setattr__(self, "extent", None)
            return
        if self.frame.m2 != 1.:
            raise ValueError("a field cannot be given to a frame with M^2 above 1: "
                             "no phase is invented (design C24)")
        values = np.array(self.field, complex)
        if (values.ndim != 2 or min(values.shape) < 8 or any(n % 2 for n in values.shape)
                or not np.isfinite(values).all()):
            raise ValueError("field needs two even axes of at least 8 finite samples")
        values.setflags(write=False)
        object.__setattr__(self, "field", values)
        object.__setattr__(self, "extent", tuple(
            _positive(half, "extent") for half in np.broadcast_to(self.extent, (2,))))

    @classmethod
    def from_sampled(cls, field, grid, wavelength_m, *, ray=(0., 0., 0., 0.), applied=()):
        """Carry a sampled field [sqrt(W)/m] on, in the frame of its own moments.

        The frame is the embedded Gaussian of the second moments about the ray,
        which makes the window equally large in position and in angle. Nothing is
        fitted or removed: the choice of the frame cancels in every result.
        """
        values = np.asarray(field, complex)
        frame = moment_frame(values, grid, wavelength_m)
        wx, wy = frame.radius_m
        curvature = np.pi/wavelength_m*frame.inverse_curvature_per_m
        phase = (np.exp(-1j*curvature[1]*grid.y_m**2)[:, None]
                 * np.exp(-1j*curvature[0]*grid.x_m**2)[None])
        power = float(grid.integrated_power(values))
        half = (-grid.x_m[0]/wx, -grid.y_m[0]/wy)
        if len(grid.x_m) % 2 or len(grid.y_m) % 2 or not (
                np.isclose(grid.x_m[len(grid.x_m)//2], 0., atol=1e-9*wx)
                and np.isclose(grid.y_m[len(grid.y_m)//2], 0., atol=1e-9*wy)):
            raise ValueError("the grid must be even and sample its centre at n/2")
        return cls(frame, power, ray, values*phase*np.sqrt(wx*wy), half, applied)

    @property
    def representation(self):
        return "Gaussian" if self.field is None else "field"

    def sampled(self, samples=128, extent=WINDOW):
        """The same beam with its field written out."""
        if self.field is not None:
            return self
        blank = np.empty((samples, samples))
        xi, eta = (lambda g: (g.x_m, g.y_m))(_grid(blank, (extent, extent)))
        u = np.sqrt(2*self.power_w/np.pi)*np.exp(-eta[:, None]**2-xi[None]**2)
        return replace(self, field=u, extent=(extent, extent))

    def padded(self):
        """Twice the window at the same sampling."""
        ny, nx = self.field.shape
        if 2*max(nx, ny) > _MAX_SAMPLES:
            raise ValueError("the field window reached its largest size")
        u = np.zeros((2*ny, 2*nx), complex)
        u[ny//2:ny//2+ny, nx//2:nx//2+nx] = self.field
        return replace(self, field=u, extent=tuple(2*half for half in self.extent))

    def through(self, matrix_x, matrix_y=None, *, edge_limit=EDGE_LIMIT):
        """The beam behind any train of centred lenses, flat mirrors and air."""
        mx = _matrix(matrix_x)
        my = mx if matrix_y is None else _matrix(matrix_y)
        ray = tuple(mx@self.ray[:2])+tuple(my@self.ray[2:])
        frame, angles = self.frame.through(mx, my)
        if self.field is None:
            return replace(self, frame=frame, ray=ray)
        beam = self
        while True:
            u = _rotate(beam.field, beam.extent, angles)
            if edge_limit is None or _edge_share(u, beam.extent) <= edge_limit:
                return replace(beam, frame=frame, ray=ray, field=u)
            beam = beam.padded()

    def behind(self, name, matrix_x=None, matrix_y=None, *, transmission=1.):
        """Behind one named element: its ray matrix and its power transmission, once."""
        if name in self.applied:
            raise ValueError(f"{name} has already acted on this beam")
        share = float(transmission)
        if not 0. <= share <= 1.:
            raise ValueError("transmission must lie in [0, 1]")
        beam = self if matrix_x is None else self.through(matrix_x, matrix_y)
        if share != 1.:
            beam = replace(beam, power_w=share*beam.power_w, field=(
                None if beam.field is None else math.sqrt(share)*beam.field))
        return replace(beam, applied=self.applied+(name,))

    def on_grid(self, grid):
        """E(x, y) in sqrt(W)/m of a Gaussian beam, about its own chief ray."""
        if self.field is not None:
            raise ValueError("only an undistorted beam can be written on another grid")
        k = self.frame.wavenumber_per_m
        wx, wy = self.frame.radius_m
        bx, by = self.frame.inverse_curvature_per_m
        return (np.sqrt(2*self.power_w/(np.pi*wx*wy))
                * np.exp(-(grid.y_m/wy)**2+.5j*k*by*grid.y_m**2)[:, None]
                * np.exp(-(grid.x_m/wx)**2+.5j*k*bx*grid.x_m**2)[None])

    def masked(self, mask):
        """Behind an aperture; ``mask(x, y)`` takes metres in the plane of the optics."""
        beam = self.sampled()
        x, y = beam.axes_m
        keep = np.broadcast_to(np.asarray(mask(x[None], y[:, None]), float), beam.field.shape)
        u = beam.field*keep
        return replace(beam, field=u, power_w=_total(u, beam.extent))

    @property
    def axes_m(self):
        """Sample positions (x, y) of a field in the plane of the optics."""
        grid = _grid(self.field, self.extent)
        wx, wy = self.frame.radius_m
        return self.ray[0]+wx*grid.x_m, self.ray[2]+wy*grid.y_m

    def intensity(self, x_m=None, y_m=None):
        """(x, y, I[y, x] in W/m^2); a Gaussian takes any axes, a field its own."""
        wx, wy = self.frame.radius_m
        if self.field is not None:
            if x_m is not None or y_m is not None:
                raise ValueError("a field is returned on its own samples")
            x, y = self.axes_m
            return x, y, abs(self.field)**2/(wx*wy)
        grid = np.linspace(-WINDOW, WINDOW, 128, endpoint=False)
        x = self.ray[0]+wx*grid if x_m is None else np.asarray(x_m, float)
        y = self.ray[2]+wy*grid if y_m is None else np.asarray(y_m, float)
        return x, y, 2*self.power_w/(np.pi*wx*wy)*np.exp(
            -2*((y-self.ray[2])/wy)[:, None]**2-2*((x-self.ray[0])/wx)[None]**2)

    def moments(self):
        """Power, centre and second-moment (2 sigma) radii at this plane."""
        if self.field is None:
            wx, wy = self.frame.radius_m
            return dict(power_w=self.power_w, x_m=self.ray[0], y_m=self.ray[2],
                        radius_x_m=float(wx), radius_y_m=float(wy))
        x, y = self.axes_m
        share = abs(self.field)**2
        total = share.sum()
        if not total:
            raise ValueError("a dark beam has no radius")
        cx, cy = float((share@x).sum()/total), float((y@share).sum()/total)
        return dict(power_w=self.power_w, x_m=cx, y_m=cy,
                    radius_x_m=float(2*np.sqrt((share@(x-cx)**2).sum()/total)),
                    radius_y_m=float(2*np.sqrt(((y-cy)**2@share).sum()/total)))

    def power_in_circle(self, x_m, y_m, radius_m):
        """Power inside a circle, summed over samples of the field."""
        beam = self.sampled(512, 6.)
        x, y = beam.axes_m
        inside = (x[None]-x_m)**2+(y[:, None]-y_m)**2 < _positive(radius_m, "radius_m")**2
        return _total(beam.field*inside, beam.extent)


def _total(u, extent):
    return float(_grid(u, extent).integrated_power(u))


def moment_frame(field, grid, wavelength_m):
    """Embedded Gaussian of a field: second moments of position and angle.

    Radius and curvature follow from <x^2>, <theta^2> and <x theta> about the
    axis; the frame radius is the 2 sigma radius divided by the root of M^2.
    """
    values = np.asarray(field, complex)
    if values.shape != grid.shape:
        raise ValueError("field must match the grid")
    parameters = [quality_and_q(values, grid, wavelength_m, axis)[1] for axis in ("x", "y")]
    return Frame(*parameters, wavelength_m)


def quality_and_q(field, grid, wavelength_m, axis="x"):
    """(M^2, q) of one axis from second moments about the axis of the grid."""
    k = 2*np.pi/_positive(wavelength_m, "wavelength_m")
    a = np.asarray(field, complex)
    a, x = (a, grid.x_m) if axis == "x" else (a.T, grid.y_m)
    share = abs(a)**2
    total = share.sum()
    if not total:
        raise ValueError("a dark field has no frame")
    kappa = 2*np.pi*np.fft.fftfreq(len(x), x[1]-x[0])
    spectrum = np.fft.fft(a, axis=1)
    slope = np.fft.ifft(1j*kappa*spectrum, axis=1)
    xx = float((share@x**2).sum()/total)
    tt = float((abs(spectrum)**2@kappa**2).sum()/(abs(spectrum)**2).sum())/k**2
    xt = float((((a.conj()*slope).imag)@x).sum()/total)/k
    m2 = 2*k*np.sqrt(max(xx*tt-xt**2, 0.))
    m2 = max(m2, 1.)
    return m2, 1./(xt/xx-1j*wavelength_m*m2/(4*np.pi*xx))
