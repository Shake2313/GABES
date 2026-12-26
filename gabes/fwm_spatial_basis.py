"""Optional transverse Galerkin coupling for spatial FWM.

The FFT planes still carry the full paraxial fields. Only the map between
those planes and moving atoms is truncated. A fixed real Hermite-Gaussian
basis per optical arm leaves all tilt, grating, curvature and Gouy phases
in the existing optical and atomic operators. Orders and the FFT domain
must be refined independently.
"""

from operator import index

import numpy as np

from .beam import peak_intensity
from .fwm_spatial_beams import beam_axis_xy
from .fwm_spatial_contracts import Setup
from .paraxial import ParaxialGrid
from .quantum.contracts import readonly_array


def _functions(x, center, waist, order):
    """Normalized 1D oscillator functions in inverse square root metres."""
    t = (x-center)/waist
    u = np.empty((len(t), order+1))
    u[:, 0] = peak_intensity(1., waist)**.25*np.exp(-t*t)
    if order:
        u[:, 1] = 2*t*u[:, 0]
    for n in range(2, order+1):
        u[:, n] = 2*t*u[:, n-1]/np.sqrt(n) - np.sqrt((n-1)/n)*u[:, n-2]
    return u


def _finite(value, shape):
    a = np.asarray(value)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"expected a finite array of shape {shape}")
    return a


def _spectral_error(gram):
    """Worst free-space overlap error for a unit superposition of modes."""
    return float(np.max(np.linalg.norm(gram-np.eye(gram.shape[-1]), ord=2, axis=(-2, -1))))


class HermiteBasis:
    """Real transverse profiles with nx + ny <= order, centred at mid-cell axes.

    The nominal waist sets the scale of each arm, even for displaced foci.
    A field's trailing axes are empty for the pump or (2,2) for weak Nambu
    rows and incident columns. There is no conjugation of field samples.
    The same real functions are used on drive and reciprocal readout.
    """

    def __init__(self, setup, grid, z_m, order):
        if not isinstance(setup, Setup) or not isinstance(grid, ParaxialGrid):
            raise TypeError("Setup and ParaxialGrid required")
        if isinstance(order, (bool, np.bool_)) or index(order) < 0:
            raise ValueError("nonnegative integer HG order required")
        z = readonly_array(z_m, real=True)
        if (z.ndim != 1 or len(z) < 2 or z[0] != 0 or z[-1] != setup.cell.length_m
                or np.any(np.diff(z) <= 0)):
            raise ValueError("increasing z from zero to cell length required")
        self.grid, self.z_m, self.order = grid, z, index(order)
        self.modes = tuple((n-j, j) for n in range(self.order+1) for j in range(n+1))
        self.count = len(self.modes)
        self._ix, self._iy = np.asarray(self.modes).T
        self._families = tuple((*beam_axis_xy(beam, z[-1]/2), beam.waist_m)
                               for beam in (setup.pump, setup.probe, setup.conjugate))
        self._axes = []
        self.grid_error = 0.
        for x, y, waist in self._families:
            hx = _functions(grid.x_m, x, waist, self.order)
            hy = _functions(grid.y_m, y, waist, self.order)
            self._axes.append((hx, hy))
            gx = (hx.T@hx)[np.ix_(self._ix, self._ix)]
            gy = (hy.T@hy)[np.ix_(self._iy, self._iy)]
            self.grid_error = max(self.grid_error, _spectral_error(gx*gy*grid.pixel_area_m2))

    def _basis(self, points, family):
        x, y, waist = self._families[family]
        hx = _functions(points[:, 0], x, waist, self.order)
        hy = _functions(points[:, 1], y, waist, self.order)
        return hx[:, self._ix]*hy[:, self._iy]

    def _map(self, values, prefix, function):
        a = np.asarray(values)
        if a.shape == prefix:
            return function(_finite(a, prefix), 0)
        _finite(a, prefix+(2, 2))
        arms = [function(a[..., i, j], i+1) for i, j in np.ndindex(2, 2)]
        return np.stack(arms, axis=-1).reshape(arms[0].shape+(2, 2))

    def project(self, field, *, slabs=False):
        """Project the FFT fields on all faces, or on the material planes."""
        def reduce_plane(a, family):
            x, y = self._axes[family]
            return (y.T@a@x)[:, self._iy, self._ix]*self.grid.pixel_area_m2

        return self._map(field, (len(self.z_m)-int(slabs),)+self.grid.shape, reduce_plane)

    def synthesize(self, out):
        """Return modal sources or face fields to the FFT grid, without scaling."""
        def plane(c, family):
            x, y = self._axes[family]
            a = np.zeros((n, self.order+1, self.order+1), dtype=c.dtype)
            a[:, self._iy, self._ix] = c
            return y@a@x.T

        n = len(out)
        if n not in (len(self.z_m)-1, len(self.z_m)):
            raise ValueError("expected one array per material plane or z face")
        return self._map(out, (n, self.count), plane)

    def _points(self, xyz_m):
        xyz = readonly_array(xyz_m, real=True)
        if xyz.shape[-1:] != (3,):
            raise ValueError("Cartesian positions required")
        points = xyz.reshape(-1, 3)
        tol = 128*np.finfo(float).eps*self.z_m[-1]
        if np.any((points[:, 2] < -tol) | (points[:, 2] > self.z_m[-1]+tol)):
            raise ValueError("sample outside cell length")
        return points, xyz.shape[:-1]

    def _axial(self, xyz_m):
        points, shape = self._points(xyz_m)
        z = np.clip(points[:, 2], 0., self.z_m[-1])
        i = np.clip(np.searchsorted(self.z_m, z)-1, 0, len(self.z_m)-2)
        u = ((z-self.z_m[i])/(self.z_m[i+1]-self.z_m[i]))[:, None]
        return points, shape, i, u

    def weak_columns(self, xyz_m, first, stop, *, local):
        """Drive each active (face, mode, arm) independently along one chord.

        The active slabs have indices first through stop-1. A local slice
        uses the same midpoint value for the entire path, so a single face
        basis suffices. Its response is divided equally between both faces
        at assembly. The finite-cell case retains every active face.
        """
        points, shape, i, u = self._axial(xyz_m)
        if not 0 <= first < stop < len(self.z_m) or (local and stop != first+1):
            raise ValueError("invalid active modal layers")
        if local:
            hats = np.ones((len(points), 1))
        else:
            faces = np.arange(first, stop+1)
            hats = (1.-u)*(i[:, None] == faces) + u*(i[:, None]+1 == faces)
            if not np.allclose(hats.sum(axis=1), 1., atol=1e-11, rtol=0.):
                raise ValueError("missing active interpolation face")
        values = np.zeros((len(points), 2, hats.shape[1], self.count, 2), complex)
        for row in (0, 1):
            values[:, row, :, :, row] = hats[..., None]*self._basis(points, row+1)[:, None, :]
        return values.reshape(shape + (2, hats.shape[1]*self.count*2))

    def sample(self, coeff, xyz_m):
        """Evaluate at arbitrary (...,3) samples, including all Radau stages.

        Only z is interpolated, between the two optical faces of each slice.
        No nearest-pixel clamp is applied in x or y.
        """
        points, shape, i, u = self._axial(xyz_m)
        def evaluate(c, family):
            return np.einsum("pm,pm->p", self._basis(points, family),
                             (1.-u)*c[i]+u*c[i+1]).reshape(shape)

        return self._map(coeff, (len(self.z_m), self.count), evaluate)

    def zeros(self, weak=False):
        """Allocate additive source coefficients, one row per material plane."""
        return np.zeros((len(self.z_m)-1, self.count) + ((2, 2) if weak else ()), complex)

    def _blocks(self, xyz_m, layers, area_weights_m2):
        points, shape = self._points(xyz_m)
        ids = np.broadcast_to(layers, shape).ravel()
        weights = np.broadcast_to(readonly_array(area_weights_m2, real=True), shape).ravel()
        if (ids.dtype.kind not in 'iu' or np.any(ids < 0) or np.any(ids >= len(self.z_m)-1)
                or np.any(weights < 0)):
            raise ValueError("valid integer layers and nonnegative area weights required")
        tol = 128*np.finfo(float).eps*self.z_m[-1]
        if np.any((points[:, 2] < self.z_m[ids]-tol) | (points[:, 2] > self.z_m[ids+1]+tol)):
            raise ValueError("sample outside its assigned axial layer")
        for layer in np.unique(ids):
            mask = ids == layer
            yield layer, mask, points[mask], weights[mask]

    def deposit(self, out, source, xyz_m, layers, area_weights_m2):
        """Add a trajectory's response at the actual readout coordinates.

        Multiply path weight by fractional duration and support area (or
        volume divided by axial layer thickness). Include stage quadrature
        weights. Do not divide by FFT pixel area. The layer IDs and area
        weights broadcast to xyz_m.shape[:-1]. Shared faces can contribute
        to either adjacent layer with the corresponding interval weight.
        """
        weak = out.ndim == 4
        tail = (2, 2) if weak else ()
        if out.shape != (len(self.z_m)-1, self.count)+tail or not np.iscomplexobj(out):
            raise ValueError("invalid output coefficient buffer")
        values = _finite(source, np.shape(xyz_m)[:-1]+tail).reshape((-1,)+tail)
        if weak:
            self._deposit_columns(out, values, xyz_m, layers, area_weights_m2, 0)
        else:
            for layer, mask, points, weights in self._blocks(xyz_m, layers, area_weights_m2):
                out[layer] += self._basis(points, 0).T@(weights*values[mask])

    def _deposit_columns(self, out, values, xyz_m, layers, area_weights_m2, first):
        for layer, mask, points, weights in self._blocks(xyz_m, layers, area_weights_m2):
            for i in range(2):
                b = self._basis(points, i+1)
                out[layer-first, :, i, :] += b.T@(weights[:, None]*values[mask, i, :])

    def deposit_block(self, source, xyz_m, layers, area_weights_m2, first, stop, *, local):
        """Deposit the response to weak_columns into an active path block."""
        ncols = self.count*2*(1 if local else stop-first+1)
        values = _finite(source, np.shape(xyz_m)[:-1]+(2, ncols)).reshape(-1, 2, ncols)
        if (not 0 <= first < stop < len(self.z_m)
                or first != np.min(layers) or stop != np.max(layers)+1):
            raise ValueError("invalid modal block limits")
        out = np.zeros((stop-first, self.count, 2, ncols), complex)
        self._deposit_columns(out, values, xyz_m, layers, area_weights_m2, first)
        return out.reshape(-1, ncols)

    def empty_overlap(self):
        """One free-gas overlap matrix per segment and per pump/s/c profile."""
        return np.zeros((len(self.z_m)-1, 3, self.count, self.count))

    def add_overlap(self, overlap, xyz_m, layers, area_weights_m2):
        """Accumulate the free-gas overlap with the same rule as deposition."""
        if overlap.shape != (len(self.z_m)-1, 3, self.count, self.count):
            raise ValueError("invalid overlap buffer")
        for layer, _, points, weights in self._blocks(xyz_m, layers, area_weights_m2):
            for j in range(3):
                b = self._basis(points, j)
                overlap[layer, j] += b.T@(weights[:, None]*b)

    def overlap_error(self, overlap):
        """Worst spectral deviation from the untruncated free-space identity.

        Includes FFT-grid quadrature and every thermal layer and optical arm.
        Neither the finite atomic boundary nor the optical box is normalized
        away. Compare with LIMITS.relative_occupancy, then separately check
        changes of the complex transfer and gains with modal order.
        """
        expected = (len(self.z_m)-1, 3, self.count, self.count)
        return max(self.grid_error, _spectral_error(_finite(overlap, expected)))


def _inverse_root(gram):
    """Positive inverse square root on the observed subspace only."""
    values, vectors = np.linalg.eigh(.5*(gram + gram.conj().T))
    keep = values > np.sqrt(np.finfo(float).eps)*max(values[-1], 0.)
    u = vectors[:, keep]
    return (u/np.sqrt(values[keep])) @ u.conj().T, int(keep.sum())


class WeakRadialBasis:
    """Regular complex spline harmonics about the pump axis.

    q = exp(-r^2/(2w)^2), w the larger weak waist. Use q times cubic
    splines in q, times ((x +/- iy)/(2w))^|m|. With four or more radial
    terms the space includes the central Gaussian q^4 on the disk.
    Nonzero harmonics vanish on axis and all modes decay
    in the wings. There is no tilted carrier in these functions.

    Q is orthonormal on the FFT grid. For atomic samples B of these same
    functions, form H = B^H W B separately per slab, with *all* angular
    blocks. Drive by B H^(-1/2) and collect with its weighted adjoint.
    This reproduces a constant response on the supported subspace and
    preserves lossless coupling even for uneven sampling. A missing
    direction has zero response. This does not alter the density test.
    """

    def __init__(self, setup, grid, z, order, azimuthal_order, radius):
        from scipy.interpolate import BSpline

        if any(setup.pump.offset_xy_m):
            raise ValueError("weak radial basis requires a centred pump")
        self.z_m = z
        self.area = grid.pixel_area_m2
        self.shape = grid.shape
        self.radius = radius
        self.scale = 2*max(setup.probe.waist_m, setup.conjugate.waist_m)
        self.orders = np.arange(-azimuthal_order, azimuthal_order+1)
        self.m = np.repeat(self.orders, order)
        self.count = len(self.m)
        degree = min(3, order-1)
        knots = np.r_[np.zeros(degree), np.linspace(0., 1., order-degree+1),
                      np.ones(degree)]
        self.spline = BSpline(knots, np.eye(order), degree)
        x, y = np.meshgrid(grid.x_m, grid.y_m)
        raw = self.values(x, y).reshape(-1, self.count)
        # Normalize before testing rank. High-|m| functions at the
        # innermost knots are small even on a well resolved grid.
        norms = np.linalg.norm(raw, axis=0)*np.sqrt(self.area)
        scaled = raw/np.where(norms > 0., norms, 1.)
        transform, rank = _inverse_root(self.area*(scaled.conj().T @ scaled))
        if rank != self.count:
            raise ValueError("weak radial basis unresolved on FFT grid, refine the grid")
        self.transform = transform/norms[:, None]
        self.profiles = scaled @ transform
        self.maps = np.zeros((len(z)-1, self.count, self.count), complex)

    def values(self, x, y):
        a = (x + 1j*y)/self.scale
        q = np.exp(-abs(a)**2)
        radial = self.spline(q)*q[..., None]
        radial[np.hypot(x, y) > self.radius] = 0.
        angular = np.where(self.orders < 0, a.conj()[..., None],
                           a[..., None])**abs(self.orders)
        count = angular.shape[-1]*radial.shape[-1]
        return (angular[..., None]*radial[..., None, :]).reshape(q.shape+(count,))

    def path_values(self, pos, layers):
        """One-sided axial coordinates, including the final Radau stage at a face."""
        raw = self.values(pos[:, 0], pos[:, 1])
        if self.count == raw.shape[1]:
            return raw
        u = (pos[:, 2]-self.z_m[layers]) / np.diff(self.z_m)[layers]
        return np.concatenate((raw, (np.sqrt(12.)*(u-.5))[:, None]*raw), axis=1)

    def prepare(self, material):
        from .fwm_spatial_modal_operator import modal_nodes

        gram = np.zeros_like(self.maps)
        for _, _, ids, coords, weight, _, rotations in material._segments(grouped=True):
            xyz, w = modal_nodes(coords, "radau5")
            b = self.values(xyz[..., 0], xyz[..., 1])
            # Average all copies exactly, before whitening. The response
            # itself has direction-dependent grating phases and cannot
            # use this free-gas selection rule.
            mask = (self.m[:, None]-self.m) % rotations == 0
            for k in np.unique(ids[0]):
                use = ids[0] == k
                v = b[use].reshape(-1, self.count)
                weights = (weight[use, None]*w).reshape(-1, 1)
                gram[k] += (v.conj().T @ (weights*v))*mask
        ranks = []
        for k, g in enumerate(gram):
            correction, rank = _inverse_root(self.transform.conj().T @ g @ self.transform)
            self.maps[k] = self.transform @ correction
            ranks.append(rank)
        material.diagnostics.update(weak_mode_count=self.count, weak_sample_ranks=tuple(ranks))

    def project(self, field, *, slabs=False):
        field = _finite(field, (len(self.z_m)-int(slabs),)+self.shape+(2, 2))
        coeff = self.profiles.conj().T @ field.reshape(len(field), -1, 4)
        return (coeff*self.area).reshape(len(field), self.count, 2, 2)

    def synthesize(self, coeff):
        field = self.profiles @ coeff.reshape(len(coeff), self.count, 4)
        return field.reshape((len(coeff),)+self.shape+(2, 2))

    def for_paths(self, *, linear=False):
        """Workers evaluate the splines and never use the FFT profiles."""
        from copy import copy
        other = copy(self)
        other.profiles = None
        if linear:
            # Preserve the measured transverse normalization of the constant
            # mode. The slope sees the very same map and its adjoint.
            other.count *= 2
            other.m = np.tile(self.m, 2)
            other.transform = np.kron(np.eye(2), self.transform)
            other.maps = np.kron(np.eye(2), self.maps)
        return other
