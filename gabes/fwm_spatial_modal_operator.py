"""Weak-field polarization as a linear operator on active optical faces.

The pump is fixed for a single weak solve. Each atom uses all the incident
basis columns on its own chord in one integration. Coherence propagates
along the chord even when the axial indices decrease. The operator maps
face coefficients to modal polarization per slab before the Maxwell
factor. Its lifetime is one solve, so changing any field or grid rebuilds it.
"""
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from . import core


def modal_nodes(coords, integrator):
    """Paired endpoints for trapezoids or all three Radau abscissas."""
    if integrator == "sdirk2":
        return np.stack((coords[:-1], coords[1:]), axis=1), .5
    from .fwm_spatial_atom_fast import RADAU_NODES, RADAU_WEIGHTS
    nodes = coords[:-1, None] + np.diff(coords, axis=0)[:, None]*RADAU_NODES[:, None]
    nodes[:, -1] = coords[1:]
    return nodes, RADAU_WEIGHTS


def modal_drives(basis, pump, weak_sampler, coords):
    """Use the same projected or pre-sampled pump in both weak paths."""
    if isinstance(pump, tuple):
        endpoints, stages = pump
        p = endpoints if coords.ndim == 2 else stages
    else:
        p = basis.sample(pump, coords)
    return p, None if weak_sampler is None else weak_sampler(coords)


def _path_block(setup, basis, response, pump, path, t, layers, coords, weights, local, options):
    """Integrate in a worker, returning only the reduced active block."""
    first, stop = int(layers.min()), int(layers.max())+1

    def drives(points):
        return basis.weak_columns(points, first, stop, local=local)

    with core.blas_single_thread():
        xyz, rule = modal_nodes(coords, "radau5")
        p, w = modal_drives(basis, pump, drives, coords)
        stages = modal_drives(basis, pump, drives, xyz)
        sources = response(setup, path, t, p, w, stage_samples=stages, **options)
        if sources.weak_stages is None:
            raise ValueError("Radau weak stage sources required for modal operator")
        block = basis.deposit_block(sources.weak_stages, xyz, layers[:, None],
                                    weights[:, None]*rule, first, stop, local=local)
    return first, stop, local, block, sources.diagnostics


def build_operator(material, pump_field, *, controls=None):
    """Build one dense map in order of (axial index, spatial mode, arm).

    The same map acts on both incident columns. Physical response callbacks
    must be linear in their weak arguments and accept arbitrary column counts.
    With radial or slab-mean controls, cache_operator=False instead returns
    the matrix-free action on those two columns.
    """
    if controls is not None and (controls.weak_map == "radial" or controls.drive == "slab_mean"):
        return _weak_operator(material, pump_field, controls)
    start = perf_counter()
    basis = material.basis
    if basis is None or material.integrator != "radau5":
        raise ValueError("modal operator requires mode_order and radau5")
    pump = material._prepare_pump(pump_field)
    width = 2*basis.count
    nz = len(basis.z_m)-1
    matrix = np.zeros((nz*width, (nz+1)*width), complex)

    def tasks():
        for path, t, ids, xyz, weights, phase_z in material._segments():
            drives = material._pump_on_path(pump, xyz)
            args = (material.setup, basis, material.response, drives, path, t,
                    ids[0], xyz, weights, phase_z is not None, material._phase_options(phase_z))
            yield (), args, {}

    count, columns, largest = 0, 0, 0
    for _, result in material._ordered(_path_block, tasks()):
        first, stop, local, block, diagnostics = result
        material._update_diagnostics(diagnostics)
        count += 1
        columns += block.shape[1]
        largest = max(largest, block.shape[1])
        rows = slice(first*width, stop*width)
        if local:
            half = .5*block
            matrix[rows, rows] += half
            matrix[rows, stop*width:(stop+1)*width] += half
        else:
            matrix[rows, first*width:(stop+1)*width] += block
    if not count or not np.isfinite(matrix).all():
        raise ValueError("modal operator requires nonempty finite path responses")
    matrix.setflags(write=False)
    material.diagnostics.update(operator_build_s=perf_counter()-start,
                                operator_paths=count, operator_columns=columns,
                                operator_max_columns=largest, operator_bytes=matrix.nbytes)

    def apply(weak_field):
        coeff = basis.project(weak_field).reshape(matrix.shape[1], 2)
        response = (matrix @ coeff).reshape(nz, basis.count, 2, 2)
        return material._maxwell(response, weak=True)

    return apply


def _orbit_response(setup, response, path, t, pump, points, drive, phase_z, saved, retain,
                    weak_window=None, shared=None, motion=None):
    """Share the Radau factorization across orientations, never the grating.

    points contains the initial point followed by the flattened stages.
    Columns are independent for each rotation. Relative phases convert
    every copy to the representative's frame before path_response and
    undo that change on emission.
    """
    from .fwm_spatial_history import path_response
    from .fwm_spatial_local import _rotated

    n, copies, _, cols = drive.shape
    endpoints = np.arange(0, n, 3)
    p, ps = pump
    if response is not path_response:
        # Custom callbacks own their phase convention and receive the
        # actual rotated positions and velocities.
        values = []
        diagnostics = []
        for j in range(copies):
            ray = path if copies == 1 else _rotated(path, j, copies)
            w = drive[:, j]
            result = response(setup, ray, t, p, w[endpoints],
                              stage_samples=(ps, w[1:].reshape(-1, 3, 2, cols)))
            if result.weak_stages is None:
                raise ValueError("Radau weak stage sources required")
            values.append(result.weak_stages.reshape(-1, 2, cols))
            diagnostics.append(result.diagnostics)
        return np.stack(values, axis=1), diagnostics, None

    relative = None
    if copies > 1:
        relative = setup.grating_phases(points-points[:, :1])
        drive = drive*relative[..., None]
    w = drive.transpose(0, 2, 1, 3).reshape(n, 2, -1)
    stages = w[1:].reshape(len(t)-1, 3, 2, -1)
    if shared is None:
        result = response(setup, path, t, p, w[endpoints], phase_z_m=phase_z,
                          stage_samples=(ps, stages), pump_path=saved,
                          return_pump_path=retain, weak_window=weak_window)
        values, checks, history = result.weak_stages, result.diagnostics, result.pump_path
    else:
        values, checks = shared(setup, stages)
        history = None
    sources = values.reshape(n-1, 2, copies, cols).transpose(0, 2, 1, 3)
    if relative is not None:
        sources = sources*relative[1:, ..., None].conj()
    if relative is not None or shared is not None:
        checks["max_grating_step_rad"] = _orbit_step(setup, path, t, copies, phase_z, motion)
    return sources, [checks], history


def _orbit_motion(path, t, copies, phase_z):
    from .fwm_spatial_local import _rotated

    velocities = np.array([_rotated(path, j, copies).velocity_m_s for j in range(copies)])
    if phase_z is not None:
        velocities[:, 2] = 0.
    return velocities, np.max(np.diff(t))


def _orbit_step(setup, path, t, copies, phase_z, motion=None):
    if motion is None:
        motion = _orbit_motion(path, t, copies, phase_z)
    velocities, step = motion
    k = setup.wavevectors_rad_m
    return float(np.max(abs(velocities @ (k[1:]-k[0]).T))*step)


def _orbit_points(pos, copies):
    angle = 2*np.pi*np.arange(copies)/copies
    xy = (pos[:, 0]+1j*pos[:, 1])[:, None]*np.exp(1j*angle)
    points = np.stack((xy.real, xy.imag, np.broadcast_to(pos[:, 2, None], xy.shape)), -1)
    return points, angle


def _orbit_samples(basis, coords, xyz, ids, copies):
    """Evaluate the same transverse functions on drive and emission."""
    from .fwm_spatial_basis import WeakRadialBasis

    pos = np.vstack((coords[:1], xyz.reshape(-1, 3)))
    points, angle = _orbit_points(pos, copies)
    layers = np.r_[ids[0], np.repeat(ids, 3)]
    if isinstance(basis, WeakRadialBasis):
        raw = basis.path_values(pos, layers)
        rotated = raw[:, None, :]*np.exp(1j*angle[:, None]*basis.m)
        for k in np.unique(ids):
            mask = layers == k
            rotated[mask] = rotated[mask] @ basis.maps[k]
        samples = np.broadcast_to(rotated[:, :, None, :], (*points.shape[:2], 2, basis.count))
    else:
        profiles = [basis._basis(points.reshape(-1, 3), arm) for arm in (1, 2)]
        samples = np.stack(profiles, axis=1).reshape(*points.shape[:2], 2, basis.count)
    return points, samples, layers


def _orbit_geometry(basis, segment):
    _, _, (ids, *_), coords, weights, _, copies = segment
    first, stop = int(ids.min()), int(ids.max())+1
    xyz, rule = modal_nodes(coords, "radau5")
    points, samples, layers = _orbit_samples(basis, coords, xyz, ids, copies)
    area = (weights[:, None]*rule).ravel()/copies
    take = [np.flatnonzero(layers == k) for k in range(first, stop)]
    motion = _orbit_motion(segment[0], segment[1], copies, segment[5]) if copies > 1 else None
    return points, samples, area, take, motion


def _orbit_batch(setups, basis, pump, segment, blocks, bounded):
    """One set of samples and one checked pump march for all active beats."""
    from .fwm_spatial_history import _StageResponse, path_response

    geometry = _orbit_geometry(basis, segment)
    shared = _StageResponse(setups[0], segment[0], segment[1], pump[1])
    return tuple(_orbit_block(s, basis, path_response, pump, segment, True, block, None,
                              False, bounded=bounded, geometry=geometry, shared=shared)
                 for s, block in zip(setups, blocks))


def _orbit_block(setup, basis, response, pump, segment, mean, coeff, saved, reuse,
                 weak_window=None, bounded=False, geometry=None, shared=None):
    """Return a dense active block or its action on two input columns.

    Split very wide tables across calls. Every chunk includes all copies
    so they share one factorization. Replay only the corrected pump path.
    """
    path, t, indices, _, _, phase_z, copies = segment
    ids = indices[0]
    first, stop = int(ids.min()), int(ids.max())+1
    local = phase_z is not None
    faces = stop-first+int(not mean and not local)
    width = basis.count*2
    columns = width*faces if coeff is None else 2
    if geometry is None:
        geometry = _orbit_geometry(basis, segment)
    points, samples, area, take, motion = geometry
    output = np.zeros((stop-first, basis.count, 2, columns), complex)
    diagnostics = []
    chunk = max(2, 256//copies)
    if len(t) <= 4:
        chunk = max(chunk, 4096//copies)
    if bounded:
        # Limit the largest simultaneous complex stage tables on slow
        # chords. Two columns per copy are enough for a replay pass.
        chunk = min(chunk, max(2, 262144//(3*len(ids)*copies)))
    nsteps = 0
    for start in range(0, columns, chunk):
        end = min(columns, start+chunk)
        nc = end-start
        drive = np.zeros((*samples.shape[:-1], nc), complex)
        for j, ix in enumerate(take):
            b = samples[ix]
            hats = (1.,)
            if not mean and not local:
                z = basis.z_m
                k = j+first
                u = (points[ix, 0, 2]-z[k])/(z[k+1]-z[k])
                hats = (1.-u[:, None, None, None], u[:, None, None, None])
            for face, hat in enumerate(hats, j):
                if coeff is not None:
                    drive[ix] += hat*np.einsum("nkam,mac->nkac", b, coeff[face])
                else:
                    # Write the active diagonal arm blocks directly. A
                    # dense identity multiplication costs O(modes^2).
                    lo = max(start, face*width)
                    hi = min(end, (face+1)*width)
                    if lo >= hi:
                        continue
                    values = hat*b
                    for arm in (0, 1):
                        i = lo+(arm-lo) % 2
                        subset = slice(i-start, hi-start, 2)
                        offset = (i-face*width)//2
                        drive[ix, :, arm, subset] = values[:, :, arm, offset:offset+(hi-i+1)//2]
        retain = reuse and saved is None and (coeff is not None or end < columns)
        sources, checks, history = _orbit_response(
            setup, response, path, t, pump, points, drive, phase_z, saved, retain, weak_window, shared, motion)
        if history is not None:
            saved = history
        diagnostics.extend(checks)
        nsteps += 1
        for j, ix in enumerate(take):
            ix = ix[ix != 0]
            for arm in range(2):
                b = samples[ix, :, arm].reshape(-1, basis.count)
                y = sources[ix-1, :, arm]*area[ix-1, None, None]
                output[j, :, arm, start:end] = b.conj().T @ y.reshape(-1, nc)
    size = 0 if saved is None else saved.nbytes
    if shared is not None:
        size = shared.states.nbytes
    return (first, stop, local, output.reshape(-1, columns), diagnostics,
            saved if coeff is not None and history is not None else None, size, nsteps)


@dataclass(frozen=True)
class _AssembledWeak:
    """A fixed-pump map independent of incident profiles and seed power."""
    setup: object
    grid: object
    basis: object
    mean: bool
    matrix: np.ndarray
    linear_moment: bool = False

    def __call__(self, field):
        if self.linear_moment:
            raise ValueError("slab_linear needs both source moments, use the coupled solve")
        return _apply_weak(self.setup, self.grid, self.basis, self.mean, field,
                           lambda c: self.matrix @ c.reshape(-1, 2))

    def drive_adjoint(self, receiver):
        """Adjoint of the slab kick in modal square-root photon flux.

        For slab_mean, supply the constant modes only. For
        slab_linear, both receiver and result include the slope after
        the constant modes in each slab. The matrix acts on square-root
        watts before Maxwell factors.
        Convert both sides with sqrt(hbar*c*k), cancelling the common scale.
        """
        if not self.mean:
            raise ValueError("the noise drive requires slab_mean or slab_linear")
        value = np.asarray(receiver, complex).ravel()
        if value.size != len(self.matrix):
            raise ValueError("expected one receiver per slab, mode and arm")
        dz = self.basis.z_m[1]-self.basis.z_m[0]
        root = np.sqrt(2*np.pi/self.setup.wavelengths_m[1:])
        scale = (dz*_weak_factor(self.setup)/root).conj()
        weighted = (value.reshape(-1, 2)*scale).ravel()
        adjoint = (self.matrix.T @ weighted.conj()).conj()
        return (adjoint.reshape(-1, 2)*root).ravel()


def _apply_weak(setup, grid, basis, mean, field, evaluate):
    from .fwm_spatial_modes import slab_means

    if mean:
        field = slab_means(setup, grid, basis.z_m, field)
    out = evaluate(basis.project(field, slabs=mean))
    return _weak_source(setup, basis, out)


def _weak_factor(setup):
    k = 2*np.pi/setup.wavelengths_m
    return .5j*np.array([k[1], -k[2]])


def _weak_source(setup, basis, out):
    return _weak_factor(setup)[:, None]*basis.synthesize(
        out.reshape(len(basis.z_m)-1, basis.count, 2, 2))


@dataclass(frozen=True)
class _ReplayWeak:
    setup: object
    grid: object
    basis: object
    mean: bool
    evaluate: object

    def __call__(self, field):
        return _apply_weak(self.setup, self.grid, self.basis, self.mean, field, self.evaluate)


def _weak_window(coords, radius):
    """First to last contributing Radau interval, including any gaps."""
    nodes, _ = modal_nodes(coords, "radau5")
    active = np.flatnonzero(np.any(np.hypot(nodes[..., 0], nodes[..., 1]) <= radius, axis=1))
    return (int(active[0]), int(active[-1])+1) if len(active) else None


def _weak_operator(material, pump_field, controls, *, bounded=False, prepared=None,
                   action_only=False, batch=None):
    """Build the slab map or replay its chord actions, with a solve-local cache."""
    from .fwm_spatial_basis import WeakRadialBasis

    start = perf_counter()
    materials = (material,) if batch is None else batch
    setups = tuple(m.setup for m in materials)
    linear = controls.drive == "slab_linear"
    mean = controls.drive == "slab_mean" or linear
    basis = material.basis if prepared is None else prepared
    if controls.weak_map == "radial" and prepared is None:
        radii = {group.radius for group in material.groups}
        if len(radii) != 1 or any(any(group.center) for group in material.groups):
            raise ValueError("weak radial map requires a common centred sampling disk")
        basis = WeakRadialBasis(material.setup, material.grid, material.z,
                                controls.weak_radial_order, controls.azimuthal_order, radii.pop())
        basis.prepare(material)
        for other in materials[1:]:
            for key in ("weak_mode_count", "weak_sample_ranks"):
                other.diagnostics[key] = material.diagnostics[key]
    sampler = basis.for_paths(linear=linear) if isinstance(basis, WeakRadialBasis) else basis
    pump = material._prepare_pump(pump_field)
    width = 2*sampler.count
    nz = len(material.z)-1
    ninput = nz if mean else nz+1
    saved = {}
    for mat in materials:
        mat.diagnostics.update(weak_map=controls.weak_map, drive=controls.drive,
                               weak_passes=0, weak_path_seconds=0., pump_path_bytes=0,
                               operator_paths=0, operator_columns=0, operator_max_columns=0)

    def tasks(coeff, radius):
        for i, segment in enumerate(material._segments(grouped=True)):
            path, t, ids, coords, weights, phase_z, copies = segment
            window = None
            if radius is not None:
                window = _weak_window(coords, radius)
                if window is None:
                    continue
            if copies > 1 and material.radial is None:
                raise ValueError("grouped weak rotations require a radial pump")
            drives = material._pump_on_path(pump, coords)
            if not isinstance(drives, tuple):
                drives = (material.basis.sample(drives, coords),
                          material.basis.sample(drives, modal_nodes(coords, "radau5")[0]))
            if batch is not None:
                first, stop = int(ids[0].min()), int(ids[0].max())+1
                blocks = ((None,)*len(materials) if coeff is None else
                          tuple(c[first:stop] for c in coeff))
                args = (setups, sampler, drives, segment, blocks, bounded)
            else:
                block = None
                if coeff is not None:
                    first, stop = int(ids[0].min()), int(ids[0].max())+1
                    block = coeff[first:stop+int(not mean)]
                    if phase_z is not None and not mean:
                        block = .5*(block[:1]+block[1:])
                args = (material.setup, sampler, material.response, drives, segment, mean, block,
                        saved.get(i), controls.reuse_pump_path, window, bounded)
            yield (i, copies), args, {}

    def evaluate(coeff, radius=None):
        then = perf_counter()
        shape = (nz*width, ninput*width if coeff is None else 2)
        outputs = tuple(np.zeros(shape, complex) for _ in materials)
        count = columns = largest = peak = calls = 0
        worker = _orbit_block if batch is None else _orbit_batch
        for (i, copies), results in material._ordered(worker, tasks(coeff, radius)):
            if batch is None:
                results = (results,)
            for mat, out, result in zip(materials, outputs, results):
                first, stop, local, block, diagnostics, history, size, steps = result
                for d in diagnostics:
                    mat._update_diagnostics(d)
                if history is not None:
                    saved[i] = history
                peak = max(peak, size)
                rows = slice(first*width, stop*width)
                if coeff is not None:
                    out[rows] += block
                elif local and not mean:
                    out[rows, rows] += .5*block
                    out[rows, stop*width:(stop+1)*width] += .5*block
                else:
                    out[rows, first*width:(stop+int(not mean))*width] += block
            count += 1
            columns += copies*block.shape[1]
            largest = max(largest, copies*block.shape[1])
            calls += steps
        for mat, out in zip(materials, outputs):
            if (not count and radius is None) or not np.isfinite(out).all():
                raise ValueError("weak operator requires nonempty finite path responses")
            info = mat.diagnostics
            info["weak_passes"] += 1
            info["weak_path_seconds"] += perf_counter()-then
            info["operator_paths"] += count
            info["operator_columns"] += columns
            info.update(operator_max_columns=largest, weak_factorizations_per_pass=calls,
                        largest_pump_path_bytes=peak,
                        pump_path_bytes=sum(p.nbytes for p in saved.values()))
        return outputs if batch is not None else outputs[0]

    if action_only and batch is not None:
        return evaluate
    if action_only or not controls.cache_operator:
        material.diagnostics.update(operator_bytes=0, operator_build_s=perf_counter()-start)
        return _ReplayWeak(material.setup, material.grid, basis, mean, evaluate)
    if controls.time_order is not None:
        from .fwm_spatial_temporal import assemble_temporal_batch
        matrices = assemble_temporal_batch(materials, sampler, pump, controls, share=batch is not None)
    else:
        result = evaluate(None)
        matrices = (result,) if batch is None else result
    operators = []
    for mat, matrix in zip(materials, matrices):
        mat.diagnostics.update(operator_bytes=matrix.nbytes, operator_build_s=perf_counter()-start)
        matrix.setflags(write=False)
        operators.append(_AssembledWeak(mat.setup, mat.grid, basis, mean, matrix, linear))
    return tuple(operators) if batch is not None else operators[0]
