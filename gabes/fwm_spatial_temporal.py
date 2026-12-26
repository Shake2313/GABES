"""Temporal Galerkin assembly for the radial Spatial weak operator.

At fixed pump, Q spans the weighted grating drives. Integrate the two
arms of Q once, then contract Q^H source(Q) with all incident and emitted
modes. Keep the full causal history, including coherences between slabs.
Only translations by whole slabs with identical time meshes can share
the unwhitened response. Reapply the two local whitening maps afterwards.
"""
from itertools import groupby
from time import perf_counter

import numpy as np

from . import core
from .fwm_spatial_history import _StageResponse, path_response
from .fwm_spatial_modal_operator import _orbit_motion, _orbit_points, _orbit_step, modal_nodes


def _panels(layers):
    """Disjoint support at every drive jump. Bound the size of each Gram."""
    edges = np.r_[0, np.flatnonzero(np.diff(layers))+1, len(layers)]
    for a, b in zip(edges[:-1], edges[1:]):
        for lo in range(a, b, 384):
            yield slice(lo, min(lo+384, b))


def _spatial_grams(raw, transform, layers, sw):
    # The grating changes with the beat. The transverse Gram does not.
    for ix in _panels(layers):
        b = (sw[ix, None]*raw[ix]) @ transform
        yield ix, b @ b.conj().T


def _basis(grams, phases, order):
    """Leading real left singular vectors of a weighted drive basis.

    Use Re(D D^H) for [Re D, Im D]. Sum the phase outer products before
    multiplying the transverse Gram. The rank estimate uses one common
    FFT normalization for all rotations. The actual contractions include
    every m phase and both slab whitening maps. Split at drive jumps
    and allocate the rank across all panels by squared singular value.
    """
    pieces = []
    for ix, transverse in grams:
        p = phases[ix].reshape(len(transverse), -1)
        gram = (transverse*(p @ p.conj().T)).real
        values, vectors = np.linalg.eigh(gram)
        pieces.append((ix, values, vectors))
    spectrum = np.concatenate([item[1] for item in pieces])
    keep = np.argsort(-spectrum)[:order]
    q = np.zeros((len(phases), len(keep)))
    for ix, _, vectors in pieces:
        use = np.flatnonzero((keep >= ix.start) & (keep < ix.stop))
        q[ix, use] = vectors[:, keep[use]-ix.start]
    return q


def _spatial_samples(basis, segment):
    path, t, (ids, *_), coords, _, phase_z, copies = segment
    xyz, rule = modal_nodes(coords, "radau5")
    pos = xyz.reshape(-1, 3)
    points, angles = _orbit_points(pos, copies)
    raw = basis.path_values(pos, np.repeat(ids, 3))
    sw = np.sqrt((np.diff(t)[:, None]*rule/path.duration_s).ravel())
    layers = np.repeat(ids-ids.min(), 3)
    turns = np.exp(1j*angles[:, None]*basis.m)
    motion = _orbit_motion(path, t, copies, phase_z)
    grams = tuple(_spatial_grams(raw, basis.transform, layers, sw))
    return points, raw, sw, layers, turns, motion, grams


def _geometry(setup, basis, segment, order, samples):
    path, t, _, _, _, phase_z, copies = segment
    points, raw, sw, layers, turns, motion, grams = samples
    phases = setup.grating_phases(points)
    q = _basis(grams, phases, order)
    # Each temporal column is confined to one receiving slab. Store only
    # its nonzero rows, without the two slab-specific whitening factors.
    tables = []
    for j in range(int(layers.max())+1):
        ix = np.flatnonzero(layers == j)
        active = np.flatnonzero(np.any(q[ix], axis=0))
        left = q[np.ix_(ix, active)].T*sw[ix]
        b = raw[ix]
        coeff = np.empty((2, copies, len(active), basis.count), complex)
        for arm in range(2):
            for k in range(copies):
                coeff[arm, k] = (left @ (phases[ix, k, arm, None]*b))*turns[k]
        tables.append((active, coeff))
    max_step = _orbit_step(setup, path, t, copies, phase_z, motion)
    return q, sw, phases[:, 0], tables, max_step


def _response(setup, segment, drives, q, sw, phase, shared):
    """Project both ends with the same Radau metric in the atomic frame."""
    path, t, _, _, _, phase_z, _ = segment
    n, rank = q.shape
    out = np.empty((2, rank, 2, rank), complex)
    # path_response temporarily holds several complex stage tables.
    # Bound those even on very slow chords and reuse corrected pump stages.
    chunk = max(1, 1_200_000//(4*n))
    saved = None
    calls = peak = 0
    for first in range(0, rank, chunk):
        last = min(first+chunk, rank)
        width = 2*(last-first)
        drive = np.zeros((n, 2, width), complex)
        for arm in range(2):
            drive[:, arm, arm::2] = (phase[:, arm].conj()/sw)[:, None]*q[:, first:last]
        stages = drive.reshape(-1, 3, 2, width)
        if shared is None:
            endpoints = np.concatenate((np.zeros_like(drive[:1]), drive[2::3]))
            result = path_response(setup, path, t, drives[0], endpoints, phase_z_m=phase_z,
                                   stage_samples=(drives[1], stages),
                                   return_pump_path=last < rank, pump_path=saved)
            saved = result.pump_path
            if saved is not None:
                peak = max(peak, saved.nbytes)
            source, checks = result.weak_stages, result.diagnostics
        else:
            source, checks = shared(setup, stages)
            peak = shared.states.nbytes
        source = source.reshape(n, 2, width)
        for arm in range(2):
            block = q.T @ ((sw*phase[:, arm])[:, None]*source[:, arm])
            out[arm, :, :, first:last] = block.reshape(rank, -1, 2).transpose(0, 2, 1)
        calls += 1
    return out, checks, calls, peak


def _contract(response, tables):
    """Sum over copies after forming every m to m' transition."""
    _, copies, _, count = tables[0][1].shape
    d = len(tables)*count
    block = np.zeros((d, 2, d, 2), complex)
    for i, (rows, left) in enumerate(tables):
        for j, (cols, right) in enumerate(tables):
            if not len(rows) or not len(cols):
                continue
            part = block[i*count:(i+1)*count, :, j*count:(j+1)*count]
            for a in range(2):
                for b in range(2):
                    r = response[a, :, b][np.ix_(rows, cols)]
                    val = (r @ right[b]).reshape(-1, count)
                    part[:, a, :, b] = left[a].reshape(-1, count).conj().T @ val
    return block/copies


def _aligned(first, other, dz):
    """Require identical Radau cuts, up to roundoff in translated face hits."""
    p, t, ids, _, _, _, _ = first
    u = other[1]
    if t.shape != u.shape or np.max(abs(t-u)) > 128*np.finfo(float).eps*p.duration_s:
        return False
    shift = other[2][0]-ids[0]
    delta = other[0].position_m[2]-p.position_m[2]
    return (np.all(shift == shift[0]) and shift[0] > 0
            and abs(delta-shift[0]*dz) <= 128*np.finfo(float).eps*abs(delta))


def _families(material, nodes):
    """Only contiguous wall-wall translations may be interpolated."""
    def key(seg):
        p, _, _, r, _, phase_z, copies = seg
        if not nodes or phase_z is not None:
            return None
        ends = r[[0, -1]]
        if (np.any(ends[:, 2] <= 0.) or np.any(ends[:, 2] >= material.z[-1])
                or not np.allclose(np.hypot(ends[:, 0], ends[:, 1]), material.groups[0].radius,
                                   rtol=1.e-10, atol=0.)):
            return None
        return p.position_m[:2], p.velocity_m_s, p.duration_s, copies

    for label, group in groupby(material._segments(grouped=True), key):
        family = []
        for seg in group:
            if label is None:
                yield [seg]
                continue
            if family and not _aligned(family[-1], seg, material.spacing[2]):
                yield family
                family = []
            family.append(seg)
        if family:
            yield family


def _tasks(material, pump, nodes, setups):
    for family in _families(material, nodes):
        ref = family[0]
        records = []
        for seg in family:
            drives = material._pump_on_path(pump, seg[3])
            offset = seg[0].position_m[2]-ref[0].position_m[2]
            if not records:
                base = drives[1]
            phase = np.vdot(base, drives[1])
            unit = phase/abs(phase) if phase else 1.
            # A constant pump phase is a Nambu gauge. The phase *along*
            # each chord stays in the sampled pump, including its Doppler
            # shift. Undo this gauge and the translated grating on emission.
            gauge = tuple(s.grating_phases([0., 0., offset])*[unit.conjugate(), unit]
                          for s in setups)
            first = int(seg[2][0].min())
            records.append((first, seg[4].sum(), gauge, tuple(x*unit.conjugate() for x in drives)))
        yield ref, records


def _family(setups, basis, segment, records, order, nodes, share):
    """One translated family per task. Never send pump histories to the parent."""
    with core.blas_single_thread():
        samples = _spatial_samples(basis, segment)
        n = len(records)
        count = min(nodes, n) if nodes else n
        chosen = np.rint(np.linspace(0, n-1, count)).astype(int) if count > 1 else [n//2]
        states = {}
        results = []
        for setup in setups:
            q, sw, phase, tables, step = _geometry(setup, basis, segment, order, samples)
            blocks, checks = [], []
            calls = peak = 0
            for j in chosen:
                drives = records[j][3]
                if share and j not in states:
                    states[j] = _StageResponse(setup, segment[0], segment[1], drives[1])
                r, check, solves, size = _response(setup, segment, drives, q, sw, phase,
                                                    states.get(j))
                check["max_grating_step_rad"] = step
                calls += solves
                peak = max(peak, size)
                checks.append(check)
                blocks.append(_contract(r, tables))
            results.append((blocks, checks, calls, q.shape[1]*2, peak))
        return chosen, results


def assemble_temporal(material, basis, pump, controls):
    """Single-operator interface for callers with a prepared basis."""
    return assemble_temporal_batch((material,), basis, pump, controls, share=False)[0]


def assemble_temporal_batch(materials, basis, pump, controls, *, share=True):
    """Assemble one independent (slab, mode, arm) matrix per beat."""
    material = materials[0]
    if material.response is not path_response:
        raise ValueError("temporal assembly requires the physical path_response")
    setups = tuple(mat.setup for mat in materials)
    start = perf_counter()
    nz, m = len(material.z)-1, basis.count
    outputs = [np.zeros((nz*m, 2, nz*m, 2), complex) for _ in materials]
    order, nodes = controls.time_order, controls.axial_nodes

    def tasks():
        for segment, records in _tasks(material, pump, nodes, setups):
            meta = [(first, weight, gauge) for first, weight, gauge, _ in records]
            yield meta, (setups, basis, segment, records, order, nodes, share), {}

    paths = families = columns = largest = calls = integrated = peak = 0
    for meta, (chosen, results) in material._ordered(_family, tasks()):
        paths += len(meta)
        families += 1
        positions = np.array([meta[j][0] for j in chosen])
        for i, (mat, out, result) in enumerate(zip(materials, outputs, results)):
            blocks, checks, solves, width, size = result
            for check in checks:
                mat._update_diagnostics(check)
            # Rank and chunk counts depend only on panel sizes and order.
            if i == 0:
                peak = max(peak, size)
                integrated += len(blocks)
                columns += width*len(blocks)
                largest = max(largest, width)
                calls += solves
            for first, weight, gauges in meta:
                hi = min(np.searchsorted(positions, first), len(positions)-1)
                block = blocks[hi]
                if hi and positions[hi] != first:
                    f = (first-positions[hi-1])/(positions[hi]-positions[hi-1])
                    block = (1.-f)*blocks[hi-1]+f*block
                ix = slice(first*m, first*m+len(block))
                gauge = gauges[i]
                out[ix, :, ix, :] += block*(weight*gauge.conj()[:, None, None]*gauge)
    for mat, out in zip(materials, outputs):
        if not paths or not np.isfinite(out).all():
            raise ValueError("temporal assembly requires finite nonempty responses")
        # Apply the whitening only once, after all members and families.
        matrix = out.reshape(nz, m, 2, nz, m, 2)
        for k, transform in enumerate(basis.maps):
            for arm in range(2):
                rows = matrix[k, :, arm]
                rows[:] = (transform.conj().T @ rows.reshape(m, -1)).reshape(rows.shape)
                cols = matrix[:, :, :, k, :, arm]
                cols[:] = cols @ transform
        mat.diagnostics.update(weak_passes=1, weak_path_seconds=perf_counter()-start,
                               operator_paths=paths, operator_columns=columns,
                               operator_max_columns=largest, weak_factorizations_per_pass=calls,
                               axial_families=families, integrated_paths=integrated,
                               time_order=order, axial_nodes=nodes, largest_pump_path_bytes=peak)
    return tuple(out.reshape(nz*m*2, -1) for out in outputs)


def _linear_green(green, dz, factors):
    """Extend midplane propagation to the constant and linear Legendre modes.

    In u in [0,1], phi = (1, sqrt(12)*(u-1/2)). Projecting the retarded
    integral of phi gives [[1/2, -c], [c, 0]], c = 1/sqrt(12).
    Its symmetric part is exactly the boundary work of the mean source.
    Only that source reaches later slabs. The mode order within each
    slab is (constant, slope), then transverse mode and arm.
    """
    width = len(factors)
    n = len(green)//width
    out = np.zeros((n, 2, width, n, 2, width), complex)
    out[:, 0, :, :, 0] = green.reshape(n, width, n, width)
    out = out.reshape(2*len(green), -1)
    i = np.arange(len(out)).reshape(n, 2, width)[:, 0]
    out[i+width, i] = dz/np.sqrt(12.)*factors
    out[i, i+width] = -out[i+width, i]
    return out


def solve_temporal(material, pump, controls, operator, vacuum):
    """The single-beat path uses the same correction and stopping rules."""
    return solve_temporal_batch((material,), pump, controls, (operator,), (vacuum,),
                                share=False)[0]


def solve_temporal_batch(materials, pump, controls, operators, vacua, *, share=True):
    """Replay only beats that still need a direct check, in input order.

    A suspended iteration holds its own LU and two-column solution. Chord
    histories stay in the worker for one pass regardless of ensemble size.
    """
    from copy import copy
    from dataclasses import replace
    from .fwm_spatial_modal_operator import _weak_operator

    iterations = [_iterations(m, controls, op, v)
                  for m, op, v in zip(materials, operators, vacua)]
    results = [None]*len(materials)
    direct = [copy(m) for m in materials]
    for mat in direct:
        mat.diagnostics = mat.diagnostics.copy()
    elapsed = np.zeros(len(materials))
    pending = dict.fromkeys(range(len(materials)))
    replay_controls = replace(controls, reuse_pump_path=False)
    while pending:
        drives = {}
        for i, response in pending.items():
            try:
                drives[i] = iterations[i].send(response)
            except StopIteration as done:
                results[i] = done.value
                materials[i]._update_diagnostics(direct[i].diagnostics)
                materials[i].diagnostics["direct_check_seconds"] = float(elapsed[i])
        if not drives:
            break
        active = tuple(direct[i] for i in drives)
        replay = _weak_operator(active[0], pump, replay_controls, bounded=True,
                                prepared=operators[0].basis, action_only=True,
                                batch=active if share else None)
        if share:
            exact = replay(tuple(drives.values()))
        else:
            exact = (replay.evaluate(drives[0]),)
        pending = dict(zip(drives, exact))
        for i in drives:
            elapsed[i] += direct[i].diagnostics["weak_path_seconds"]
    return tuple(results)


def _iterations(material, controls, operator, vacuum):
    """Solve (I - M G) s = M b. Yield full-grid drives for direct replay.

    Reuse the factorization for any defect in the uncompressed map.
    The final check includes all physical planes and both inputs.
    """
    from scipy.linalg import lu_factor, lu_solve

    from .fwm_spatial_contracts import LIMITS
    from .fwm_spatial_local import _relative
    from .fwm_spatial_modal_operator import _weak_factor, _weak_source
    from .fwm_spatial_modes import propagate_weak
    from .fwm_spatial_replay import _green, _project

    basis = operator.basis
    linear = operator.linear_moment

    def mean(source):
        if linear:
            return source.reshape(-1, 2, basis.count, 2, 2)[:, 0]
        return source

    def planes(source):
        return propagate_weak(operator.setup, operator.grid, basis.z_m, vacuum.field[0],
                              source_per_m=_weak_source(operator.setup, basis, mean(source)),
                              boundary_tolerance=None)

    matrix = operator.matrix
    green = _green(operator)
    incident = _project(operator, vacuum.field)
    if linear:
        factors = np.tile(_weak_factor(operator.setup), basis.count)
        green = _linear_green(green, basis.z_m[1], factors)
        padded = np.zeros((len(matrix), 2), complex)
        mean(padded)[:] = incident.reshape(-1, basis.count, 2, 2)
        incident = padded
    system = np.eye(len(matrix), dtype=complex) - matrix @ green
    inverse = lu_factor(system, overwrite_a=True)
    del system
    source = lu_solve(inverse, matrix @ incident)
    stack = planes(source)
    calls, checks, corrections = 1, 0, 0
    error = np.inf
    drive = None
    while calls < controls.max_calls:
        if linear:
            drive = incident + green @ source
            # Use the propagated faces for the mean, including the full FFT
            # grid. The slope and its feedback are internal to this slab.
            rows = mean(drive)
            rows[:] = (_project(operator, stack.field).reshape(rows.shape)
                       - basis.z_m[1]/np.sqrt(12.) * _weak_factor(operator.setup)[:, None]
                       * source.reshape(-1, 2, basis.count, 2, 2)[:, 1])
            if controls.time_order is None:
                exact = matrix @ drive
            else:
                exact = yield drive.reshape(-1, 2*basis.count, 2, 2)
        else:
            drive = _project(operator, stack.field).reshape(-1, basis.count, 2, 2)
            exact = yield drive
        check = planes(exact)
        error = max(_relative(check.field[..., j], stack.field[..., j]) for j in range(2))
        if linear:
            error = max(error, *(_relative(exact[:, j], source[:, j]) for j in range(2)))
        checks += 1
        calls += 1
        if checks == 1:
            material.diagnostics["initial_direct_residual"] = error
        if error <= LIMITS.residual or calls+2 > controls.max_calls:
            break
        source += lu_solve(inverse, exact-source)
        stack = planes(source)
        corrections += 1
        calls += 1
    if linear and drive is not None:
        # The faces do not determine the internal slope or its feedback.
        # Keep the drive that passed the final direct check, after correction.
        drive.setflags(write=False)
        material.linear_drive = drive
    material.diagnostics.update(direct_checks=checks, defect_corrections=corrections)
    return stack, error, calls
