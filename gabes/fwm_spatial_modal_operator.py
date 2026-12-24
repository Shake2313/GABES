"""Weak-field polarization as a linear operator on active optical faces.

The pump is fixed for a single weak solve. Each atom uses all the incident
basis columns on its own chord in one integration. Coherence propagates
along the chord even when the axial indices decrease. The operator maps
face coefficients to modal polarization per slab before the Maxwell
factor. Its lifetime is one solve, so changing any field or grid rebuilds it.
"""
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


def build_operator(material, pump_field):
    """Build one dense map in order of (axial index, spatial mode, arm).

    The same map acts on both incident columns. Physical response callbacks
    must be linear in their weak arguments and accept arbitrary column counts.
    """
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
