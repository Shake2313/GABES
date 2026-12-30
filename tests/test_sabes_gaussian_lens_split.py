"""Gaussian propagation in SABES and gabes.beam_transport: what is shared, what is pinned.

Shared, bit for bit: the ray-matrix law of q (``beam_transport.q_through``) and the
wavefront curvature (``inverse_curvature_per_m``, ``curvature_radius_m``), used by
``Frame``, ``single_beam`` and ``sim_gold_gaussian``.

Pinned, not merged: the thin lens of ``sabes.beamstate.GaussianMode`` keeps
1/q' = 1/q - 1/f with the waist re-solved from Re and Im q; ``Frame.through`` uses
(A q + B)/(C q + D). As complex numbers they agree to 1e-14 of |q|. But Re q at an
imposed waist, the telescope's output waist position and the cell-centre curvature
radius of the single-beam input are rounding residues, and they change sign or size
under the other law. Choosing one law is a user decision (AGENTS.md, Unified engine).
"""
import math

import numpy as np

from gabes import beam_transport as bt
from sabes import single_beam
from sabes.beamline import build_source_chain
from sabes.beamstate import GaussianMode
from sabes.devices import Telescope
from sabes.sim_gold_gaussian import trace_sim_gold_gaussian

RNG = np.random.default_rng(20261231)
CASES = [(GaussianMode(w, lam, z_m=z, m2=m2), f) for w, lam, z, m2, f in zip(
    10**RNG.uniform(-4.5, -2.5, 2000), RNG.uniform(400e-9, 1600e-9, 2000),
    RNG.uniform(-3.0, 3.0, 2000), RNG.uniform(1.0, 3.0, 2000),
    RNG.choice((-1., 1.), 2000)*10**RNG.uniform(-2.0, 1.0, 2000))]


def test_curvature_is_one_implementation():
    for mode, _ in CASES:
        q = mode.q
        assert bt.inverse_curvature_per_m(q) == (1/q).real
        old = (1./q).real
        assert single_beam._curvature_radius(mode) == (math.inf if old == 0. else 1./old)
    planar = GaussianMode(0.5e-3, 795e-9)
    assert bt.inverse_curvature_per_m(planar.q) == 0. and single_beam._curvature_radius(planar) == math.inf
    frame = bt.Frame.from_mode(CASES[0][0])
    assert tuple(frame.inverse_curvature_per_m) == ((1/frame.q_x).real, (1/frame.q_y).real)
    sample = trace_sim_gold_gaussian("pump").planes[2]
    assert sample.inverse_curvature_per_m == (1.0/sample.mode.q).real


def test_frame_keeps_its_ray_matrix_law():
    for mode, f in CASES[:200]:
        q = mode.q
        moved, _ = bt.Frame.from_mode(mode).through(bt.thin_lens(f))
        assert moved.q_x == (1.*q + 0.)/((-1./f)*q + 1.)
        assert bt.q_through(q, bt.thin_lens(f)) == moved.q_x


def test_the_two_lens_laws_are_pinned_and_their_split_is_small():
    worst = 0.
    for mode, f in CASES:
        q, lens = mode.q, mode.through_thin_lens(f)
        # GaussianMode as on main da33057: 1/q' = 1/q - 1/f, waist from Im q'.
        pinned = 1.0/(1.0/q - 1.0/f)
        assert lens.z_m == pinned.real
        assert lens.waist_m == math.sqrt(pinned.imag*mode.wavelength_eff_m/math.pi)
        matrix = bt.q_through(q, bt.thin_lens(f))
        worst = max(worst, abs(matrix - pinned)/abs(pinned))
    assert worst < 1e-14


def test_the_values_that_would_move_are_rounding_residues():
    """Zero by design; the size and sign of what is left depend on the lens law."""
    beam = build_source_chain().pump
    for f1, f2 in ((0.3, 0.15), (0.4, 0.15), (0.1, -0.05)):
        out = Telescope(f1, f2).apply(beam.with_mode(GaussianMode(1.0e-3, 795e-9))).mode
        assert abs(out.z_m) < 1e-14*abs(out.q)
    for arm in ("pump", "seed"):
        centre = trace_sim_gold_gaussian(arm).cell_centre.mode
        assert abs(centre.q.real) < 1e-14*abs(centre.q)
        made = single_beam.cell_beam_input(build_source_chain(), arm, 0.075)
        assert abs(made.cell_centre_curvature_radius_m) > 1e13
