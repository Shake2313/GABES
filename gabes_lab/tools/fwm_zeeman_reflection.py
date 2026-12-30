"""Check signed reflection of the optional Zeeman noise against both direct sectors.

Run python -m gabes_lab.tools.fwm_zeeman_reflection in an isolated process.
Only the adjoint actions change during the trial. Both operator orderings,
velocity weights, detector and acceptance test still run in the native caller.
"""
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from gabes import constants, core, fwm_zeeman_gain as gain, fwm_zeeman_noise as noise
from gabes import fwm_zeeman_response as atom
from gabes.quantum.contracts import AnalysisFrequencyAxis
from gabes.quantum.readout import DetectorResponse
from gabes_lab.blocks import snapshot
from gabes_lab.blocks.io import dumps_json


def _pair(p):
    """Require the same signed mapping for the pump, weak ports and gain drives."""
    m = p.model
    perm, sign = m.weak_mirror
    expected = atom._weak_sector_mirror(m.level_F, m.level_m, m.sectors)
    if not all(np.array_equal(x, y) for x, y in zip(expected, m.weak_mirror)):
        return None
    partner, parity = atom._magnetic_reflection(m.level_F, m.level_m)
    phase = parity[:, None]*parity
    if (not np.array_equal(m.weak_coupling, -phase*m.weak_coupling[np.ix_(partner, partner)])
            or not np.array_equal(p.pump_state, phase*p.pump_state[:, partner][:, :, partner])
            or not np.array_equal(p.sources[-1], -sign[:, None]*p.sources[1][:, perm])
            or not np.array_equal(p.velocity_diagonals[-1], p.velocity_diagonals[1][perm])):
        return None
    other = sign[:, None]*p.response_bases[1][np.ix_(perm, perm)]*sign
    if not np.allclose(other, p.response_bases[-1], rtol=4*np.finfo(float).eps, atol=0.):
        return None
    # The gain solver also checks both readout rows and a positive reset rate.
    blocks = atom._direct_blocks(p, use_mirror_symmetry=True)
    return blocks[0] if len(blocks) == 1 else None


def _residuals(base, rows, omega, x):
    """Test X(L + i omega I) + C for each port before the joint residual."""
    matrix = np.broadcast_to(base, omega.shape+base.shape[-2:]).copy()
    i = np.arange(len(rows.T))
    matrix[..., i, i] += 1j*omega[..., None]
    defect = x @ matrix + rows
    norm = np.linalg.norm(matrix, axis=(-2, -1))
    size = norm[..., None]*np.linalg.norm(x, axis=-1)+np.linalg.norm(rows, axis=-1)
    ports = np.linalg.norm(defect, axis=-1)/np.maximum(size, np.finfo(float).tiny)
    size = norm*np.linalg.norm(x, axis=(-2, -1))+np.linalg.norm(rows)
    joint = np.linalg.norm(defect, axis=(-2, -1))/np.maximum(size, np.finfo(float).tiny)
    return np.max(ports.reshape(-1, len(rows)), axis=0), float(np.max(joint))


@contextmanager
def reflection_trial():
    """Pair the two actions in each native velocity chunk, or retry the whole call."""
    direct, solve = noise.atomic_port_kernels, noise.adjoint_port_solutions
    records = []

    def trial(prepared, *args, **kwargs):
        record = dict(replay=None, ports={})
        records.append(record)
        block = _pair(prepared)
        if block is None:
            record["replay"] = "structure"
            return direct(prepared, *args, **kwargs)
        base, doppler, _, readout, _ = block
        perm, sign = prepared.model.weak_mirror
        pending, offset = None, 0

        def paired(generator, rows, omega, *, return_residual):
            nonlocal pending, offset
            q = -1 if pending is None else 1
            assert return_residual and np.array_equal(rows, prepared.readouts[q])
            if q == -1:
                part = slice(offset, offset+len(omega))
                offset = part.stop
                a = np.broadcast_to(base, (len(omega), *base.shape)).copy()
                i = np.arange(len(base))
                a[:, i, i] -= prepared.delta_eff_axis_rad_s[part, None]*doppler
                x = solve(a[:, None, None], readout, omega)
                # Orthogonal polarization is odd under reflection. No conjugation.
                reflected = np.empty_like(x)
                reflected[..., perm] = -x*sign
                pending = reflected, omega
            else:
                (x, previous), pending = pending, None
                np.testing.assert_array_equal(omega, previous)
            ports, residual = _residuals(generator, rows, omega, x)
            if not np.isfinite(ports).all() or max(ports) >= 1e-12:
                raise FloatingPointError
            record["ports"][q] = np.maximum(record["ports"].get(q, 0.), ports).tolist()
            return x, residual

        try:
            with patch.object(noise, "adjoint_port_solutions", paired):
                result = direct(prepared, *args, **kwargs)
            assert pending is None and offset == len(prepared.velocity_weights)
            return result
        except (np.linalg.LinAlgError, FloatingPointError) as exc:
            record["replay"] = "pivot" if isinstance(exc, np.linalg.LinAlgError) else "residual"
            return direct(prepared, *args, **kwargs)

    with patch.object(noise, "atomic_port_kernels", trial):
        yield records


def selected_point():
    """Replay the reference example, then bracket any difference in the dB test."""
    params = dict(opd=.9, temp_c=121., pump_mw=600., pump_waist_um=530., probe_uw=8.,
                  probe_waist_um=330., cell_mm=12.5, seeded_angle_deg=.32, line_strength=.426, branch=-1)
    raw = dict(gain.context_from_params(params), transit_reset_rate_rad_s=constants.GAMMA_GG)
    detector = DetectorResponse(AnalysisFrequencyAxis.from_hz([1e5, 1e6]), [.8694]*2,
                                np.ones((2, 2), complex), 1., np.zeros(2), "test")

    def run(**options):
        direct = noise.selected_point_noise(raw, 8., detector, **options)
        with reflection_trial() as checks:
            trial = noise.selected_point_noise(raw, 8., detector, **options)
        return (direct, trial), checks

    pair, checks = run()
    diff = snapshot.compare(*(snapshot.capture(item) for item in pair))
    db = [item["convergence"]["max_quantum_db_change"] for item in pair]
    report = dict(order=["direct", "reflected"], checks=checks, db_change=db,
                  status=[item["status"] for item in pair], comparison=diff.report())
    if db[0] != db[1]:
        threshold = sum(db)/2
        boundary, _ = run(db_atol=threshold)
        report.update(db_atol=threshold, boundary_status=[item["status"] for item in boundary])
    return report


if __name__ == "__main__":
    with core.blas_single_thread():
        print(dumps_json(selected_point()), end="")
