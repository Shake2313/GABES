"""Compare the product's signed reflection of the Zeeman noise with the direct sectors.

Run python -m gabes_lab.tools.fwm_zeeman_reflection in an isolated process.
The reflection, its eligibility test and the direct fallback live in
gabes.fwm_zeeman_noise.atomic_port_kernels; this tool only forces the direct
route for comparison and collects the product's per-call records.
"""
from contextlib import contextmanager
from functools import partial
from unittest.mock import patch

import numpy as np

from gabes import constants, core, fwm_zeeman_gain as gain, fwm_zeeman_noise as noise
from gabes.quantum.contracts import AnalysisFrequencyAxis
from gabes.quantum.readout import DetectorResponse
from gabes_lab.blocks import snapshot
from gabes_lab.blocks.io import dumps_json


@contextmanager
def reflection_trial():
    """Collect one product record per atomic_port_kernels call: replay reason and port residuals."""
    product = noise.atomic_port_kernels
    records = []

    def trial(*args, **kwargs):
        kwargs.setdefault("reflection_log", records)
        return product(*args, **kwargs)

    with patch.object(noise, "atomic_port_kernels", trial):
        yield records


@contextmanager
def direct_sectors():
    """Force the direct solve in both sectors (the pre-reflection route)."""
    with patch.object(noise, "atomic_port_kernels", partial(noise.atomic_port_kernels, mirror_reflection=False)):
        yield


def selected_point():
    """Replay the reference example, then bracket any difference in the dB test."""
    params = dict(opd=.9, temp_c=121., pump_mw=600., pump_waist_um=530., probe_uw=8.,
                  probe_waist_um=330., cell_mm=12.5, seeded_angle_deg=.32, line_strength=.426, branch=-1)
    raw = dict(gain.context_from_params(params), transit_reset_rate_rad_s=constants.GAMMA_GG)
    detector = DetectorResponse(AnalysisFrequencyAxis.from_hz([1e5, 1e6]), [.8694]*2,
                                np.ones((2, 2), complex), 1., np.zeros(2), "test")

    def run(**options):
        with direct_sectors():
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
