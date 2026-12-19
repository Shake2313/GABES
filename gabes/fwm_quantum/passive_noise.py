"""Ordered passive vacuum-noise propagation of eligible FWM segments (A05).

Photon-flux coordinates ``(a, b^dagger)`` with signs ``(+1, -1)`` only. Each
segment drift ``M`` must first pass :func:`gabes.quantum.traveling.
passive_vacuum_eligibility`. Only then is a bath built: one independent vacuum
loss reservoir per mode with rate ``alpha_i = s_i K_ii``, ``K = -(M J + J
M^dagger)``. For the annihilator ``a`` vacuum fills the greater ordering, for
the creator ``b^dagger`` the lesser one, so ``D_greater - D_lesser = K``.

The segments are integrated exactly (augmented exponential) and composed in
spatial order: the noise of an earlier segment is transported through every
later one. An active diagonal or a nonreciprocal coupling refuses the whole
row; nothing is rescaled or replaced by a diagonal bath, and the drift is
never altered. Absorption already in ``M`` is not applied again. Active or correlated reservoirs are a
separate model (A09) and are never produced here.
"""

import numpy as np

from ..quantum.contracts import GeneratorFrequencyAxis
from ..quantum.traveling import (
    LocalNambuGenerator, compose_segments, constant_segment, passive_vacuum_eligibility)

MODE_LABELS = ("probe a", "conjugate b^dagger")
SIGNS = (1, -1)
STATIC_FRAME = "static mean-field drift (no RF dispersion)"
RESERVOIR_NAMES = ("vacuum loss: probe a", "vacuum loss: conjugate b")


def passive_vacuum_generator(drift, *, rtol=1e-10, frame=STATIC_FRAME, omega_rad_s=(0.0,),
                             mode_labels=MODE_LABELS):
    """Local generator of one eligible flux drift with its vacuum-loss baths.

    ``drift`` is one (2, 2) block [m^-1], or one block per frequency of
    ``omega_rad_s``. Raises ``ValueError`` naming the reasons when the drift is
    not passive-vacuum eligible; no bath is built in that case.
    """
    drift = np.asarray(drift, dtype=complex)
    if drift.ndim == 2:
        drift = drift[None]
    axis = GeneratorFrequencyAxis(np.asarray(omega_rad_s, float), frame)
    if drift.shape != (len(axis.omega_rad_s), 2, 2):
        raise ValueError("one 2x2 flux drift per generator frequency required")
    audit = passive_vacuum_eligibility(drift, SIGNS, rtol=rtol, mode_labels=mode_labels)
    if not audit["all_eligible"]:
        reasons = sorted({reason for row in audit["reasons"] for reason in row})
        raise ValueError("drift is not passive-vacuum eligible: " + ", ".join(reasons))
    # A loss deficit beyond the eligibility tolerance was refused above; only
    # rounding inside that tolerance is set to zero here. The drift is used as is.
    alpha = np.maximum(audit["required_loss_rate_per_m"], 0.0)
    signs = np.asarray(SIGNS)
    greater = np.zeros((2, len(axis.omega_rad_s), 2, 2), complex)
    lesser = np.zeros_like(greater)
    for mode in range(2):
        if signs[mode] > 0:
            greater[mode, :, mode, mode] = alpha[:, mode]
        else:
            lesser[mode, :, mode, mode] = alpha[:, mode]
    return LocalNambuGenerator(axis, signs, tuple(mode_labels), drift, greater, lesser,
                               RESERVOIR_NAMES)


def propagate_passive_segments(segment_drift, segment_length_m, *, rtol=1e-10,
                               frame=STATIC_FRAME, omega_rad_s=(0.0,)):
    """Compose eligible segments in spatial order (first entry first).

    Returns the ordered :class:`~gabes.quantum.traveling.NambuTransfer` and the
    per-segment eligibility audit. Any ineligible segment raises before any
    bath exists, naming the first such segment and its reasons.
    """
    drifts = np.asarray(segment_drift, dtype=complex)
    lengths = np.asarray(segment_length_m, dtype=float).reshape(-1)
    if drifts.ndim == 3:
        drifts = drifts[:, None]
    if drifts.ndim != 4 or drifts.shape[0] != lengths.size or drifts.shape[-2:] != (2, 2):
        raise ValueError("one flux drift (per frequency) per segment length required")
    if np.any(~np.isfinite(lengths)) or np.any(lengths < 0):
        raise ValueError("finite nonnegative segment lengths required")
    audit = passive_vacuum_eligibility(drifts, SIGNS, rtol=rtol, mode_labels=MODE_LABELS)
    eligible = np.all(audit["eligible"], axis=-1) if audit["eligible"].ndim > 1 else audit["eligible"]
    if not np.all(eligible):
        first = int(np.flatnonzero(~eligible)[0])
        per_freq = len(audit["reasons"]) // lengths.size
        reasons = sorted({r for row in audit["reasons"][first*per_freq:(first+1)*per_freq]
                          for r in row})
        raise ValueError(f"segment {first} is not passive-vacuum eligible: " + ", ".join(reasons))
    total = None
    for drift, length in zip(drifts, lengths):
        segment = constant_segment(
            passive_vacuum_generator(drift, rtol=rtol, frame=frame, omega_rad_s=omega_rad_s),
            length)
        total = segment if total is None else compose_segments(total, segment)
    return total, audit


def symmetric_covariance(transfer):
    """Vacuum-input symmetrized covariance ``(N_greater + N_lesser)/2``.

    For a real phase-matched drift ``2*Re`` of this is the amplitude-quadrature
    covariance of ``(X_a, X_b)`` with unit vacuum variance.
    """
    greater, lesser = transfer.vacuum_output()
    return 0.5*(greater + lesser)


def production_row_passive_noise(raw, probe_GHz, *, rtol=1e-10):
    """Ordered passive vacuum noise of one solved row, or the reason it has none.

    Uses the A04 eligibility replay. A row with any active or nonreciprocal
    segment stays unavailable with its reasons; no bath or noise is produced.
    """
    from .eligibility import production_row_eligibility
    from ..schemes import fwm

    eligibility = production_row_eligibility(raw, probe_GHz, rtol=rtol)
    if not eligibility["available"]:
        return {"available": False, "status": eligibility["status"], "bath_constructed": False}
    if eligibility["first_ineligible_segment"] is not None:
        return {
            "available": False, "status": "NOT_PASSIVE_VACUUM",
            "probe_GHz": eligibility["probe_GHz"],
            "first_ineligible_segment": eligibility["first_ineligible_segment"],
            "reasons": eligibility["reasons"],
            "bath_constructed": False,
            "scope": eligibility["scope"],
        }
    replay = fwm.selected_row_segments(raw, probe_GHz)
    segments = eligibility["flux_drift_per_m"]
    # The recurrence uses one uniform slice length for every segment.
    lengths = np.broadcast_to(np.asarray(replay["segment_length_m"], float), (len(segments),))
    transfer, _ = propagate_passive_segments(segments, lengths, rtol=rtol)
    greater, lesser = transfer.vacuum_output()
    return {
        "available": True, "status": "PASSIVE_VACUUM_PROPAGATED",
        "probe_GHz": eligibility["probe_GHz"],
        "row_index": eligibility["row_index"],
        "mode_labels": MODE_LABELS,
        "segment_count": int(len(segments)),
        "flux_transfer": transfer.transfer[0],
        "noise_greater": transfer.noise_greater[0],
        "noise_lesser": transfer.noise_lesser[0],
        "vacuum_output_greater": greater[0],
        "vacuum_output_lesser": lesser[0],
        "commutator_residual": transfer.audit()["maximum_commutator_relative_residual"],
        "bath_constructed": True,
        "scope": ("independent passive vacuum loss per mode, ordered segments, static "
                  "mean-field drift; not a detector PSD and not an active/correlated bath"),
    }
