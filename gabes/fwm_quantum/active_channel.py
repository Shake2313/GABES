"""Verified active (emission and correlated) noise channel of one solved FWM row (A10).

Adapter only. An active channel is linked only from an explicit record of
per-segment local generators that were derived from an atomic model (A09
provenance). Before any propagation each segment is verified: its drift must
equal the production replay's flux drift of the same segment (independent
reference), the generator must pass its commutator/PSD audit, its sources
must balance, and its bath must pass :func:`~gabes.fwm_quantum.noise_sources.
check_candidate_bath` (so no diagonal substitute of a correlated K). The
segments are then composed in spatial order and the composition is refined
by splitting every segment; a change beyond tolerance, or a failed audit,
refuses the row. A row outside the record's validated range is refused.
Nothing is built from a drift alone, and a refused row has no noise.
"""

import numpy as np

from ..quantum.traveling import LocalNambuGenerator, compose_segments, constant_segment
from .noise_sources import check_candidate_bath, derive_noise_sources

ACTIVE_MODEL_ID = "ordered_active_atomic_bright_seed_v1"
NO_VERIFIED_ACTIVE_SOURCE = "NO_VERIFIED_ACTIVE_SOURCE"
OUTSIDE_VALIDATED_RANGE = "OUTSIDE_VALIDATED_RANGE"
REFERENCE_MISMATCH = "ACTIVE_SOURCE_DRIFT_MISMATCH"
BATH_REJECTED = "ACTIVE_BATH_REJECTED"
SOURCES_UNBALANCED = "ACTIVE_SOURCES_UNBALANCED"
NOT_CONVERGED = "ACTIVE_CHANNEL_NOT_CONVERGED"
REASON_TEXT = {
    NO_VERIFIED_ACTIVE_SOURCE: "No atomic-model active source is recorded for this row.",
    OUTSIDE_VALIDATED_RANGE: "The row lies outside the range the active source was validated on.",
    REFERENCE_MISMATCH: ("The recorded generator drift differs from the solved row's drift; "
                         "it is not a channel of this gain."),
    BATH_REJECTED: "The recorded bath fails the ordering, positivity or correlation check.",
    SOURCES_UNBALANCED: "The recorded sources do not satisfy their balance identities.",
    NOT_CONVERGED: "Composition or its segment refinement failed; no noise is reported.",
}


def verify_active_segments(flux_drift_per_segment, generators, *, provenance, rtol=1e-8):
    """Check each recorded generator against the replayed flux drift of its segment."""
    drifts = np.asarray(flux_drift_per_segment, complex)
    generators = tuple(generators)
    if len(generators) != len(drifts):
        return {"accepted": False, "reasons": [REFERENCE_MISMATCH],
                "detail": "one generator per replayed segment required"}
    reasons, balances = [], []
    for drift, local in zip(drifts, generators):
        if not isinstance(local, LocalNambuGenerator) or local.drift.shape != (1, 2, 2):
            reasons.append(REFERENCE_MISMATCH)
            continue
        scale = max(float(np.linalg.norm(drift)), np.finfo(float).tiny)
        if np.linalg.norm(local.drift[0]-drift) > rtol*scale:
            reasons.append(REFERENCE_MISMATCH)
            continue
        try:
            sources = derive_noise_sources(local, provenance=provenance, rtol=rtol)
        except ValueError:
            reasons.append(BATH_REJECTED)
            continue
        balance = sources.balance()
        balances.append(balance)
        if (balance["net_gain_relative_residual"] > rtol or balance["minimum_rate_relative"] < -rtol
                or balance["cauchy_schwarz_excess_relative"] > rtol):
            reasons.append(SOURCES_UNBALANCED)
        check = check_candidate_bath(local.drift, local.noise_greater, local.noise_lesser,
                                     local.signs, rtol=rtol)
        if not check["accepted"]:
            reasons.append(BATH_REJECTED)
    return {"accepted": not reasons, "reasons": list(dict.fromkeys(reasons)),
            "balances": balances}


def propagate_active_segments(generators, lengths, *, refine_rtol=1e-9):
    """Compose verified segments in order and check them against a split-segment refinement."""
    lengths = np.asarray(lengths, float).reshape(-1)

    def compose(split):
        total = None
        for local, length in zip(generators, lengths):
            for _ in range(split):
                segment = constant_segment(local, length/split)
                total = segment if total is None else compose_segments(total, segment)
        return total

    try:
        coarse, fine = compose(1), compose(2)
    except ValueError as error:
        return None, {"converged": False, "error": str(error)}
    change = 0.0
    for name in ("transfer", "noise_greater", "noise_lesser"):
        a, b = getattr(coarse, name), getattr(fine, name)
        change = max(change, float(np.linalg.norm(a-b)/max(np.linalg.norm(b), np.finfo(float).tiny)))
    record = {"converged": bool(change <= refine_rtol), "refinement_relative_change": change,
              "refine_rtol": float(refine_rtol),
              "commutator_relative_residual": fine.audit()["maximum_commutator_relative_residual"]}
    return (fine if record["converged"] else None), record


def production_row_active_noise(raw, probe_GHz, record, *, rtol=1e-8, refine_rtol=1e-9):
    """Ordered active channel of one solved row from a recorded atomic source, or why not.

    ``record`` holds ``"rows"`` ({row index: tuple of per-segment
    LocalNambuGenerator}), ``"provenance"`` (model, derivation, reservoirs
    source) and ``"validated_probe_GHz"`` ((low, high)).
    """
    from ..schemes import fwm
    from .eligibility import production_row_eligibility

    base = {"available": False, "model_id": ACTIVE_MODEL_ID, "bath_constructed": False}

    def refuse(reason, **extra):
        return dict(base, status=reason, reasons=[reason], reason_text=REASON_TEXT.get(reason),
                    **extra)

    if not record or not record.get("rows"):
        return refuse(NO_VERIFIED_ACTIVE_SOURCE)
    provenance = dict(record.get("provenance") or {})
    if not all(isinstance(provenance.get(k), str) and provenance[k].strip()
               for k in ("model", "derivation", "reservoirs_source")):
        return refuse(NO_VERIFIED_ACTIVE_SOURCE, detail="provenance incomplete")
    eligibility = production_row_eligibility(raw, probe_GHz, rtol=rtol)
    if not eligibility["available"]:
        return refuse(eligibility["status"])
    low, high = record.get("validated_probe_GHz", (np.inf, -np.inf))
    if not low <= eligibility["probe_GHz"] <= high:
        return refuse(OUTSIDE_VALIDATED_RANGE, validated_probe_GHz=[float(low), float(high)])
    generators = record["rows"].get(eligibility["row_index"])
    if generators is None:
        return refuse(NO_VERIFIED_ACTIVE_SOURCE)
    verification = verify_active_segments(eligibility["flux_drift_per_m"], generators,
                                          provenance=provenance, rtol=rtol)
    if not verification["accepted"]:
        reason = verification["reasons"][0]
        return dict(refuse(reason), reasons=verification["reasons"])
    replay = fwm.selected_row_segments(raw, probe_GHz)
    lengths = np.broadcast_to(np.asarray(replay["segment_length_m"], float), (len(generators),))
    transfer, convergence = propagate_active_segments(generators, lengths,
                                                      refine_rtol=refine_rtol)
    if transfer is None:
        return refuse(NOT_CONVERGED, convergence=convergence)
    greater, lesser = transfer.vacuum_output()
    return {
        **base, "available": True, "status": "ACTIVE_CHANNEL_PROPAGATED", "reasons": [],
        "row_index": eligibility["row_index"], "probe_GHz": eligibility["probe_GHz"],
        "flux_transfer": transfer.transfer[0], "noise_greater": transfer.noise_greater[0],
        "noise_lesser": transfer.noise_lesser[0], "vacuum_output_greater": greater[0],
        "vacuum_output_lesser": lesser[0], "convergence": convergence,
        "provenance": provenance, "validated_probe_GHz": [float(low), float(high)],
        "bath_constructed": True,
        "scope": ("recorded atomic-model emission and correlated sources, verified against the "
                  "solved row's drift per segment; static mean-field drift; not a default"),
    }
