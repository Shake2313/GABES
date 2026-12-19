"""Channel eligibility of the production FWM mean recurrence at one solved row.

Adapter only. It replays the stored row segment by segment
(:func:`gabes.schemes.fwm.selected_row_segments`), converts every segment
drift to photon-flux coordinates once (:func:`gabes.observables.
canonical_drift_from_field`) and audits whether independent passive vacuum
loss alone could complete it (:func:`gabes.quantum.traveling.
passive_vacuum_eligibility`). No bath is built and no noise is computed: an
ineligible row stays ineligible, with the reason per segment.
"""

import numpy as np

from ..observables import canonical_drift_from_field, gaussian_mode_area
from ..quantum.traveling import passive_vacuum_eligibility
from ..schemes import fwm

MODE_LABELS = ("probe a", "conjugate b^dagger")
SIGNS = (1, -1)


def production_row_eligibility(raw, probe_GHz, *, rtol=1e-10):
    """Flux-coordinate drift and passive-vacuum eligibility of one solved row."""
    replay = fwm.selected_row_segments(raw, probe_GHz)
    if not replay["available"]:
        return {"available": False, "status": replay["status"]}
    missing = [key for key in ("omega_probe_rad_s", "omega_conjugate_rad_s", "w_probe_m")
               if key not in raw]
    if missing:
        return {"available": False, "status": "UNAVAILABLE_MODE_METADATA", "missing": missing}
    index = replay["row_index"]
    omega_probe = float(np.asarray(raw["omega_probe_rad_s"])[index])
    omega_conj = float(np.asarray(raw["omega_conjugate_rad_s"])[index])
    area_probe = float(gaussian_mode_area(raw["w_probe_m"]))
    area_conj = area_probe*replay["conjugate_power_ratio"]
    flux_drift, _ = canonical_drift_from_field(
        replay["segment_drift_per_m"], omega_probe, omega_conj, area_probe, area_conj)
    flux_transfer, _ = canonical_drift_from_field(
        replay["transfer"], omega_probe, omega_conj, area_probe, area_conj)
    audit = passive_vacuum_eligibility(flux_drift, SIGNS, rtol=rtol, mode_labels=MODE_LABELS)
    failing = np.flatnonzero(~audit["eligible"])
    reasons = sorted({reason for row in audit["reasons"] for reason in row})
    length = float(raw["cell_length_m"])
    diagonal = np.real(np.diagonal(replay["drift_per_m"]))
    j = np.diag(SIGNS).astype(complex)
    defect = flux_transfer@j@flux_transfer.conj().T - j
    return {
        "available": True,
        "status": audit["status"][0] if audit["all_eligible"] else "NOT_PASSIVE_VACUUM",
        "row_index": index,
        "probe_GHz": replay["probe_GHz"],
        "mode_labels": MODE_LABELS,
        "flux_drift_per_m": flux_drift,
        "flux_transfer": flux_transfer,
        "flux_transfer_commutator_defect_max": float(np.max(np.abs(defect))),
        "segment_eligible": audit["eligible"],
        "segment_reasons": audit["reasons"],
        "reasons": reasons,
        "first_ineligible_segment": int(failing[0]) if failing.size else None,
        "required_loss_rate_per_m": audit["required_loss_rate_per_m"],
        "nonreciprocal_norm_per_m": audit["nonreciprocal_norm_per_m"],
        "noise_difference_per_m": audit["noise_difference_per_m"],
        "net_cross_off_transmission": tuple(float(value) for value in np.exp(2.0*diagonal*length)),
        "bath_constructed": False,
        "scope": ("passive vacuum loss only; active or correlated baths need a separate, "
                  "independently validated model"),
    }
