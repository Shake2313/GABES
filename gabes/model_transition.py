"""Model-transition records for retirement candidates.

A retirement candidate keeps a legacy model callable while a replacement is
validated. This module records, per candidate, which model a result actually
used, why, and which gates still block a default switch or removal. It holds no
physics: schemes resolve their own eligibility and pass the reason here.

``docs/checklist.json`` stays canonical for gates and decisions. Each gate below
names the checklist entry it mirrors; ``status`` changes only in a commit that
cites the evidence (``tests/test_model_transition.py`` checks the references).
A passed gate is evidence for a user decision, never an automatic default switch.
The user may also switch a default with gates open; the gates then block removal only.
"""

from dataclasses import dataclass


GATE_OPEN = "open"
GATE_PASSED = "passed"
GATE_STATUSES = (GATE_OPEN, GATE_PASSED)

# What a result used, relative to the transition.
LEGACY = "legacy"                      # the legacy model ran because it was requested or is the scheme's default
CANDIDATE_OPT_IN = "candidate_opt_in"  # the candidate ran because the user selected it
CANDIDATE_DEFAULT = "candidate_default"  # the candidate ran and is the default (user-decided switch)
FALLBACK = "fallback"                  # the candidate was requested but another model ran
CALIBRATED = "calibrated"              # a calibration replaced the uncalibrated model's gains
DISTINCT = "distinct_diagnostic"       # not a retirement candidate; kept on purpose
STATUSES = (LEGACY, CANDIDATE_OPT_IN, CANDIDATE_DEFAULT, FALLBACK, CALIBRATED, DISTINCT)


@dataclass(frozen=True)
class Gate:
    id: str
    checklist_ref: str  # "<item id>" or "<item id>.<key>[.<key>...]"
    status: str = GATE_OPEN
    evidence: str = ""  # required when status is passed

    def __post_init__(self):
        if self.status not in GATE_STATUSES:
            raise ValueError(f"Unknown gate status {self.status!r}")
        if self.status == GATE_PASSED and not self.evidence:
            raise ValueError(f"Gate {self.id} is passed without evidence")


@dataclass(frozen=True)
class Transition:
    id: str            # checklist item id, optionally "#part" when one item covers several
    scheme: str
    legacy: tuple      # model ids kept callable for replay
    candidate: object  # replacement model id, or None for a distinct diagnostic
    gates: tuple = ()
    replay: str = ""   # how saved settings and model IDs replay
    removal: str = ""  # condition before the legacy bridge may be deleted
    default_switched: str = ""  # date of the user decision that made the candidate the default
    candidate_built: bool = True  # False: the replacement does not exist yet

    def __post_init__(self):
        if self.candidate is None and self.gates:
            raise ValueError(f"{self.id}: a distinct diagnostic has no retirement gates")

    @property
    def checklist_item(self):
        return self.id.split("#", 1)[0]

    @property
    def open_gates(self):
        return tuple(g.id for g in self.gates if g.status != GATE_PASSED)


def resolve(transition, *, requested, applied, status, reason="", scope="", **detail):
    """Return the record a scheme attaches after it has chosen a model."""
    if status not in STATUSES:
        raise ValueError(f"Unknown transition status {status!r}")
    if status == FALLBACK and not reason:
        raise ValueError("A fallback needs its reason")
    return dict(transition=transition.id, requested=requested, applied=applied,
                status=status, reason=reason, scope=scope,
                candidate=transition.candidate, open_gates=list(transition.open_gates),
                **detail)


FWM_SEEDED_GAIN = Transition(
    id="fwm-zeeman24-b0-default-reference",
    scheme="fwm",
    legacy=("lumped_legacy",),
    candidate="zeeman24_b0",
    gates=(
        Gate("fast_gate", "fwm-zeeman24-b0-default-reference.default_switch_gate.fast_gate"),
        Gate("residual_gate", "fwm-zeeman24-b0-default-reference.default_switch_gate.residual_gate"),
    ),
    default_switched="2027-01-01",
    replay="A saved seeded_gain_model replays as saved; a missing key means lumped_legacy. "
           "Legacy gain-calibration and coupling fixtures force lumped_legacy.",
    removal="Both gates pass, the noise and calibration "
            "paths no longer need lumped gains, and the user decides retirement.",
)

# Stage 2 map (registry only). Schemes attach resolve() where they already
# choose a path; until then these entries document scope for coverage.
OD_SAS_EXACT_REGIMES = Transition(
    id="od-sas-exact-maxwell-remaining-cell-regimes",
    scheme="sas",
    legacy=("Legacy velocity grid",),
    candidate="Exact Maxwell Voigt",
    gates=(Gate("per_regime_convergence",
                "od-sas-exact-maxwell-remaining-cell-regimes.acceptance_criteria"),),
    replay="Coated, Ne, measured-Ne, segmented and Cs cells keep the velocity grid; "
           "existing model IDs replay unchanged. Since product review B3 (2026-12-19) "
           "every pumped velocity-grid path builds its pump-state table over the full "
           "scan plus k·v span (the ±14 Γ_eff grid extended at its own step and phase). "
           "Results computed before that clamp the table at ±14 Γ_eff and differ only "
           "where scan ± k·v leaves that band; sealed archive bytes stay as recorded.",
    removal="Per-regime grid convergence and Exact comparison pass and the user approves each regime.",
    candidate_built=False,
)

FIELD_HISTORY_FAST = Transition(
    id="field-history-fast-across-schemes",
    scheme="sas",
    legacy=("od_rb_field_history_v1",),
    candidate="field_history_fast",
    gates=(Gate("per_scheme_error_and_time", "field-history-fast-across-schemes.acceptance_criteria"),),
    replay="Field history uses the Reference model; Fast exists only on the B=0 linear path.",
    removal="Not a removal: the Reference stays. Fast becomes the automatic default inside its "
            "validated range (user decision 2026-12-08).",
    candidate_built=False,
)

NE_REENTRY_DIFFUSION = Transition(
    id="buffer-gas-transit-diffusion-extension",
    scheme="magneto",
    legacy=("cylinder wall diffusion and spin destruction",),
    candidate="beam crossing and re-entry diffusion",
    gates=(Gate("reentry_validation", "buffer-gas-transit-diffusion-extension.acceptance_criteria"),),
    replay="Gas cells keep the current cylinder model (user decision 2026-12-08).",
    removal="Re-entry model validated against the no-buffer limit and Knudsen range, then a user decision.",
    candidate_built=False,
)

OD_SAS_JOINT_FINITE = Transition(
    id="od-sas-finite-pump-finite-probe-joint-model",
    scheme="sas",
    legacy=("finite_power_2level_gaussian_propagation_v3",),
    candidate="joint two-beam population model",
    gates=(Gate("user_approves_model_and_targets",
                "od-sas-finite-pump-finite-probe-joint-model.activation_trigger"),
           Gate("pump_off_and_weak_probe_limits",
                "od-sas-finite-pump-finite-probe-joint-model.acceptance_criteria")),
    replay="Pump plus finite probe uses the two-level Gaussian propagation estimate.",
    removal="Joint model passes both limits and the user approves its operating range.",
    candidate_built=False,
)

NE_MEASURED_COEFFICIENTS = Transition(
    id="ui-retirement-coverage-ne-psr#ne",
    scheme="sas",
    legacy=("Legacy broadening",),
    candidate="Measured Ne reference",
    gates=(Gate("temperature_segmented_replay", "ui-retirement-coverage-ne-psr.acceptance_criteria"),),
    replay="Legacy broadening (78.2/0 MHz at 20 Torr) stays the default; the measured reference "
           "is opt-in.",
    removal="Temperature range, segmented cells and saved-setting replay verified, then a separate "
            "user decision on the default coefficient.",
)

PSR_DIAGNOSTICS = Transition(
    id="ui-retirement-coverage-ne-psr#psr",
    scheme="psr",
    legacy=("Conditional squeezing", "RF squeezing", "thermal RF", "Rb87 D1 steady state"),
    candidate=None,
    replay="Each PSR calculation is a separate diagnostic with its own coverage.",
)

RYDBERG_READOUTS = Transition(
    id="rydberg-readout-validity-guardrails",
    scheme="rydberg_eit",
    legacy=("static AT readout", "finite-IF sensitivity"),
    candidate=None,
    replay="Static AT and finite-IF stay separate gates; Doppler and calibration modes are "
           "not changed without opacity calibration and data.",
)

TRANSITIONS = {t.id: t for t in (
    FWM_SEEDED_GAIN, OD_SAS_EXACT_REGIMES, FIELD_HISTORY_FAST, NE_REENTRY_DIFFUSION,
    OD_SAS_JOINT_FINITE, NE_MEASURED_COEFFICIENTS, PSR_DIAGNOSTICS, RYDBERG_READOUTS)}
