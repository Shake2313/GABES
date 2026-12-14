"""Model-transition records for retirement candidates.

A retirement candidate keeps a legacy model callable while a replacement is
validated. This module records, per candidate, which model a result actually
used, why, and which gates still block a default switch or removal. It holds no
physics: schemes resolve their own eligibility and pass the reason here.

``docs/checklist.json`` stays canonical for gates and decisions. Each gate below
names the checklist entry it mirrors; ``status`` changes only in a commit that
cites the evidence (``tests/test_model_transition.py`` checks the references).
A passed gate is evidence for a user decision, never an automatic default switch.
"""

from dataclasses import dataclass


GATE_OPEN = "open"
GATE_PASSED = "passed"
GATE_STATUSES = (GATE_OPEN, GATE_PASSED)

# What a result used, relative to the transition.
LEGACY = "legacy"                      # the legacy model ran because it was requested or is the default
CANDIDATE_OPT_IN = "candidate_opt_in"  # the candidate ran because the user selected it
CANDIDATE_DEFAULT = "candidate_default"  # reserved: after a user-decided default switch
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
    id: str            # checklist item id
    scheme: str
    legacy: tuple      # model ids kept callable for replay
    candidate: object  # replacement model id, or None for a distinct diagnostic
    gates: tuple = ()
    replay: str = ""   # how saved settings and model IDs replay
    removal: str = ""  # condition before the legacy bridge may be deleted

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
    replay="A saved seeded_gain_model replays as saved; a missing key means lumped_legacy. "
           "Legacy gain-calibration and coupling fixtures force lumped_legacy.",
    removal="Both gates pass, the user switches the default, the noise and calibration "
            "paths no longer need lumped gains, and the user decides retirement.",
)

TRANSITIONS = {t.id: t for t in (FWM_SEEDED_GAIN,)}
