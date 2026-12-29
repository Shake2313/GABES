"""Mean-state coefficients for the two-stage L-stable SDIRK method."""

# The compiled population solver owns the same diagonal. Its exact source
# also identifies the stored beam-crossing coefficients.
from ._ballistic_kernel import SDIRK_DIAGONAL

_RATIO = (1.0 - SDIRK_DIAGONAL) / SDIRK_DIAGONAL


def second_rhs(state, stage):
    """Eliminate the first derivative using stage = state + gamma * dt * k1."""
    return state + _RATIO * (stage - state)


def coupled_stages(solve, x, y, first, second):
    """Advance two coupled blocks using their respective implicit stage solver.

    The caller supplies each stage's samples and diagonal step size to solve.
    The second block can be absent. Keep both stages for quadrature and audits.
    """
    u, v = solve(x, y, *first)
    rhs_y = None if v is None else second_rhs(y, v)
    next_x, next_y = solve(second_rhs(x, u), rhs_y, *second)
    return u, v, next_x, next_y


def stage_work(step, drive1, response1, drive2, response2):
    """Integrate a drive times its response in the caller's path coordinate."""
    d = SDIRK_DIAGONAL
    return step * ((1.0 - d) * drive1 * response1 + d * drive2 * response2)
