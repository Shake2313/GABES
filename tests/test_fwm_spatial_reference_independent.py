"""Independent checker tests for Node J (gabes.fwm_spatial_reference)."""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from types import SimpleNamespace

import numpy as np
import pytest

from gabes import constants, hyperfine
from gabes.fwm_spatial_chords import (
    AxialVelocityMixture,
    cylinder_importance_paths,
    intersect_cell,
)
from gabes.fwm_spatial_contracts import LIMITS, comparison_setup
from gabes.fwm_spatial_local import Controls, Conversion, LocalBudget
from gabes.fwm_spatial_modes import Receiver
from gabes.fwm_spatial_reference import (
    Importance,
    Resolution,
    Run,
    assess_refinements,
    check_density,
    compare_receivers,
    refinements,
    resonance_proposal,
    run_reference,
)


BASE_SETUP = comparison_setup("Sim", radius_m=0.004)
BASE_RES = Resolution(
    half_width_m=0.0027,
    pixels=64,
    layers=2,
    radius_m=0.00106,
    local=(1, 1, 2, 2),
    entry=(1, 2, 1, 2),
    velocity=(2, 1, 2),
    speed_cut=3.0,
    controls=Controls(steps=6, max_calls=10),
    start="local",
)
SAMPLE_T = np.array([[0.95 + 0.05j, 0.12 - 0.04j], [-0.08 + 0.15j, 1.02 - 0.03j]], dtype=complex)


def _mk_receiver(t: np.ndarray, whole_gain=None, modal_gain=None) -> Receiver:
    mg = np.abs(t) ** 2 if modal_gain is None else np.asarray(modal_gain, dtype=float)
    wg = mg.copy() if whole_gain is None else np.asarray(whole_gain, dtype=float)
    return Receiver(np.asarray(t, dtype=complex), wg, mg)


def _mk_run(
    res: Resolution,
    *,
    setup=BASE_SETUP,
    t=SAMPLE_T,
    whole_gain=None,
    modal_gain=None,
    pos_cum: float = 0.001,
    net_cum: float = 0.0005,
    pos_dark: float = 0.0,
    net_dark: float = 0.0,
    status: str = "REFINEMENT_REQUIRED",
    solution_none: bool = False,
    pump_res: float = 1e-8,
    tx_res: float = 1e-8,
    weak_res: float = 1e-8,
    occ_err: float = 0.005,
) -> Run:
    if solution_none:
        return Run(setup, res, None, None, 0.0, 0.0)
    budget = LocalBudget(
        Conversion(pos_cum, pos_cum, pos_cum, pos_dark),
        Conversion(net_cum, net_cum, net_cum, net_dark),
    )
    sol = SimpleNamespace(
        setup=setup,
        status=status,
        receiver=_mk_receiver(t, whole_gain=whole_gain, modal_gain=modal_gain),
        budget=budget,
        diagnostics={"resolution": res},
        pump_residual=pump_res,
        transmission_residual=tx_res,
        weak_residual=weak_res,
        occupancy_error=occ_err,
    )
    return Run(setup, res, None, sol, 0.0, 0.0)


def _independent_compare(a: Receiver, b: Receiver) -> tuple[float, float, float]:
    thr = LIMITS.residual ** 2
    max_log = 0.0
    max_dark = 0.0
    for arr_a, arr_b in ((a.whole_gain, b.whole_gain), (a.modal_gain, b.modal_gain)):
        for i in range(2):
            for j in range(2):
                x, y = float(arr_a[i, j]), float(arr_b[i, j])
                if min(x, y) > thr:
                    max_log = max(max_log, abs(math.log(x) - math.log(y)))
                else:
                    max_dark = max(max_dark, abs(math.sqrt(x) - math.sqrt(y)))
    max_tx = float(np.max(np.abs(a.transfer - b.transfer)))
    return max_log, max_dark, max_tx


def test_frozen_sim_and_kim_comparison_setups_and_disclosures():
    expected = {
        "Sim": (0.900, 8.0, 107.0, 0.32, 0.0125, 0.6, 530e-6, 330e-6),
        "P": (-1.04858, -16.0, 89.0, 0.45, 0.012, 1.0, 950e-6, 300e-6),
        "C": (-1.13258, -16.0, 89.0, 0.45, 0.012, 1.0, 950e-6, 300e-6),
        "D": (-1.04858, 26.0, 91.0, 0.50, 0.012, 1.0, 950e-6, 300e-6),
    }
    for label, (opd_ghz, delta_mhz, temp_c, ang_deg, length_m, p_w, wp, ws) in expected.items():
        s = comparison_setup(label, radius_m=0.010)
        assert s.detuning_rad_s == pytest.approx(2.0 * math.pi * opd_ghz * 1e9, rel=1e-12)
        assert s.delta_rad_s == pytest.approx(2.0 * math.pi * delta_mhz * 1e6, rel=1e-12)
        assert s.temperature_k == pytest.approx(temp_c + 273.15, abs=1e-12)
        assert s.cell.length_m == pytest.approx(length_m, abs=1e-12)
        assert s.pump_power_w == pytest.approx(p_w, abs=1e-12)
        assert s.seed_power_w == pytest.approx(8e-6, abs=1e-12)
        assert s.pump.waist_m == pytest.approx(wp, abs=1e-12)
        assert s.probe.waist_m == pytest.approx(ws, abs=1e-12)
        assert s.conjugate.waist_m == pytest.approx(ws, abs=1e-12)
        assert s.pump.angle_rad == 0.0
        assert s.probe.angle_rad == pytest.approx(math.radians(ang_deg), rel=1e-12)
        assert s.conjugate.angle_rad == pytest.approx(-math.radians(ang_deg), rel=1e-12)
        mid = 0.5 * length_m
        for beam in (s.pump, s.probe, s.conjugate):
            assert beam.focus_z_m == pytest.approx(mid, abs=1e-12)
            assert beam.crossing_z_m == pytest.approx(mid, abs=1e-12)

    doc = (comparison_setup.__doc__ or "").lower()
    assert "temperature" in doc and "uncertainty" in doc
    assert "calibration is disabled" in doc
    assert "residual is unity" in doc
    assert "kim seed" in doc and "assumption" in doc


def test_independent_refinements_axis_isolation_and_optional_axes():
    expected_keys = {
        "entry",
        "speed",
        "angle",
        "longitudinal",
        "transverse",
        "window",
        "time",
        "start",
        "relaxation",
        "radius",
    }
    vars_map = refinements(BASE_SETUP, BASE_RES)
    assert set(vars_map) == expected_keys

    # Check exact single-axis isolation.
    assert vars_map["entry"] == replace(BASE_RES, entry=(2, 4, 2, 4))
    assert vars_map["speed"] == replace(BASE_RES, velocity=(4, 2, 2))
    assert vars_map["angle"] == replace(BASE_RES, velocity=(2, 1, 4))
    assert vars_map["longitudinal"] == replace(BASE_RES, layers=4)
    assert vars_map["transverse"] == replace(BASE_RES, pixels=128)
    assert vars_map["window"] == replace(BASE_RES, pixels=128, half_width_m=0.0054)
    assert (vars_map["window"].half_width_m / vars_map["window"].pixels) == pytest.approx(
        BASE_RES.half_width_m / BASE_RES.pixels, rel=1e-15
    )
    assert vars_map["time"] == replace(BASE_RES, controls=replace(BASE_RES.controls, steps=12))
    assert vars_map["start"] == replace(BASE_RES, start="vacuum")
    assert vars_map["relaxation"] == replace(
        BASE_RES, controls=replace(BASE_RES.controls, relaxation=0.5)
    )
    assert vars_map["radius"] == replace(BASE_RES, radius_m=min(1.5 * BASE_RES.radius_m, BASE_SETUP.cell.radius_m))

    # Full-radius cell omits radius refinement; cap holds near wall.
    at_wall = replace(BASE_RES, radius_m=BASE_SETUP.cell.radius_m)
    assert "radius" not in refinements(BASE_SETUP, at_wall)
    near_wall = replace(BASE_RES, radius_m=0.9 * BASE_SETUP.cell.radius_m)
    assert refinements(BASE_SETUP, near_wall)["radius"].radius_m == BASE_SETUP.cell.radius_m

    # Controls exposing relaxation=0.5 toggle back to 1.0.
    half_rel = replace(BASE_RES, controls=replace(BASE_RES.controls, relaxation=0.5))
    assert refinements(BASE_SETUP, half_rel)["relaxation"].controls.relaxation == 1.0

    # Optional mode_order adds modes axis (+2).
    @dataclass(frozen=True)
    class _ModalControls(Controls):
        mode_order: int = 2

    modal_res = replace(BASE_RES, controls=_ModalControls(steps=6, max_calls=10, mode_order=2))
    modal_vars = refinements(BASE_SETUP, modal_res)
    assert "modes" in modal_vars
    assert modal_vars["modes"].controls.mode_order == 4


def test_independent_compare_receivers_oracle_and_boundaries():
    base_r = _mk_receiver(SAMPLE_T)

    # Phase-only perturbation on each of the 4 entries: gain unchanged, transfer unstable.
    for i, j in np.ndindex(2, 2):
        t_ph = SAMPLE_T.copy()
        t_ph[i, j] *= np.exp(0.30j)
        cand = _mk_receiver(t_ph)
        diff = compare_receivers(base_r, cand)
        exp_log, exp_dark, exp_tx = _independent_compare(base_r, cand)
        assert diff.log_gain == pytest.approx(exp_log, abs=1e-14)
        assert diff.dark_amplitude == pytest.approx(exp_dark, abs=1e-14)
        assert diff.complex_transfer == pytest.approx(exp_tx, abs=1e-14)
        assert diff.log_gain < 1e-12
        assert not diff.stable

    # Whole-gain-only and modal-gain-only perturbations checked independently.
    for kw in ("whole_gain", "modal_gain"):
        g_hi = np.abs(SAMPLE_T) ** 2
        g_hi[1, 0] *= math.exp(0.025)
        d_hi = compare_receivers(base_r, _mk_receiver(SAMPLE_T, **{kw: g_hi}))
        assert d_hi.log_gain == pytest.approx(0.025, rel=1e-12)
        assert not d_hi.stable

        g_lo = np.abs(SAMPLE_T) ** 2
        g_lo[1, 0] *= math.exp(0.015)
        d_lo = compare_receivers(base_r, _mk_receiver(SAMPLE_T, **{kw: g_lo}))
        assert d_lo.log_gain == pytest.approx(0.015, rel=1e-12)
        assert d_lo.stable

    # Dark channel uses absolute amplitude change instead of log.
    t_zero = SAMPLE_T.copy()
    t_zero[0, 1] = 0.0
    r_zero = _mk_receiver(t_zero)
    t_tiny = t_zero.copy()
    t_tiny[0, 1] = LIMITS.residual  # 1e-6 -> squared == threshold
    d_tiny = compare_receivers(r_zero, _mk_receiver(t_tiny))
    assert d_tiny.log_gain == 0.0
    assert d_tiny.dark_amplitude == pytest.approx(LIMITS.residual, rel=1e-12)
    assert d_tiny.stable

    t_dark_big = t_zero.copy()
    t_dark_big[0, 1] = 0.025
    d_dark_big = compare_receivers(r_zero, _mk_receiver(t_dark_big))
    assert d_dark_big.dark_amplitude == pytest.approx(0.025, rel=1e-12)
    assert not d_dark_big.stable

    # Invalid inputs rejected.
    g_neg = np.abs(SAMPLE_T) ** 2
    g_neg[0, 0] = -1e-9
    with pytest.raises(ValueError):
        compare_receivers(base_r, _mk_receiver(SAMPLE_T, whole_gain=g_neg))
    g_inf = np.abs(SAMPLE_T) ** 2
    g_inf[0, 0] = math.inf
    with pytest.raises(ValueError):
        compare_receivers(base_r, _mk_receiver(SAMPLE_T, modal_gain=g_inf))
    t_bad = SAMPLE_T.copy()
    t_bad[1, 1] = complex(math.nan, 0.0)
    with pytest.raises(ValueError):
        compare_receivers(base_r, _mk_receiver(t_bad))


def test_independent_assess_refinements_precedence_guards_and_dark_pump_inf():
    expected = refinements(BASE_SETUP, BASE_RES)
    base = _mk_run(BASE_RES)
    variants = {k: _mk_run(r) for k, r in expected.items()}

    ok = assess_refinements(base, variants)
    assert ok.status == "RESOLVED"
    assert ok.usable is True
    assert not ok.issues

    # Base UNRESOLVED cannot be rescued by passing variants.
    base_unres = _mk_run(BASE_RES, status="UNRESOLVED")
    res_base_unres = assess_refinements(base_unres, variants)
    assert res_base_unres.status == "UNRESOLVED"
    assert not res_base_unres.usable

    # Missing any single axis keeps REFINEMENT_REQUIRED.
    for missing_key in expected:
        subset = {k: v for k, v in variants.items() if k != missing_key}
        out = assess_refinements(base, subset)
        assert out.status == "REFINEMENT_REQUIRED"
        assert not out.usable
        assert missing_key in out.issues

    # Unrecognized key and mismatched metadata raise ValueError.
    with pytest.raises(ValueError):
        assess_refinements(base, {**variants, "bogus": _mk_run(BASE_RES)})
    with pytest.raises(ValueError):
        assess_refinements(base, {**variants, "angle": base})
    with pytest.raises(ValueError):
        assess_refinements(base, {**variants, "angle": _mk_run(expected["speed"])})
    with pytest.raises(ValueError):
        assess_refinements(
            base,
            {**variants, "angle": _mk_run(expected["angle"], setup=replace(BASE_SETUP, temperature_k=300.0))},
        )
    bad_diag_run = _mk_run(expected["angle"])
    bad_diag_run.solution.diagnostics["resolution"] = expected["speed"]
    with pytest.raises(ValueError):
        assess_refinements(base, {**variants, "angle": bad_diag_run})

    # Reused solution object raises ValueError.
    reused = Run(BASE_SETUP, expected["angle"], None, base.solution, 0.0, 0.0)
    with pytest.raises(ValueError):
        assess_refinements(base, {**variants, "angle": reused})

    # Status precedence: UNCONVERGED > UNRESOLVED > REFINEMENT_REQUIRED > OUTSIDE_WEAK_LIMIT.
    partial_unconv = {
        k: v for k, v in variants.items() if k != "entry"
    }
    partial_unconv["time"] = _mk_run(expected["time"], solution_none=True)
    partial_unconv["radius"] = _mk_run(expected["radius"], status="UNRESOLVED")
    assert assess_refinements(base, partial_unconv).status == "UNCONVERGED"

    # Weak limit and budget flags.
    weak_flag = assess_refinements(base, {**variants, "entry": _mk_run(expected["entry"], pos_cum=0.01)})
    assert weak_flag.status == "OUTSIDE_WEAK_LIMIT"
    assert weak_flag.weak_limit_exceeded is True
    assert weak_flag.budget_exceeded is False
    assert not weak_flag.usable

    budget_flag = assess_refinements(
        base, {**variants, "entry": _mk_run(expected["entry"], pos_cum=1.2, net_cum=1.0)}
    )
    assert budget_flag.status == "OUTSIDE_WEAK_LIMIT"
    assert budget_flag.weak_limit_exceeded is True
    assert budget_flag.budget_exceeded is True

    # Dark-pump nonzero conversion -> inf energy ratio -> UNRESOLVED and flagged.
    dark_inf = assess_refinements(
        base,
        {
            **variants,
            "window": _mk_run(expected["window"], pos_cum=math.inf, net_cum=math.inf, pos_dark=0.0, net_dark=0.0),
        },
    )
    assert dark_inf.status == "UNRESOLVED"
    assert dark_inf.weak_limit_exceeded is True
    assert dark_inf.budget_exceeded is True
    assert not dark_inf.usable

    # NaN residual or occupancy error yields UNRESOLVED.
    for field in ("pump_res", "tx_res", "weak_res", "occ_err"):
        bad = _mk_run(expected["entry"], **{field: math.nan})
        out = assess_refinements(base, {**variants, "entry": bad})
        assert out.status == "UNRESOLVED"
        assert not out.usable


def test_real_converged_pump_off_run_reference_never_resolves_single_run():
    s = replace(BASE_SETUP, pump_power_w=0.0, temperature_k=275.0)
    r_vac = replace(BASE_RES, start="vacuum")
    r_loc = replace(BASE_RES, start="local")

    run_vac = run_reference(s, r_vac)
    run_loc = run_reference(s, r_loc)

    for r, run in ((r_vac, run_vac), (r_loc, run_loc)):
        assert run.solution is not None
        assert run.solution.fixed_point_converged
        assert run.status in ("UNRESOLVED", "REFINEMENT_REQUIRED")
        assert run.status != "RESOLVED"
        assert not assess_refinements(run, {}).usable
        assert run.solution.diagnostics["resolution"] == r
        assert run.solution.receiver is not None
        rec = run.solution.receiver
        assert rec.transfer.shape == (2, 2)
        assert np.all(np.isfinite(rec.transfer))
        assert np.all(np.isfinite(rec.whole_gain)) and np.all(rec.whole_gain >= 0.0)
        assert np.all(np.isfinite(rec.modal_gain)) and np.all(rec.modal_gain >= 0.0)
        # Pump-off linear medium: diagonal transmission in (0, 1.01], off-diagonal ~ 0.
        for idx in (0, 1):
            assert 0.0 < abs(rec.transfer[idx, idx]) <= 1.01
        assert abs(rec.transfer[0, 1]) < 1e-6
        assert abs(rec.transfer[1, 0]) < 1e-6

    # Local and vacuum starts agree on converged pump-off transfer.
    np.testing.assert_allclose(
        run_loc.solution.receiver.transfer,
        run_vac.solution.receiver.transfer,
        atol=1e-6,
    )
    # Path evaluation accounting matches declared counts * calls.
    l_cnt, g_cnt = r_loc.path_counts
    assert run_loc.path_evaluations == (
        l_cnt * (run_loc.local.pump_calls + run_loc.local.weak_calls),
        g_cnt * (run_loc.solution.pump_calls + run_loc.solution.weak_calls),
    )
    assert run_vac.path_evaluations == (
        0,
        g_cnt * (run_vac.solution.pump_calls + run_vac.solution.weak_calls),
    )


def test_independent_importance_validation_and_sobol_refinements():
    mix = AxialVelocityMixture((120.0, -80.0), (5.0, 7.0), vx_slopes=(-0.005, -0.005))

    for kwargs in (
        dict(paths=0),
        dict(paths=-4),
        dict(paths=True),
        dict(seed=-1),
        dict(seed=True),
        dict(paths=31, antithetic=True),
        dict(antithetic=1),
        dict(background_fraction=0.0),
        dict(background_fraction=1.1),
        dict(core_radii_m=()),
        dict(core_radii_m=(-1e-4,)),
        dict(split_axis=-1),
        dict(split_axis=5),
        dict(split_axis=True),
    ):
        params = dict(paths=32)
        params.update(kwargs)
        with pytest.raises(ValueError):
            Importance(**params)  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        Importance(paths=32, axial_velocity_mixture="not-a-mixture")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        replace(BASE_RES, importance="not-importance")  # type: ignore[arg-type]

    q = Importance(
        paths=64,
        seed=2,
        core_radii_m=(1.5e-4, 2.65e-4),
        background_fraction=0.25,
        antithetic=True,
        axial_velocity_mixture=mix,
    )
    r = replace(BASE_RES, importance=q, controls=Controls(steps=6, max_calls=10, mode_order=2))
    assert r.path_counts == (8, 64)

    expected = refinements(BASE_SETUP, r)
    expected_keys = {
        "impact",
        "axial_speed",
        "radial_speed",
        "direction",
        "entry_z",
        "paths",
        "maxwell",
        "scramble_1",
        "scramble_2",
        "scramble_3",
        "longitudinal",
        "transverse",
        "window",
        "time",
        "start",
        "relaxation",
        "radius",
        "modes",
    }
    assert set(expected) == expected_keys
    for old_key in ("entry", "speed", "angle"):
        assert old_key not in expected

    assert expected["maxwell"].importance == replace(q, axial_velocity_mixture=None)
    r_no_mix = replace(r, importance=replace(q, axial_velocity_mixture=None))
    assert "maxwell" not in refinements(BASE_SETUP, r_no_mix)
    r_m1 = replace(r, importance=replace(q, axial_velocity_mixture=AxialVelocityMixture((), (), maxwell_fraction=1.0)))
    assert "maxwell" not in refinements(BASE_SETUP, r_m1)

    for axis_i, key in enumerate(("impact", "axial_speed", "radial_speed", "direction", "entry_z")):
        var = expected[key]
        assert var.path_counts == (8, 128)
        assert var.importance == replace(q, split_axis=axis_i)
        with pytest.raises(ValueError):
            refinements(BASE_SETUP, var)

    assert expected["paths"].importance == replace(q, paths=128)
    for j in (1, 2, 3):
        assert expected[f"scramble_{j}"].importance == replace(q, seed=2 + j)

    base_run = _mk_run(r)
    variants = {k: _mk_run(vr) for k, vr in expected.items()}
    assert assess_refinements(base_run, variants).status == "RESOLVED"
    assert assess_refinements(base_run, variants).usable is True

    for omit_key in ("impact", "axial_speed", "paths", "maxwell", "scramble_3"):
        subset = {k: v for k, v in variants.items() if k != omit_key}
        out = assess_refinements(base_run, subset)
        assert out.status == "REFINEMENT_REQUIRED"
        assert not out.usable
        assert omit_key in out.issues


def test_independent_resonance_proposal_physics_signs_and_guards():
    with pytest.raises(TypeError):
        resonance_proposal("not-a-setup", extra_width_hz=1e7)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        resonance_proposal(BASE_SETUP, extra_width_hz=-1.0)
    with pytest.raises(ValueError):
        resonance_proposal(BASE_SETUP, extra_width_hz=0.0)

    extra_hz = 60e6
    for label in ("Sim", "P"):
        setup = comparison_setup(label, radius_m=0.010)
        mix = resonance_proposal(setup, extra_width_hz=extra_hz, maxwell_fraction=0.5)
        rho = hyperfine.number_density(setup.temperature_k)
        gamma_base = 0.5 * (
            hyperfine.self_broadened_gamma(rho)
            + constants.ground_coherence_dephasing(setup.temperature_k, rho, floor=0.0)
        )
        k_p, k_s, _ = setup.wavevectors_rad_m
        exp_centers = (
            setup.detuning_rad_s / k_p[2],
            (setup.detuning_rad_s + constants.OMEGA_EXCITED_HF) / k_p[2],
            (setup.detuning_rad_s + setup.delta_rad_s) / k_s[2],
            (setup.detuning_rad_s + setup.delta_rad_s + constants.OMEGA_EXCITED_HF) / k_s[2],
        )
        exp_slopes = (0.0, 0.0, -math.tan(setup.probe.angle_rad), -math.tan(setup.probe.angle_rad))
        w_num = gamma_base + 2.0 * math.pi * extra_hz
        exp_widths = (w_num / k_p[2], w_num / k_p[2], w_num / k_s[2], w_num / k_s[2])
        np.testing.assert_allclose(mix.centers_m_s, exp_centers, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(mix.vx_slopes, exp_slopes, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(mix.widths_m_s, exp_widths, rtol=1e-12, atol=1e-12)

    # Pump-off accepts extra_width_hz=0.0 and emits only the two probe F=3 lines.
    s_off = replace(
        comparison_setup("Sim", radius_m=0.010),
        temperature_k=328.15,
        detuning_rad_s=2.0 * math.pi * (-0.600e9),
        delta_rad_s=0.0,
        pump_power_w=0.0,
    )
    mix_off = resonance_proposal(s_off, extra_width_hz=0.0, maxwell_fraction=0.5)
    assert len(mix_off.centers_m_s) == 2
    cell = s_off.cell.sampled(3.0 * s_off.pump.waist_m)
    pset = cylinder_importance_paths(
        cell, s_off.temperature_k, n_paths=1024, background_fraction=0.25, seed=0,
        axial_velocity_mixture=mix_off,
    )
    w = np.array([p.weight for p in pset.paths])
    assert np.all(w > 0.0)
    assert float(np.max(w)) <= (1.0 / (0.25 * 0.5 * 1024)) * (1.0 + 1e-12)
    assert abs(pset.total_weight - 1.0) < 0.01
    for p in pset.paths:
        hit = intersect_cell(cell, p.position_m, p.velocity_m_s)
        assert hit is not None
        assert abs(hit[0]) <= LIMITS.relative_boundary_hit * p.duration_s + 1e-14
        assert abs(hit[1] - p.duration_s) <= LIMITS.relative_boundary_hit * p.duration_s + 1e-14


def test_independent_check_density_grid_modal_and_radius_guard():
    r_grid = replace(BASE_RES, importance=Importance(64, seed=0, background_fraction=0.25))
    r_modal = replace(
        BASE_RES,
        importance=Importance(64, seed=0, background_fraction=0.25),
        controls=Controls(steps=6, max_calls=10, mode_order=2),
    )
    assert not check_density(BASE_SETUP, r_grid).resolved
    assert not check_density(BASE_SETUP, r_modal).resolved

    with pytest.raises(ValueError):
        check_density(BASE_SETUP, replace(r_grid, radius_m=0.01))

    # Independently verify the 2056 pilot preflight: Sim 3w, 64^2, 2 layers, order 2, N=4096.
    pilot_setup = comparison_setup("Sim", radius_m=0.004)
    pilot_res = Resolution(
        half_width_m=0.0027,
        pixels=64,
        layers=2,
        radius_m=3.0 * pilot_setup.pump.waist_m,
        local=(1, 1, 2, 2),
        entry=(1, 2, 1, 2),
        velocity=(2, 1, 2),
        speed_cut=3.0,
        controls=Controls(steps=96, max_calls=25, mode_order=2),
        importance=Importance(4096, seed=0, background_fraction=0.25),
    )
    dc = check_density(pilot_setup, pilot_res)
    assert dc.resolved is True
    assert dc.occupancy_error <= LIMITS.relative_occupancy


def test_real_run_reference_with_importance_and_velocity_mixture():
    s = replace(BASE_SETUP, pump_power_w=0.0, temperature_k=275.0)
    mix = AxialVelocityMixture((100.0,), (10.0,), maxwell_fraction=0.5)
    r = replace(
        BASE_RES,
        start="vacuum",
        importance=Importance(32, seed=0, background_fraction=0.25, axial_velocity_mixture=mix),
    )
    run = run_reference(s, r)
    assert run.solution is not None
    assert run.solution.fixed_point_converged
    assert run.status != "RESOLVED"
    assert run.solution.diagnostics["path_count"] == 32
    assert run.solution.diagnostics["resolution"] == r
    assert run.path_evaluations == (
        0,
        32 * (run.solution.pump_calls + run.solution.weak_calls),
    )
    rec = run.solution.receiver
    assert rec is not None and rec.transfer.shape == (2, 2)
    assert np.all(np.isfinite(rec.transfer))
    assert abs(rec.transfer[0, 1]) < 1e-6
    assert abs(rec.transfer[1, 0]) < 1e-6
    assert not assess_refinements(run, {}).usable


def test_independent_path_evaluations_cached_uncached_and_unconverged():
    n_loc, n_glob = BASE_RES.path_counts

    # 1. Both None -> (0, 0)
    assert Run(BASE_SETUP, BASE_RES, None, None, 0.0, 0.0).path_evaluations == (0, 0)

    # 2. Uncached ("operator_paths" absent) -> n * (pump_calls + weak_calls)
    loc_unc = SimpleNamespace(pump_calls=3, weak_calls=5, diagnostics={})
    glob_unc = SimpleNamespace(pump_calls=4, weak_calls=7, diagnostics={})
    assert Run(BASE_SETUP, BASE_RES, loc_unc, glob_unc, 0.0, 0.0).path_evaluations == (
        n_loc * 8,
        n_glob * 11,
    )

    # 3. Cached ("operator_paths" present) -> optical iterations do not inflate count
    loc_c = SimpleNamespace(pump_calls=3, weak_calls=9, diagnostics={"operator_paths": n_loc})
    glob_c = SimpleNamespace(pump_calls=4, weak_calls=23, diagnostics={"operator_paths": n_glob})
    assert Run(BASE_SETUP, BASE_RES, loc_c, glob_c, 0.0, 0.0).path_evaluations == (
        n_loc * (3 + 1),
        n_glob * (4 + 1),
    )

    # 4. Unconverged pump with cache_operator=True and weak_calls=0
    r_cached = replace(
        BASE_RES,
        controls=Controls(steps=8, max_calls=10, integrator="radau5", mode_order=0, cache_operator=True),
    )
    loc_fail = SimpleNamespace(pump_calls=3, weak_calls=0, diagnostics={})
    glob_fail = SimpleNamespace(pump_calls=4, weak_calls=0, diagnostics={})
    assert Run(BASE_SETUP, r_cached, loc_fail, glob_fail, 0.0, 0.0).path_evaluations == (
        n_loc * 3,
        n_glob * 4,
    )

    # 5. Real lightweight cached operator run on Sim 275 K pump-off
    s_real = replace(BASE_SETUP, pump_power_w=0.0, temperature_k=275.0)
    r_real = replace(
        r_cached,
        start="vacuum",
        importance=Importance(16, seed=0, background_fraction=0.25),
    )
    run = run_reference(s_real, r_real)
    assert run.solution is not None
    assert run.solution.weak_calls > 1
    assert run.solution.diagnostics["operator_paths"] == 16
    assert run.path_evaluations == (0, 16 * (run.solution.pump_calls + 1))
