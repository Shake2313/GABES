"""
Physics and readout checks for the Rydberg-EIT electrometry scheme.

The UI includes static spectra and conditional finite-IF sensitivity. Published
values are metadata; agreement with Gold power curves is audited separately.
"""
from unittest.mock import patch

import numpy as np
import pytest
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


from gabes import constants, doppler, schemes  # noqa: E402
from gabes.schemes import rydberg as rydberg_scheme  # noqa: E402
from gabes.schemes.rydberg import MHZ, RydbergEITScheme  # noqa: E402


def _metric_value(view, label):
    for metric in view["metrics"]:
        if metric["label"] == label:
            return float(metric["value"].split()[0])
    raise AssertionError(f"missing metric {label!r}: {view['metrics']}")


def test_reference_defaults_match_rydberg_eit_paper():
    sc = schemes.get("rydberg_eit")
    sets = sc.recommended_defaults(sc.defaults())
    ref = sets["AT electrometry"]
    assert ref["probe_power_uw"] == 6.0
    assert ref["coupling_power_mw"] == 30.0
    assert ref["beam_diameter_mm"] == 0.15
    assert ref["cell_mm"] == 50.0
    assert ref["coupling_rabi_mhz"] == 3.0
    assert ref["lo_rabi_mhz"] == 3.7
    assert ref["mw_frequency_ghz"] == 37.0
    assert ref["if_khz"] == 40.0


def test_extra_views_declare_live_readout_dependencies():
    probe_sweep, temperature_sweep = RydbergEITScheme().extra_views()
    assert probe_sweep.param_keys == (
        "cell_mm", "effective_opacity_participation",
        "effective_opacity_relative_uncertainty",
    )
    assert temperature_sweep.param_keys == (
        "cell_mm", "if_khz", "rf_transition_dipole_ea0",
        "rf_angular_factor", "rf_field_convention",
        "detector_quantum_efficiency", "detector_path_efficiency",
        "detector_reference_power_ratio",
        "detector_electronic_noise_pa_sqrt_hz",
        "detector_rin_per_sqrt_hz", "detector_rin_correlation",
        "atom_participation_fraction", "beam_overlap_efficiency",
        "effective_opacity_participation", "effective_opacity_relative_uncertainty",
    )


def test_default_eit_linewidth_is_finite():
    # A finite model feature is not a Gold data fit: Fig. 2(a)'s probe power
    # is unspecified, and Fig. 2(b) reports ~3 MHz rather than 1.6 at 6 uW.
    sc = schemes.get("rydberg_eit")
    params = sc.recommended_defaults(sc.defaults())["EIT"]
    view = sc.observables(sc.compute(params), params)
    linewidth = _metric_value(view, "EIT linewidth")
    plt.close(view["figure"])
    assert np.isfinite(linewidth) and linewidth > 0


def test_microwave_at_splitting_tracks_lo_rabi():
    sc = schemes.get("rydberg_eit")
    base = sc.recommended_defaults(sc.defaults())["AT electrometry"]
    splits = []
    for lo in (3.7, 6.0):
        params = dict(base, lo_rabi_mhz=lo)
        view = sc.observables(sc.compute(params), params)
        split = _metric_value(view, "RF AT splitting")
        plt.close(view["figure"])
        # Optical peak pulling depends on the dephasing model. Its fractional
        # size is not a universal AT-field calibration constant.
        assert split == pytest.approx(lo, rel=.2)
        splits.append(split)
    assert splits[1] > splits[0]


def test_absolute_sensitivity_is_computed_without_reference_injection():
    sc = schemes.get("rydberg_eit")
    assert isinstance(sc, RydbergEITScheme)
    assert sc.REFERENCE_SENSITIVITY_NV_CM_SQRT_HZ == 12.5
    assert sc.REFERENCE_PSN_LIMIT_NV_CM_SQRT_HZ == 11.2
    params = sc.recommended_defaults(sc.defaults())["AT electrometry"]
    view = sc.observables(sc.compute(params), params)
    by_label = {metric["label"]: metric for metric in view["metrics"]}
    tables = " ".join(table["markdown"].lower() for table in view["tables"])
    plt.close(view["figure"])
    total = float(by_label["Total sensitivity"]["value"].split()[0])
    psn = float(by_label["PSN-limited sensitivity"]["value"].split()[0])
    assert total >= psn > 0.0
    # The public result comes from the declared dipole/detector chain.  It is not
    # forced to either experimental reference constant.
    assert abs(total - sc.REFERENCE_SENSITIVITY_NV_CM_SQRT_HZ) > 0.1
    assert abs(psn - sc.REFERENCE_PSN_LIMIT_NV_CM_SQRT_HZ) > 0.1
    assert "12.5" not in tables and "11.2" not in tables


def test_if_proxy_metric_and_temperature_dephasing_are_opt_in():
    sc = schemes.get("rydberg_eit")
    params = sc.recommended_defaults(sc.defaults())["EIT"]
    view = sc.observables(sc.compute(params), params)
    labels = {metric["label"] for metric in view["metrics"]}
    plt.close(view["figure"])
    assert "IF discriminator" in labels
    assert "IF optimum detuning" in labels

    warm = dict(params, temp_c=60.0)
    assert sc.compute(warm)["temperature_dephasing_mhz"] == 0.0
    broadened = sc.compute(dict(warm, temp_dephasing_mhz_per_c=0.01))
    assert abs(broadened["temperature_dephasing_mhz"] - 0.40) < 1e-12


def test_at_heroes_prioritize_total_and_psn_sensitivity():
    sc = schemes.get("rydberg_eit")
    params = sc.recommended_defaults(sc.defaults())["AT electrometry"]
    view = sc.headless_observables(sc.compute(params), params)
    heroes = [m for m in view["metrics"] if m.get("tier") == "hero"]
    assert [m["label"] for m in heroes] == [
        "Total sensitivity", "PSN-limited sensitivity"]


def test_detuned_at_promotes_informative_center_shift():
    sc = schemes.get("rydberg_eit")
    params = sc.recommended_defaults(sc.defaults())["AT electrometry"]
    params["mw_detuning_mhz"] = .5
    view = sc.headless_observables(sc.compute(params), params)
    heroes = [m for m in view["metrics"] if m.get("tier") == "hero"]
    assert [m["label"] for m in heroes] == [
        "Total sensitivity", "AT center shift"]


def test_large_rf_detuning_prioritizes_unresolved_status_over_peak_centroid():
    sc = schemes.get("rydberg_eit")
    params = dict(sc._defaults("AT electrometry"), mw_detuning_mhz=4.0)
    view = sc.headless_observables(sc.compute(params), params)
    heroes = [m for m in view["metrics"] if m.get("tier") == "hero"]
    assert [m["label"] for m in heroes] == ["Total sensitivity", "AT status"]
    assert heroes[1]["value"] == "doublet unresolved"


def test_weak_lo_reports_unresolved_at_status():
    sc = schemes.get("rydberg_eit")
    params = sc.recommended_defaults(sc.defaults())["AT electrometry"]
    params["lo_rabi_mhz"] = 0.1
    view = sc.headless_observables(sc.compute(params), params)
    heroes = [m for m in view["metrics"] if m.get("tier") == "hero"]
    assert [m["label"] for m in heroes] == ["Total sensitivity", "AT status"]
    assert heroes[1].get("kind") == "status"


def test_unresolved_eit_width_uses_status_hero():
    sc = schemes.get("rydberg_eit")
    params = sc.recommended_defaults(sc.defaults())["EIT"]
    raw = sc.compute(params)
    raw["chi_bar"] = np.zeros_like(raw["chi_bar"])
    view = sc.headless_observables(raw, params)
    heroes = [m for m in view["metrics"] if m.get("tier") == "hero"]
    assert [m["label"] for m in heroes] == [
        "Transmission at resonance", "EIT status"]
    assert heroes[1].get("kind") == "status"
    assert all("nan" not in str(m["value"]).lower() for m in heroes)


def test_coupling_power_and_waist_drive_rabi():
    """481 nm coupling power/waist set Ω_c via √(P/d²), anchored at reference."""
    sc = schemes.get("rydberg_eit")
    base = sc.recommended_defaults(sc.defaults())["AT electrometry"]
    # Reference operating point reproduces the fitted anchor exactly.
    assert abs(sc.compute(base)["coupling_rabi_mhz"] - 3.0) < 1e-9
    # Doubling power scales Ω_c by √2 (intensity ∝ power at fixed waist).
    hi_p = dict(base, coupling_power_mw=2 * base["coupling_power_mw"])
    assert abs(sc.compute(hi_p)["coupling_rabi_mhz"] - 3.0 * 2 ** 0.5) < 1e-6
    # Doubling the beam diameter halves Ω_c (intensity ∝ 1/d²).
    wide = dict(base, beam_diameter_mm=2 * base["beam_diameter_mm"])
    assert abs(sc.compute(wide)["coupling_rabi_mhz"] - 1.5) < 1e-6


def test_at_center_shift_tracks_microwave_detuning():
    """A resolved optical doublet has an antisymmetric centroid shift.

    A large-detuning single bright peak is not the dressed-eigenvalue midpoint.
    """
    sc = schemes.get("rydberg_eit")
    base = sc.recommended_defaults(sc.defaults())["AT electrometry"]

    on_res = sc.observables(sc.compute(base), base)
    center0 = _metric_value(on_res, "AT center shift")
    plt.close(on_res["figure"])
    assert abs(center0) < 0.1

    pos = dict(base, mw_detuning_mhz=.5)
    vp = sc.observables(sc.compute(pos), pos)
    assert vp["rydberg_readout"]["at_validity"]["status"] == "resolved"
    cp = _metric_value(vp, "AT center shift")
    plt.close(vp["figure"])
    neg = dict(base, mw_detuning_mhz=-.5)
    vn = sc.observables(sc.compute(neg), neg)
    assert vn["rydberg_readout"]["at_validity"]["status"] == "resolved"
    cn = _metric_value(vn, "AT center shift")
    plt.close(vn["figure"])
    # In this resolved regime positive detuning shifts the centroid negative.
    assert cp < -0.1 and cn > 0.1
    assert abs(cp + cn) < 1e-6      # antisymmetric in detuning


def test_doppler_on_broadens_eit_linewidth():
    """Residual two-photon Doppler (per-level k) washes out the narrow EIT
    feature, so Doppler-on is broader than the suppressed static model."""
    sc = schemes.get("rydberg_eit")
    eit = sc.recommended_defaults(sc.defaults())["EIT"]
    off = dict(eit, doppler="off")
    on = dict(eit, doppler="on")
    w_off = _metric_value(sc.observables(sc.compute(off), off), "EIT linewidth")
    w_on = _metric_value(sc.observables(sc.compute(on), on), "EIT linewidth")
    plt.close("all")
    assert w_on > w_off


def test_per_level_doppler_ratio_is_backward_compatible():
    """A doppler_ratios entry of 1.0 reproduces the plain doppler_levels S_v, so
    existing schemes are unchanged; the Rydberg ladder carries a residual ratio."""
    import numpy as np
    from gabes import atoms
    plain = atoms.AtomModel(
        name="t", n_levels=2, labels=("g", "e"), ground=(0,), excited=(1,),
        decay=((1, 0, 1.0),), dephasing=(), doppler_levels=(1,))
    explicit = atoms.AtomModel(
        name="t", n_levels=2, labels=("g", "e"), ground=(0,), excited=(1,),
        decay=((1, 0, 1.0),), dephasing=(), doppler_levels=(1,),
        doppler_ratios=((1, 1.0),))
    assert np.allclose(plain.S_v, explicit.S_v)

    ryd = RydbergEITScheme()._atom(1.0e6, 1.0e6)
    assert not np.allclose(ryd.S_v, 0.0)   # residual two-photon Doppler is carried


# --- Ju et al. (arXiv:2606.04354) Fig. 2 matching ---

def test_default_view_is_eit_fig2a():
    """The scheme opens on the EIT regime so the landing figure is Fig. 2(a)."""
    sc = schemes.get("rydberg_eit")
    view_spec = next(s for s in sc.param_schema() if s.name == "view")
    assert view_spec.default == "EIT"


def test_model_eit_compensation_pair():
    """Inhomogeneous broadening lowers and broadens the model EIT peak.

    Absolute Fig. 2(a) widths are not assigned to an unreported probe power.
    Actual power-resolved data comparisons live in the Gold validation report.
    """
    sc = schemes.get("rydberg_eit")
    eit = sc.recommended_defaults(sc.defaults())["EIT"]
    raw = sc.compute(eit)
    x, T_c, _ = sc._transmission(raw["chi_bar"], raw, eit)
    _, T_u, _ = sc._transmission(raw["chi_bar_uncomp"], raw, eit)
    w_c, _ = sc._eit_features(x, T_c)
    w_u, _ = sc._eit_features(x, T_u)
    assert np.isfinite(w_c) and w_c > 0
    assert np.isfinite(w_u) and w_u > 0
    assert w_u > w_c                       # compensation narrows the line
    ic = int(np.argmin(np.abs(x)))
    assert T_c[ic] > T_u[ic]               # and raises the transparency peak


def test_probe_power_broadens_eit():
    """Fig. 2(b): raising the probe power power-broadens the EIT linewidth."""
    sc = schemes.get("rydberg_eit")
    eit = sc.recommended_defaults(sc.defaults())["EIT"]
    widths = []
    for p_uw in (1.0, 6.0, 10.0):
        p = dict(eit, probe_power_uw=p_uw)
        raw = sc.compute(p)
        x, T, _ = sc._transmission(raw["chi_bar"], raw, p)
        widths.append(sc._eit_features(x, T)[0])
    assert widths[0] < widths[1] < widths[2]


def test_fig2b_extra_view_runs():
    """The Fig. 2(b) probe-power panel computes a picklable sweep and renders a
    two-panel figure with monotonically rising peak amplitude."""
    import matplotlib
    matplotlib.use("Agg")
    sc = schemes.get("rydberg_eit")
    eit = sc.recommended_defaults(sc.defaults())["EIT"]
    ev = sc.extra_views()[0]
    s = ev.compute(eit)
    assert len(s["powers"]) > 4
    assert all(b >= a - 1e-9 for a, b in zip(s["comp"]["amp"], s["comp"]["amp"][1:]))
    fig = ev.render(s)
    assert len(fig.axes) == 2
    plt.close(fig)


def test_at_field_conversion_and_peak_rms_conventions_are_explicit():
    sc = schemes.get("rydberg_eit")
    params = sc.recommended_defaults(sc.defaults())["AT electrometry"]
    view = sc.headless_observables(sc.compute(params), params)
    split_mhz = _metric_value(view, "RF AT splitting")
    field_mvm = _metric_value(view, "RF field from fitted Ω_RF")
    split_estimate_mvm = _metric_value(view, "AT split field estimate")
    coupling = sc._rf_coupling(params)
    expected_mvm = coupling.field_from_cyclic_rabi_hz(
        params["lo_rabi_mhz"] * 1e6) * 1e3
    assert np.isclose(field_mvm, expected_mvm, rtol=5e-3)
    assert np.isclose(
        split_estimate_mvm,
        coupling.field_from_at_splitting_hz(split_mhz * 1e6) * 1e3,
        rtol=5e-3,
    )

    peak = dict(params, rf_field_convention="Peak")
    peak_view = sc.headless_observables(sc.compute(peak), peak)
    peak_field_mvm = _metric_value(peak_view, "RF field from fitted Ω_RF")
    assert np.isclose(peak_field_mvm / field_mvm, np.sqrt(2.0), rtol=5e-3)

    detuned = dict(params, mw_detuning_mhz=4.0)
    detuned_view = sc.headless_observables(sc.compute(detuned), detuned)
    detuned_field_mvm = _metric_value(detuned_view, "RF field from fitted Ω_RF")
    assert np.isclose(detuned_field_mvm, field_mvm, rtol=5e-3)


def test_superhet_low_if_matches_static_lo_derivative():
    sc = schemes.get("rydberg_eit")
    params = sc.recommended_defaults(sc.defaults())["AT electrometry"]
    params["if_khz"] = 0.001
    raw = sc.compute(params)
    x, transmission, _ = sc._transmission(raw["chi_bar"], raw, params)
    result = sc._superheterodyne_readout(raw, params, x, transmission)
    detuning = result["optimum_detuning_mhz"]
    response_index = int(np.argmin(np.abs(
        result["response_detuning_mhz"] - detuning)))
    dynamic = result["transmission_phasor_per_angular_rabi"][response_index]

    epsilon_mhz = 1e-4
    static_values = []
    for sign in (-1.0, 1.0):
        shifted = dict(
            params,
            lo_rabi_mhz=params["lo_rabi_mhz"] + sign * epsilon_mhz,
        )
        shifted_raw = sc.compute(shifted)
        shifted_x, shifted_t, _ = sc._transmission(
            shifted_raw["chi_bar"], shifted_raw, shifted)
        static_values.append(float(np.interp(detuning, shifted_x, shifted_t)))
    static_derivative = (
        (static_values[1] - static_values[0])
        / (2.0 * epsilon_mhz * MHZ)
    )
    assert np.isclose(dynamic.real, static_derivative, rtol=3e-3)
    assert abs(dynamic.imag) < abs(dynamic.real) * 1e-3


def test_electronics_noise_raises_total_but_not_psn_sensitivity():
    sc = schemes.get("rydberg_eit")
    params = sc.recommended_defaults(sc.defaults())["AT electrometry"]
    base = sc._readout(sc.compute(params), params)["superhet"]["sensitivity"]
    noisy = dict(params, detector_electronic_noise_pa_sqrt_hz=5.0)
    with_electronics = sc._readout(
        sc.compute(noisy), noisy)["superhet"]["sensitivity"]
    assert np.isclose(
        with_electronics.psn_field_asd_v_m_per_sqrt_hz,
        base.psn_field_asd_v_m_per_sqrt_hz,
    )
    assert (with_electronics.total_field_asd_v_m_per_sqrt_hz
            > base.total_field_asd_v_m_per_sqrt_hz)


def test_detector_change_reuses_finite_if_atomic_phasors():
    sc = RydbergEITScheme()
    params = sc.recommended_defaults(sc.defaults())["AT electrometry"]
    raw = sc.compute(params)
    x, transmission, _ = sc._transmission(raw["chi_bar"], raw, params)
    solver = rydberg_scheme.electrometry.weak_signal_response_from_liouvillian

    with patch.object(
            rydberg_scheme.electrometry,
            "weak_signal_response_from_liouvillian",
            wraps=solver) as response_solve:
        base = sc._superheterodyne_readout(raw, params, x, transmission)
        noisy = sc._superheterodyne_readout(
            raw, dict(params, detector_electronic_noise_pa_sqrt_hz=5.0),
            x, transmission)

    assert response_solve.call_count == 1
    assert noisy["sensitivity"].total_field_asd_v_m_per_sqrt_hz > (
        base["sensitivity"].total_field_asd_v_m_per_sqrt_hz)


def test_doppler_cache_reuses_global_samples_and_tracks_refinement_points():
    sc = RydbergEITScheme()
    scan = np.linspace(-2.0, 2.0, 5)
    raw = dict(
        probe_rabi_mhz=1.0, coupling_rabi_mhz=2.0, lo_rabi_mhz=3.0,
        rydberg_dephasing_mhz=0.1, temperature_dephasing_mhz=0.2,
        density_dephasing_mhz=0.3, transit_mhz=0.4,
        rf_dephasing_mhz=0.5, scan=scan, T=320.0, k_vec=1.0,
    )
    params = dict(doppler="on", if_khz=40.0, mw_detuning_mhz=0.0,
                  cell_mm=50.0)

    def response(raw, params, x, transmission, static_indices=None):
        return (static_indices, np.ones(static_indices.size, dtype=complex), "test")

    first = np.array([0.0, 0.0, 1.0, 1.0, 1.0])
    second = np.array([0.0, 0.0, 0.0, 1.0, 1.0])
    with patch.object(sc, "_superheterodyne_atomic_phasors",
                      side_effect=response) as solve:
        first_result = sc._cached_superheterodyne_atomic_phasors(
            raw, params, scan, first)
        second_result = sc._cached_superheterodyne_atomic_phasors(
            raw, params, scan, second)
        local = sc._cached_superheterodyne_atomic_phasors(
            raw, params, scan, second, static_indices=np.array([1, 2]))

    assert solve.call_count == 2
    assert first_result is second_result
    np.testing.assert_array_equal(first_result[0], [0, 4])
    np.testing.assert_array_equal(local[0], [1, 2])


def test_static_slope_keeps_both_mirror_points_of_a_symmetric_line():
    x = np.linspace(-5.0, 5.0, 201)
    line = np.exp(-x ** 2)
    indices = RydbergEITScheme._static_slope_indices(x, line)
    assert indices.size == 2
    assert indices.sum() == x.size - 1
    noisy = line * (1.0 + 1e-9 * np.sin(37.0 * x))
    np.testing.assert_array_equal(RydbergEITScheme._static_slope_indices(x, noisy), indices)


def test_static_slope_has_one_point_without_a_tie():
    x = np.linspace(-5.0, 5.0, 201)
    skewed = np.exp(-x ** 2) * (1.0 + 0.05 * x)
    assert RydbergEITScheme._static_slope_indices(x, skewed).size == 1
    assert RydbergEITScheme._static_slope_indices(x, np.ones(x.size)).size == 1


@pytest.mark.parametrize("fixed, expected_detuning, expected_asd", [
    (0.0, 0.0, 1806.0),
    (40.0, -24.67, 1817.0),
])
def test_doppler_superhet_refines_a_global_noise_minimum(fixed, expected_detuning, expected_asd):
    sc = RydbergEITScheme()
    params = dict(sc.recommended_defaults(sc.defaults())["AT electrometry"], doppler="on",
                  coupling_detuning_mhz=fixed)
    raw = sc.compute(params)
    superhet = sc._readout(raw, params)["superhet"]
    detunings = superhet["response_detuning_mhz"]
    assert 101 < detunings.size < raw["scan"].size
    np.testing.assert_array_equal(detunings[[0, -1]], raw["scan"][[0, -1]] / MHZ)
    assert superhet["optimum_detuning_mhz"] == detunings[
        int(np.argmin(superhet["total_field_asd_v_m_per_sqrt_hz"]))]
    assert superhet["optimum_detuning_mhz"] == pytest.approx(expected_detuning, abs=0.03)
    assert superhet["sensitivity"].total_field_asd_nv_cm_per_sqrt_hz == pytest.approx(
        expected_asd, rel=2e-3)
    assert superhet["validity"]["status"] == "resolved"


def test_doppler_superhet_flags_a_minimum_at_the_scan_edge(monkeypatch):
    sc = RydbergEITScheme()
    params = dict(sc._defaults("AT electrometry"), doppler="on", coupling_detuning_mhz=40.0)
    monkeypatch.setattr(sc, "_scan", lambda _: np.linspace(-51.1, -28.9, 801) * MHZ)
    raw = sc.compute(params)
    finite_if = sc._readout(raw, params)["rydberg_readout"]["finite_if"]
    assert finite_if["status"] == "PROVISIONAL_SCAN_EDGE_LIMITED"
    assert finite_if["validity"]["status"] == "scan-edge-limited"


def test_doppler_finite_if_phasor_is_converged_in_velocity(monkeypatch):
    sc = RydbergEITScheme()
    params = dict(sc.recommended_defaults(sc.defaults())["AT electrometry"], doppler="on")
    raw = sc.compute(params)
    x, transmission, _ = sc._transmission(raw["chi_bar"], raw, params)
    indices = np.array([200, 400, 600])
    _, phasors, _ = sc._superheterodyne_atomic_phasors(raw, params, x, transmission, indices)
    grid = doppler.maxwell_strip_grid

    def finer(T, mass, k_vec, strip, error, cutoff_sigma):
        return grid(T, mass, k_vec, strip, error=1e-11, cutoff_sigma=8.0)

    monkeypatch.setattr(doppler, "maxwell_strip_grid", finer)
    _, refined, _ = sc._superheterodyne_atomic_phasors(raw, params, x, transmission, indices)
    np.testing.assert_allclose(phasors, refined, rtol=1e-5, atol=0.0)


def test_if_optimum_of_a_symmetric_line_does_not_depend_on_rounding():
    sc = RydbergEITScheme()
    params = dict(sc.recommended_defaults(sc.defaults())["AT electrometry"], doppler="on")
    raw = sc.compute(params)
    readout = sc._readout(raw, params)
    jitter = 1.0 + 1e-10 * np.sin(np.arange(raw["chi_bar"].size))
    jittered = sc._readout(dict(raw, chi_bar=raw["chi_bar"] * jitter), params)
    assert (jittered["rydberg_readout"]["if_optimum_detuning_mhz"]
            == readout["rydberg_readout"]["if_optimum_detuning_mhz"] < 0.0)
    assert (jittered["superhet"]["optimum_detuning_mhz"]
            == readout["superhet"]["optimum_detuning_mhz"])


def test_atomic_phasor_cache_retains_sweep_points_and_ignores_cell_length():
    sc = RydbergEITScheme()
    scan = np.linspace(-2.0, 2.0, 5)
    raw = dict(
        probe_rabi_mhz=1.0, coupling_rabi_mhz=2.0, lo_rabi_mhz=3.0,
        rydberg_dephasing_mhz=0.1, temperature_dephasing_mhz=0.2,
        density_dephasing_mhz=0.3, transit_mhz=0.4,
        rf_dephasing_mhz=0.5, scan=scan, T=320.0, k_vec=1.0,
    )
    params = dict(doppler="on", if_khz=40.0, mw_detuning_mhz=0.0,
                  cell_mm=50.0)
    transmission = np.array([0.0, 0.0, 1.0, 1.0, 1.0])

    with patch.object(
            sc, "_superheterodyne_atomic_phasors",
            return_value=(np.array([2]), np.array([1.0 + 0.0j]), "test")) as solve:
        sc._cached_superheterodyne_atomic_phasors(
            raw, params, scan, transmission)
        sc._cached_superheterodyne_atomic_phasors(
            dict(raw, T=330.0), params, scan, transmission)
        sc._cached_superheterodyne_atomic_phasors(
            raw, dict(params, cell_mm=75.0), scan, transmission)

    assert solve.call_count == 2


def test_microwave_frequency_is_live_metadata():
    sc = RydbergEITScheme()
    params = sc.recommended_defaults(sc.defaults())["EIT"]
    raw = sc.compute(params)
    view = sc.headless_observables(
        raw, dict(params, mw_frequency_ghz=42.5))
    assert any("42.5 GHz" in table["markdown"] for table in view["tables"])


def test_superhet_optimizes_noise_equivalent_field_not_only_response():
    sc = schemes.get("rydberg_eit")
    params = sc.recommended_defaults(sc.defaults())["AT electrometry"]
    raw = sc.compute(params)
    result = sc._readout(raw, params)["superhet"]
    finite = np.asarray(result["total_field_asd_v_m_per_sqrt_hz"], dtype=float)
    local_best = int(np.argmin(finite))
    assert np.isclose(
        result["sensitivity"].total_field_asd_v_m_per_sqrt_hz,
        finite[local_best],
    )
    axis = result["response_detuning_mhz"]
    assert abs(result["optimum_detuning_mhz"] - axis[local_best]) <= 0.5 * (axis[1] - axis[0])
    assert result["optimum_detuning_mhz"] != axis[local_best]
    assert result["validity"]["numerical_convergence"] == "converged"


def test_rydberg_validity_reports_sample_support_and_uncalibrated_visibility():
    scheme = RydbergEITScheme()
    params = scheme.recommended_defaults(scheme.defaults())["EIT"]
    for values in (params, dict(params, temp_c=160.0)):
        raw = scheme.compute(values)
        readout = scheme.headless_observables(raw, values)["rydberg_readout"]
        eit = readout["eit_validity"]
        assert eit["contrast"] >= 0.0
        assert eit["refinement_sample_counts"] == [201, 401, 801]
        assert readout["transmitted_probe_power_w"] == pytest.approx(
            values["probe_power_uw"] * 1e-6 * readout["resonance_transmission"])
        assert readout["experimental_visibility"] == "NOT_ASSESSED"
    assert readout["rf_dipole_provenance"]["spherical_polarization_q"] == 1
    assert readout["rf_dipole_provenance"]["source"].startswith("ARC 3.10.2")


def test_readout_half_height_detects_edge_limited_and_undersampled_features():
    scheme = RydbergEITScheme()
    for x, width, center, status in (
            (np.linspace(-3.0, 3.0, 121), 0.04, 0.0, "resolution-limited"),
            (np.linspace(-3.0, 3.0, 121), 0.4, 2.5, "scan-edge-limited")):
        transmission = 0.1 + np.exp(-((x - center) / width)**2)
        support = scheme._feature_support(x, transmission, np.argmax(transmission), 1.0)
        assert support["status"] == status
        assert support["fwhm_mhz"] > 0.0


def test_finite_if_reference_stays_at_declared_balance_detuning(monkeypatch):
    from gabes.schemes import rydberg
    scheme = RydbergEITScheme()
    params = scheme.recommended_defaults(scheme.defaults())["AT electrometry"]
    params = dict(params, coupling_detuning_mhz=2.0, detector_reference_power_ratio=1.25)
    raw = scheme.compute(params)
    detector_reference_powers = []
    original = rydberg.detection.balanced_current_noise_asd

    def record_reference(signal, reference, *args, **kwargs):
        detector_reference_powers.append(reference)
        return original(signal, reference, *args, **kwargs)

    monkeypatch.setattr(rydberg.detection, "balanced_current_noise_asd", record_reference)
    x, transmission, _ = scheme._transmission(raw["chi_bar"], raw, params)
    finite_if = scheme._superheterodyne_readout(raw, params, x, transmission)
    assert finite_if["reference_balance_detuning_mhz"] == -2.0
    assert len(detector_reference_powers) >= 2
    assert len(set(detector_reference_powers)) == 1
    assert finite_if["reference_detector_power_w"] == pytest.approx(
        1.25 * params["detector_path_efficiency"] * raw["probe_power_uw"] * 1e-6
        * np.interp(-2.0, x, transmission))


@pytest.mark.parametrize("mode,options", [
    ("AT electrometry", {}),
    ("AT electrometry", {"mw_detuning_mhz": 1.25, "if_khz": 3.0}),
    ("AT electrometry", {"temp_c": 75.0, "coupling_detuning_mhz": -16.0}),
    ("AT electrometry", {"scan_axis": "Coupling detuning", "probe_detuning_mhz": 13.0}),
])
def test_finite_if_affine_matrix_and_phasor_match_direct(mode, options):
    from gabes.schemes import rydberg
    scheme = RydbergEITScheme()
    p = dict(scheme._defaults(mode), **options)
    raw = scheme.compute(p)
    g = sum(raw[key] for key in ("rydberg_dephasing_mhz", "temperature_dephasing_mhz",
                                "density_dephasing_mhz", "transit_mhz")) * rydberg.MHZ
    atom = scheme._atom(g, raw["rf_dephasing_mhz"] * rydberg.MHZ)
    scan = raw["scan"]
    direct = np.asarray([rydberg.core.build_liouvillian(
        scheme._hamiltonian_at_scan_detuning(raw, p, value), atom) for value in scan])
    affine = scheme._finite_if_liouvillians(atom, raw, p, scan)
    np.testing.assert_array_equal(affine, direct)
    operator = scheme._absorption_quadrature_operator()
    omega = p["if_khz"] * 1e3 * 2.0 * np.pi
    expected = rydberg.electrometry.weak_signal_response_from_liouvillian(
        direct, 4, omega, signal_transition=(2, 3)).real_observable_phasor_per_angular_rabi(operator)
    x, transmission, _ = scheme._transmission(raw["chi_bar"], raw, p)
    _, phasors, _ = scheme._superheterodyne_atomic_phasors(raw, p, x, transmission)
    np.testing.assert_array_equal(phasors, expected)


@pytest.mark.parametrize("ratio,corr", [(0.0, 1.0), (1.25, 0.83), (0.85, -0.25)])
def test_finite_if_vector_noise_matches_scalar_detector(ratio, corr):
    from gabes.schemes import rydberg
    scheme = RydbergEITScheme()
    p = dict(scheme._defaults("AT electrometry"), detector_reference_power_ratio=ratio,
             detector_rin_correlation=corr, detector_rin_per_sqrt_hz=2e-7,
             detector_electronic_noise_pa_sqrt_hz=0.17)
    raw = scheme.compute(p)
    x, transmission, _ = scheme._transmission(raw["chi_bar"], raw, p)
    result = scheme._superheterodyne_readout(raw, p, x, transmission)
    convert = result["detector_responsivity_a_per_w"]
    ref = (rydberg.electrometry.PhotodiodeChannel(
        result["reference_detector_power_w"], convert) if ratio else None)
    expected = []
    for index, phasor in enumerate(result["current_phasors_a_per_v_m"]):
        if not abs(phasor) > 0:
            expected.append([np.inf, np.inf, np.inf])
            continue
        signal_power = raw["probe_power_uw"] * 1e-6 * p["detector_path_efficiency"] * transmission[index]
        detector = rydberg.electrometry.BalancedDetector(
            rydberg.electrometry.PhotodiodeChannel(signal_power, convert), ref,
            result["reference_balance_weight"], p["detector_electronic_noise_pa_sqrt_hz"] * 1e-12,
            p["detector_rin_per_sqrt_hz"], corr)
        budget = rydberg.electrometry.balanced_detector_noise(detector)
        sensitivity = rydberg.electrometry.electrometry_sensitivity(budget, float(abs(phasor)))
        expected.append([sensitivity.psn_field_asd_v_m_per_sqrt_hz,
                         sensitivity.technical_field_asd_v_m_per_sqrt_hz,
                         sensitivity.total_field_asd_v_m_per_sqrt_hz])
    actual = np.column_stack([
        result[f"{kind}_field_asd_v_m_per_sqrt_hz"] for kind in ("psn", "technical", "total")])
    np.testing.assert_array_equal(actual, expected)


def test_separated_temperature_uses_effective_motion_and_cold_spot_pressure():
    sc = schemes.get("rydberg_eit")
    params = sc.recommended_defaults(sc.defaults())["AT electrometry"]
    separated = dict(
        params,
        temperature_model="Separated",
        heater_setpoint_c=50.0,
        effective_temp_c=44.0,
        cold_spot_temp_c=42.0,
    )
    raw = sc.compute(separated)
    cold_density = sc._temperature_state(separated).saturated_cold_spot_density_m3()
    expected_density = cold_density * (42.0 + 273.15) / (44.0 + 273.15)
    assert raw["heater_setpoint_c"] == 50.0
    assert raw["effective_temp_c"] == 44.0
    assert raw["cold_spot_temp_c"] == 42.0
    assert np.isclose(raw["N"], expected_density)
    # Heater metadata alone must not change the atomic solve.
    other_setpoint = sc.compute(dict(separated, heater_setpoint_c=70.0))
    assert np.array_equal(other_setpoint["chi_bar"], raw["chi_bar"])


def test_density_dephasing_and_effective_atom_number_are_exposed():
    sc = schemes.get("rydberg_eit")
    params = sc.recommended_defaults(sc.defaults())["AT electrometry"]
    warm = dict(
        params, temp_c=50.0,
        density_dephasing_mhz_per_1e16_m3=0.02,
        atom_participation_fraction=0.5,
        beam_overlap_efficiency=0.8,
    )
    raw = sc.compute(warm)
    readout = sc._readout(raw, warm)
    assert raw["density_dephasing_mhz"] > 0.0
    full = sc._effective_atom_number(
        raw, dict(warm, atom_participation_fraction=1.0,
                  beam_overlap_efficiency=1.0))
    assert np.isclose(readout["effective_atoms"].atoms, full.atoms * 0.4)


def test_scheme_sam_calibration_reports_uncertainty_and_far_field_warning():
    sc = schemes.get("rydberg_eit")
    params = sc.recommended_defaults(sc.defaults())["AT electrometry"]
    params.update({
        "sam_enabled": "On",
        "sam_source_power_dbm": -40.0,
        "sam_antenna_gain_dbi": 10.0,
        "sam_distance_m": 0.10,
        "sam_source_power_std_db": 0.2,
        "sam_distance_std_m": 0.002,
        "sam_antenna_max_dimension_m": 0.10,
    })
    readout = sc._readout(sc.compute(params), params)
    calibration = readout["sam"]
    assert calibration.field_v_m > 0.0
    assert calibration.standard_uncertainty_v_m > 0.0
    assert calibration.far_field_ratio < 1.0
    assert calibration.warning
    labels = {metric["label"] for metric in readout["metrics"]}
    assert "SAM RF field" in labels
    assert "Fitted-RF/SAM field ratio" in labels


def test_cell_heating_extra_view_reports_absolute_sensitivity():
    sc = schemes.get("rydberg_eit")
    params = sc.recommended_defaults(sc.defaults())["AT electrometry"]
    event = sc.extra_views()[1]
    sweep = event.compute(params)
    assert len(sweep["temperatures_c"]) == 10
    assert len(sweep["total_sensitivity_nv_cm_sqrt_hz"]) == 10
    assert np.all(np.isfinite(sweep["total_sensitivity_nv_cm_sqrt_hz"]))
    assert sweep["best_total_sensitivity_nv_cm_sqrt_hz"] == min(
        sweep["total_sensitivity_nv_cm_sqrt_hz"])
    figure = event.render(sweep)
    assert len(figure.axes) >= 4
    plt.close(figure)


def test_temperature_sweep_does_not_choose_or_plot_a_scan_edge(monkeypatch):
    scheme = RydbergEITScheme()
    params = dict(scheme._defaults("AT electrometry"), effective_opacity_relative_uncertainty=0.0)
    original = scheme._readout

    def mark_edge(raw, condition, **kwargs):
        readout = original(raw, condition, **kwargs)
        if raw["lo_rabi_mhz"] > 0.0 and condition["temp_c"] == 20.0:
            finite_if = readout["rydberg_readout"]["finite_if"]
            finite_if.update(status=rydberg_scheme.FINITE_IF_SCAN_EDGE,
                             total_field_asd_nv_cm_per_sqrt_hz=1.0e-9)
        return readout

    monkeypatch.setattr(scheme, "_readout", mark_edge)
    view = scheme.extra_views()[1]
    sweep = view.compute(params)
    assert sweep["total_sensitivity_nv_cm_sqrt_hz"][0] == 1.0e-9
    assert sweep["finite_if_status"][0] == rydberg_scheme.FINITE_IF_SCAN_EDGE
    assert sweep["best_sensitivity_temperature_c"] in sweep["temperatures_c"][1:]
    figure = view.render(sweep)
    assert np.isnan(figure.axes[2].lines[1].get_ydata()[0])
    plt.close(figure)


def test_rydberg_view_declares_experimental_csv_overlay():
    sc = schemes.get("rydberg_eit")
    params = sc.recommended_defaults(sc.defaults())["EIT"]
    view = sc.headless_observables(sc.compute(params), params)
    assert view["comparison"]["axis_index"] == 0
    assert view["comparison"]["x_unit"] == "MHz"


def test_rejected_finite_if_row_recovers_direct_complex_response(monkeypatch):
    """A constant-in-velocity atom isolates the exact coherent response reference."""
    import copy
    from gabes import affine_doppler

    scheme = RydbergEITScheme()
    params = dict(scheme.recommended_defaults(scheme.defaults())["AT electrometry"], doppler="off")
    raw = scheme.compute(params)
    x, trans, _ = scheme._transmission(raw["chi_bar"], raw, params)
    selected = np.array([110, 620])
    atom = copy.copy(scheme._atom(*scheme._finite_if_dephasing(raw)))
    atom.S_v = np.zeros_like(atom.S_v)
    monkeypatch.setattr(scheme, "_atom", lambda *args: atom)
    _, stationary, _ = scheme._superheterodyne_atomic_phasors(raw, params, x, trans)
    params = dict(params, doppler="on")
    monkeypatch.setattr(affine_doppler.AffineScan, "_guarded_poles",
                        lambda self, scan, sigma: (None, np.full(2, sigma), np.array([False, False])))
    _, accepted, _ = scheme._superheterodyne_atomic_phasors(raw, params, x, trans, selected)
    monkeypatch.setattr(affine_doppler.AffineScan, "_guarded_poles",
                        lambda self, scan, sigma: (None, np.array([sigma, np.inf]), np.array([False, True])))
    _, phasors, _, rows = scheme._superheterodyne_atomic_phasors(raw, params, x, trans, selected)
    assert rows[0]["row"] == selected[1] and rows[0]["status"] == "converged"
    assert rows[0]["refinements"] == 2
    np.testing.assert_array_equal(phasors[:1], accepted[:1])
    np.testing.assert_allclose(phasors, stationary[selected], rtol=1e-10, atol=0.0)
    monkeypatch.setattr(scheme, "_finite_if_coarse_indices", lambda *args: selected)
    view = scheme.headless_observables(raw, params)
    assert view["rydberg_readout"]["finite_if"]["status"] == "PREDICTED"
    assert view["rydberg_readout"]["finite_if"]["doppler_fallback_rows"] == list(rows)
    view["rydberg_spectrum"]["finite_if"]["atomic_response"][3][0]["status"] = "modified"
    repeated = scheme.headless_observables(raw, params)
    assert repeated["rydberg_readout"]["finite_if"]["doppler_fallback_rows"] == list(rows)


def test_finite_if_unresolved_phase_withholds_sensitivity_at_real_cap(monkeypatch):
    """A unit-magnitude response whose phase changes on every level cannot converge."""
    import json
    from gabes import affine_doppler
    from gabes_ui import export

    scheme = RydbergEITScheme()
    params = dict(scheme.recommended_defaults(scheme.defaults())["AT electrometry"], doppler="on")
    raw = scheme.compute(params)
    indices = np.array([140, 660])
    monkeypatch.setattr(scheme, "_finite_if_coarse_indices", lambda *args: indices)
    monkeypatch.setattr(affine_doppler.AffineScan, "_guarded_poles",
                        lambda self, scan, sigma: (None, np.array([sigma, np.inf]), np.array([False, True])))
    calls = []
    def rotating_phasor(base, atom, kv, weights, *args):
        calls.append(kv.size)
        return np.exp(1j * np.log(kv.size))
    monkeypatch.setattr(scheme, "_velocity_averaged_if_phasor", rotating_phasor)
    view = scheme.headless_observables(raw, params)
    data = view["rydberg_readout"]["finite_if"]
    assert data["status"] == "UNAVAILABLE_DOPPLER_UNCONVERGED"
    assert data["total_field_asd_nv_cm_per_sqrt_hz"] is None
    assert any(m["value"] == "Doppler integral unconverged" for m in view["metrics"])
    row, = data["doppler_fallback_rows"]
    assert row["row"] == indices[1] and row["status"] == "unresolved"
    assert row["classes"] == calls[-1] == 351811
    assert row["total_classes"] == sum(calls[1:])
    payload = export.build_export_payload(
        scheme=scheme, raw=raw, params=params, view=view, plot_payloads=[],
        comparison_payload=None, cache_version=scheme.cache_version, readout_cache_version="test")
    saved = json.loads(json.dumps(payload, allow_nan=False))["view"]["rydberg_readout"]
    assert saved["prediction_status"] == rydberg_scheme.DOPPLER_PARTIAL
    assert saved["finite_if"]["validity"]["status"] == "doppler-unconverged"
    assert saved["finite_if"] == data
    assert saved["numerical_convergence"]["finite_if"] == "unresolved"


def test_static_unresolved_row_preserves_companions_and_withholds_derived_readouts(monkeypatch):
    from gabes import affine_doppler

    scheme = RydbergEITScheme()
    params = dict(scheme.recommended_defaults(scheme.defaults())["AT electrometry"], doppler="on")
    grid = np.linspace(-5., 5., 11) * MHZ
    monkeypatch.setattr(scheme, "_scan", lambda _: grid)
    reference = RydbergEITScheme()
    monkeypatch.setattr(reference, "_scan", lambda _: grid)
    accepted = reference.compute(params)["chi_bar"]
    original = affine_doppler.AffineScan._pole_rows
    def reject_center(self, scan, sigma):
        poles, damping, failed = original(self, scan, sigma)
        assert not failed.any()
        failed[5], damping[5] = True, np.inf
        return poles, damping, failed
    monkeypatch.setattr(affine_doppler.AffineScan, "_pole_rows", reject_center)
    def unavailable(self, scan, kv, weights):
        np.testing.assert_array_equal(scan, grid[5:6])
        return np.full(scan.size, complex(np.nan, np.nan))
    monkeypatch.setattr(affine_doppler.AffineScan, "_class_sum", unavailable)
    raw = scheme.compute(params)
    rest = np.arange(grid.size) != 5
    np.testing.assert_array_equal(raw["chi_bar"][rest], accepted[rest])
    assert np.isnan(raw["chi_bar"][5])
    row, = raw["doppler_fallback_rows"]
    assert (row["row"], row["status"], row["classes"]) == (5, "unresolved", 351811)
    monkeypatch.setattr(scheme, "_superheterodyne_atomic_phasors",
                        lambda *a, **kw: pytest.fail("IF optimum from incomplete static scan"))
    view = scheme.headless_observables(raw, params)["rydberg_readout"]
    assert view["max_slope_per_mhz"] is None and view["resonance_transmission"] is None
    assert view["if_discriminator_per_mhz"] is None and view["at_split_mhz"] is None
    assert view["finite_if"]["status"] == "UNAVAILABLE_DOPPLER_UNCONVERGED"
    assert view["doppler_fallback_rows"] == list(raw["doppler_fallback_rows"])


def test_doppler_gap_withholds_sweep_optima_preserving_other_samples(monkeypatch):
    scheme = RydbergEITScheme()
    params = scheme.recommended_defaults(scheme.defaults())["AT electrometry"]
    eit = scheme.compute(dict(params, view="EIT", lo_rabi_mhz=0.0))
    at = scheme.compute(params)
    def scans(condition):
        raw = (eit if condition.get("view") == "EIT" else at).copy()
        if condition["probe_power_uw"] == 0.5 or condition["temp_c"] == 42.0:
            for key in ("chi_bar", "chi_bar_uncomp"):
                raw[key] = raw[key].copy()
                raw[key][20] = complex(np.nan, np.nan)
            raw["doppler_fallback_rows"] = [dict(row=20, status="unresolved", classes=351811)]
        return raw
    monkeypatch.setattr(scheme, "compute", scans)
    power, heat = scheme.extra_views()
    power_data = power.compute(params)
    assert power_data["prediction_status"] == rydberg_scheme.DOPPLER_PARTIAL
    for scenario in power_data["opacity_scenarios"]:
        assert scenario["unresolved_probe_power_uw"] == [0.5]
        for key in ("comp", "uncomp"):
            assert np.isnan(scenario[key]["amp"][0]) and np.isfinite(scenario[key]["amp"][1:]).all()
            assert set(scenario["optima"][key].values()) == {None}
    heat_data = heat.compute(params)
    for scenario in heat_data["opacity_scenarios"]:
        assert scenario["best_sensitivity_temperature_c"] is None
        assert scenario["best_total_sensitivity_nv_cm_sqrt_hz"] is None
        gap = heat_data["temperatures_c"].index(42.0)
        assert scenario["finite_if_status"][gap] == rydberg_scheme.DOPPLER_UNAVAILABLE
        assert np.isnan(scenario["total_sensitivity_nv_cm_sqrt_hz"][gap])
        assert np.isfinite(scenario["total_sensitivity_nv_cm_sqrt_hz"][0])


# --- B4 · AT field adapter shared by readout and comparison (DAG E0) ---------

_AT_CASES = {
    # case: (overrides, split MHz, split-field estimate V/m).
    # Thermal probe scans: 7e6afb6 gave 0.251470385 and 0.214969479 V/m
    # (no λc/λp projection); E2 projects before removing the RF detuning.
    "static_probe": ({}, 3.18700734, 0.132795941),
    "static_coupling": ({"scan_axis": "Coupling detuning"}, 3.30776774, 0.137827774),
    "doppler_probe": ({"doppler": "on", "lo_rabi_mhz": 10.0}, 6.03510889, 0.407916003),
    "doppler_coupling": ({"doppler": "on", "lo_rabi_mhz": 10.0,
                          "scan_axis": "Coupling detuning"}, 9.78832212, 0.407858942),
    "doppler_probe_detuned": ({"doppler": "on", "lo_rabi_mhz": 10.0,
                               "mw_detuning_mhz": 4.0}, 6.52812763, 0.408549575),
    "doppler_coupling_detuned": ({"doppler": "on", "lo_rabi_mhz": 10.0,
                                  "mw_detuning_mhz": 4.0,
                                  "scan_axis": "Coupling detuning"}, 10.5875277, 0.408464023),
    "rf_off": ({"lo_rabi_mhz": 0.0}, None, None),
}


@pytest.fixture(scope="module")
def at_readouts():
    from gabes.schemes import rydberg_comparison
    sc = schemes.get("rydberg_eit")
    base = sc.recommended_defaults(sc.defaults())["AT electrometry"]
    out = {}
    for case, (over, _, _) in _AT_CASES.items():
        params = dict(base, **over)
        raw = sc.compute(params)
        readout = sc._readout(raw, params)
        rows = {row["key"]: row for row in rydberg_comparison._rf_readouts(
            sc, raw, params, readout["rydberg_readout"])}
        out[case] = (sc, params, readout, rows)
    return out


@pytest.mark.parametrize("case", sorted(_AT_CASES))
def test_at_split_field_comes_from_the_shared_adapter(case, at_readouts):
    from gabes.rydberg_electrometry import at_split_field_estimate
    sc, params, readout, rows = at_readouts[case]
    _, split, field = _AT_CASES[case]
    if split is None:
        assert readout["at_split_mhz"] is None
        assert readout["at_split_field_estimate_v_m"] is None
        assert rows["inferred_field"]["value"] is None
        return
    assert readout["at_split_mhz"] == pytest.approx(split, rel=1e-7)
    record = readout["rydberg_readout"]["at_field_inference"]
    adapter = at_split_field_estimate(
        sc._rf_coupling(params), readout["at_split_mhz"],
        rf_detuning_mhz=params["mw_detuning_mhz"],
        scan_axis="coupling" if params["scan_axis"] == "Coupling detuning" else "probe",
        doppler=params["doppler"] == "on", geometry="counterpropagating",
        peak_status=readout["rydberg_readout"]["at_validity"]["status"],
        probe_wavelength_m=sc._at_probe_wavelength_m(),
        coupling_wavelength_m=481.0e-9)
    assert readout["at_split_field_estimate_v_m"] == adapter.field_v_m
    assert record["field_v_m"] == adapter.field_v_m
    assert record["split_mhz"] == readout["at_split_mhz"]
    if field is None:
        assert readout["at_split_field_estimate_v_m"] is None
        assert rows["inferred_field"]["value"] is None
        assert rows["inferred_field"]["status"] == "unavailable"
        assert rows["inferred_field"]["reason"] == record["reason"]
    else:
        assert readout["at_split_field_estimate_v_m"] == pytest.approx(field, rel=1e-7)
        # Comparison panel reports the same estimate in mV/m.
        assert rows["inferred_field"]["value"] == pytest.approx(
            readout["at_split_field_estimate_v_m"] * 1e3, rel=1e-12)
    assert rows["split"]["value"] == readout["at_split_mhz"]


def test_at_inference_records_axis_regime_and_keeps_raw_split(at_readouts):
    _, _, readout, _ = at_readouts["doppler_probe"]
    record = readout["rydberg_readout"]["at_field_inference"]
    assert record["scan_axis"] == "probe" and record["doppler"] is True
    assert record["geometry"] == "counterpropagating"
    assert record["peak_status"] == "resolved"
    assert record["split_mhz"] == pytest.approx(6.03510889, rel=1e-7)
    assert readout["at_split_mhz"] == record["split_mhz"]
    assert record["projection_ratio"] == pytest.approx(481.0 / 780.241, rel=1e-5)
    assert record["projected_split_mhz"] == pytest.approx(
        record["split_mhz"] / record["projection_ratio"], rel=1e-12)


@pytest.mark.parametrize(("probe_case", "coupling_case"), [
    ("doppler_probe", "doppler_coupling"),
    ("doppler_probe_detuned", "doppler_coupling_detuned"),
])
def test_thermal_probe_and_coupling_scans_infer_the_same_field(
        probe_case, coupling_case, at_readouts):
    sc, params, probe, _ = at_readouts[probe_case]
    coupling = at_readouts[coupling_case][2]
    applied = probe["at_field_v_m"]
    probe_field = probe["at_split_field_estimate_v_m"]
    coupling_field = coupling["at_split_field_estimate_v_m"]
    # Same dressed state seen on two axes after the λc/λp projection.
    assert probe_field == pytest.approx(coupling_field, rel=5e-4)
    # Residual optical line pulling stays visible: ~2 % below the input field.
    assert 0.01 < 1.0 - probe_field / applied < 0.03
    assert 0.01 < 1.0 - coupling_field / applied < 0.03


def test_projection_is_not_applied_to_coupling_or_stationary_scans(at_readouts):
    for case in ("static_probe", "static_coupling", "doppler_coupling"):
        record = at_readouts[case][2]["rydberg_readout"]["at_field_inference"]
        assert record["projection_ratio"] is None
        assert record["projected_split_mhz"] is None
    coupling = at_readouts["doppler_coupling"][2]["rydberg_readout"]["at_field_inference"]
    assert coupling["status"] == "estimated" and coupling["scan_axis"] == "coupling"


def test_unresolved_peak_pair_keeps_split_but_gives_no_field(monkeypatch):
    sc = schemes.get("rydberg_eit")
    params = sc.recommended_defaults(sc.defaults())["AT electrometry"]
    original = sc._static_readout_validity

    def resolution_limited(*args, **kwargs):
        detail = original(*args, **kwargs)
        detail["status"] = "resolution-limited"
        return detail

    monkeypatch.setattr(sc, "_static_readout_validity", resolution_limited)
    readout = sc._readout(sc.compute(params), params)
    record = readout["rydberg_readout"]["at_field_inference"]
    assert readout["at_split_mhz"] == pytest.approx(3.18700734, rel=1e-7)
    assert readout["at_split_field_estimate_v_m"] is None
    assert record["status"] == "peaks-unresolved"


# --- B4 · requested vs applied LO in the cell-heating sweep (DAG R10) ---------

@pytest.mark.parametrize(("requested", "effective"), [
    (0.0, 3.7), (1.0, 3.7), (3.7, 3.7), (5.0, 5.0)])
def test_temperature_sweep_reports_requested_and_effective_at_lo(requested, effective):
    scheme = RydbergEITScheme()
    params = dict(scheme._defaults("AT electrometry"), lo_rabi_mhz=requested)
    lo = scheme._temperature_sweep_lo(params)
    assert lo["requested_mhz"] == requested
    assert lo["at_effective_mhz"] == effective
    assert lo["at_reference_mhz"] == 3.7
    assert lo["eit_mhz"] == 0.0
    assert lo["at_raised_to_reference"] is (effective != requested)


def test_temperature_sweep_runs_the_reported_lo_values(monkeypatch):
    scheme = RydbergEITScheme()
    params = dict(scheme._defaults("AT electrometry"), lo_rabi_mhz=1.0,
                  effective_opacity_relative_uncertainty=0.0)
    seen = []
    original = scheme.compute

    def record(condition):
        seen.append((condition["view"], condition["lo_rabi_mhz"]))
        return original(condition)

    monkeypatch.setattr(scheme, "compute", record)
    view = scheme.extra_views()[1]
    sweep = view.compute(params)
    assert {lo for name, lo in seen if name == "EIT"} == {0.0}
    assert {lo for name, lo in seen if name == "AT electrometry"} == {3.7}
    assert sweep["lo_reference"]["requested_mhz"] == 1.0
    assert sweep["lo_reference"]["at_effective_mhz"] == 3.7
    figure = view.render(sweep)
    assert "AT companion LO 3.7 MHz (requested 1 MHz)" in figure.axes[2].get_title()
    plt.close(figure)
