"""
Phase-1 physics regression for the absorption cluster (OD / AT / EIT / CPT).

Parameter-free / analytic checks (no frozen baseline needed):
  OD cold  : weak-probe line FWHM = natural Γ.
  OD vapor : Doppler-broadened Voigt FWHM ≈ analytic Gaussian Doppler FWHM.
  AT       : probe doublet splitting = coupling Rabi Ω_c.
  EIT      : strong transparency at two-photon resonance (cold).
  CPT      : sub-natural dark resonance.

    python -m pytest -q tests/test_absorption.py
"""

import numpy as np
import pytest


from gabes import schemes, observables, constants  # noqa: E402
from gabes.lineshape import window_fwhm  # noqa: E402
from gabes.schemes.absorption import ODScheme  # noqa: E402  (OD primitive: not registered)

G = constants.GAMMA
GMHZ = G / (2 * np.pi) / 1e6
K = constants.K_VEC


def _curve(raw):
    alpha, xp = observables.absorption_coefficient(
        raw["chi_bar"], raw.get("k_vec", K), raw["N"],
        dipole=raw.get("dipole"), line_strength=raw["ls"])
    x = raw["scan"] / (2 * np.pi) / 1e6
    return x, alpha, observables.transmission(alpha, raw["L"]), xp


def _fwhm(x, y):
    pk = np.nanmax(y)
    above = x[y >= 0.5 * pk]
    return above.max() - above.min()


def _params(scheme, **over):
    p = scheme.defaults()
    p.update(over)
    return p


def test_od_cold_natural_linewidth():
    od = ODScheme()
    x, alpha, _, _ = _curve(od.compute(_params(
        od, model="single 2-level", temp_c=25, cell_mm=3, doppler="off")))
    assert 0.9 <= _fwhm(x, alpha) / GMHZ <= 1.1


def test_od_ne_buffer_pressure_broadens_cold_linewidth():
    od = ODScheme()
    p_torr = 10.0
    raw = od.compute(_params(
        od, model="single 2-level", temp_c=25, cell_mm=3, doppler="off",
        ne_pressure_torr=p_torr))
    x, alpha, _, _ = _curve(raw)
    expected_mhz = GMHZ + constants.NEON_BUFFER_BROADENING_MHZ_PER_TORR * p_torr
    assert 0.93 <= _fwhm(x, alpha) / expected_mhz <= 1.07


def test_od_doppler_voigt_width():
    od = ODScheme()
    raw = od.compute(_params(
        od, model="single 2-level", temp_c=50, cell_mm=10, doppler="on"))
    x, alpha, _, _ = _curve(raw)
    analytic = np.sqrt(8 * np.log(2)) * K * raw["sigma_v"] / (2 * np.pi) / 1e6
    ratio = _fwhm(x, alpha) / analytic
    assert 0.98 <= ratio <= 1.06            # Voigt ≥ Gaussian, slightly wider


@pytest.mark.parametrize("measured", [False, True])
def test_single_od_exact_complex_maxwell_average(measured):
    from scipy.integrate import quad

    from gabes import atoms, collisions, core
    from gabes.schemes.absorption import PROBE_RABI

    od = ODScheme()
    mode = collisions.REFERENCE_COLLISIONS if measured else collisions.LEGACY_COLLISIONS
    params = _params(od, model="single 2-level", ne_pressure_torr=10.0,
                     optical_collision_model=mode)
    raw = od.compute(params)
    effects = collisions.pressure_effects("Rb85", "D1", 10.0, raw["T"], mode=mode)
    radiative_gamma = G if measured else G + effects.fwhm_rad_s
    atom = atoms.two_level(gamma=radiative_gamma)
    if measured:
        atom = atom.with_optical_dephasing(effects.optical_dephasing_rad_s)
    probe = PROBE_RABI * G
    hamiltonian = np.array([[0., probe / 2], [probe / 2, 0.]], dtype=complex)
    generator = core.build_liouvillian(hamiltonian, atom)
    indices = [0, 223, 300, 357, 600]
    sigma = K * raw["sigma_v"]
    for i in indices:
        delta = raw["scan"][i] - effects.shift_rad_s

        def weighted_coherence(v_over_sigma):
            effective = np.array([delta - sigma * v_over_sigma])
            rho = core.steady_state_batched(generator, effective, atom.S_v, atom.n_levels)
            weight = np.exp(-0.5 * v_over_sigma**2) / np.sqrt(2 * np.pi)
            return (rho[0, 1, 0] / probe) * weight

        expected = quad(weighted_coherence, -10., 10., complex_func=True,
                        points=[delta / sigma], epsabs=1e-22, epsrel=1e-11)[0]
        np.testing.assert_allclose(raw["chi_bar"][i], expected, rtol=5e-12, atol=1e-22)


_tz = getattr(np, "trapezoid", getattr(np, "trapz", None))


def test_hyperfine_autood_absolute_scale():
    """Full-D1 peak OD follows the corrected thermal normalization (about 0.545) at
    50 °C / 12.5 mm — pins the ported CG/density absolute scale."""
    od = ODScheme()
    raw = od.compute(_params(od, model="85Rb D1 hyperfine", temp_c=50, cell_mm=12.5))
    OD = observables.optical_density(raw["alpha"], raw["L"])
    assert 0.53 <= np.nanmax(OD) <= 0.56


def test_hyperfine_group_strength_ratio():
    """Integrated absorption of the F=3 vs F=2 ground group = ΣC_F² ratio
    = 7/5 = 1.4 (thermal ground-manifold populations), shape-independent."""
    od = ODScheme()
    raw = od.compute(_params(od, model="85Rb D1 hyperfine", temp_c=60, cell_mm=12.5))
    xg = raw["scan"] / (2 * np.pi) / 1e9                     # GHz
    a = raw["alpha"]
    mid = 2.4                                                # between the two groups
    g3 = _tz(a[xg < mid], xg[xg < mid])                      # F=3 lines (0.70, 1.07)
    g2 = _tz(a[xg >= mid], xg[xg >= mid])                    # F=2 lines (3.74, 4.10)
    assert abs((g3 / g2) / (7.0 / 5.0) - 1.0) < 0.03


@pytest.mark.parametrize("doppler_on, pressure", [(True, 0.0), (True, 25.0), (False, 25.0)])
def test_hyperfine_profiles_preserve_line_centers_and_strength(doppler_on, pressure):
    from scipy.special import voigt_profile

    from gabes import collisions, hyperfine
    from gabes.schemes.absorption import _hyperfine_alpha

    T = 373.15
    density = hyperfine.number_density(T)
    effects = collisions.pressure_effects(
        "Rb85", "D1", pressure, T, mode=collisions.REFERENCE_COLLISIONS)
    gamma = hyperfine.self_broadened_gamma(density) + effects.fwhm_rad_s
    sigma = K * np.sqrt(constants.KB * T / constants.MASS_85RB) if doppler_on else 0.0
    scan = np.linspace(2.0 * np.pi * 0.5e9, 2.0 * np.pi * 5.0e9, 1001)
    alpha, lines, info = _hyperfine_alpha(scan, {
        "temp_c": T - 273.15, "doppler": "on" if doppler_on else "off",
        "ne_pressure_torr": pressure, "optical_collision_model": collisions.REFERENCE_COLLISIONS,
    }, line_strength=0.75)

    areas = (0.75 * np.pi * K * hyperfine.DIPOLE_SQ * density
             / (constants.HBAR * constants.EPS_0 * hyperfine.N_GROUND_SUBLEVELS))
    for line, center_hz in hyperfine.LINE_SHIFT_HZ.items():
        expected = (areas * hyperfine.CF2[line]
                    * voigt_profile(scan - (2 * np.pi * center_hz + effects.shift_rad_s),
                                    sigma, 0.5 * gamma))
        np.testing.assert_allclose(lines[line], expected, rtol=7e-10)
    np.testing.assert_array_equal(alpha, sum(lines.values()))
    assert info["gamma_eff"] == gamma
    assert info["optical_collisions"] == effects.readout()


@np.errstate(invalid="ignore")
def test_fwm_hyperfine_selects_lines_before_evaluation(monkeypatch):
    from unittest.mock import Mock

    from gabes import hyperfine, linear_hyperfine as linear

    beam = np.array([0.9, np.nan, -2.5])
    scan = linear._fwm_absorption_axis(beam)
    _, all_lines, info = linear.rb85_d1_alpha_faddeeva(scan, 394.15)
    evaluate = Mock(wraps=linear.line_absorption)
    monkeypatch.setattr(linear, "line_absorption", evaluate)

    for transition in hyperfine.TRANSITIONS:
        evaluate.reset_mock()
        component = linear.analytic_hyperfine_line(beam, 394.15, *transition)
        assert evaluate.call_count == 1
        np.testing.assert_array_equal(component, all_lines[transition], strict=True)

    # A caller can supply a one-shot iterable in any order.
    selected = hyperfine.TRANSITIONS[:2]
    evaluate.reset_mock()
    total, components, filtered_info = linear.rb85_d1_alpha_faddeeva(
        scan, 394.15, lines=iter([selected[1], selected[0], selected[1]]))
    assert list(components) == list(selected)
    assert evaluate.call_count == len(selected)
    assert filtered_info == info
    np.testing.assert_array_equal(total, all_lines[selected[0]] + all_lines[selected[1]], strict=True)


@pytest.mark.parametrize("ground", [None, 2, 3])
@pytest.mark.parametrize("weights", [None, {2: 0.25, 3: 1.1}])
def test_fwm_ground_absorption_keeps_weighted_sum_order(ground, weights, monkeypatch):
    from unittest.mock import Mock

    from gabes import linear_hyperfine as linear

    beam = np.linspace(-3.5, 3.5, 401)
    _, all_lines, _ = linear.rb85_d1_alpha_faddeeva(linear._fwm_absorption_axis(beam), 323.15)
    expected = np.zeros_like(beam)
    for (fg, _), component in all_lines.items():
        if ground is None or fg == ground:
            expected = expected + (1.0 if weights is None else weights[fg]) * component

    evaluate = Mock(wraps=linear.line_absorption)
    monkeypatch.setattr(linear, "line_absorption", evaluate)
    actual = linear.hyperfine_alpha_analytic(beam, 323.15, ground, weights)
    assert evaluate.call_count == (4 if ground is None else 2)
    np.testing.assert_array_equal(actual, expected, strict=True)


def test_hyperfine_self_broadening_monotone():
    from gabes import hyperfine
    g_cold = hyperfine.self_broadened_gamma(hyperfine.number_density(323.15))
    g_hot = hyperfine.self_broadened_gamma(hyperfine.number_density(423.15))
    assert constants.GAMMA < g_cold < g_hot


def test_line_strength_is_live_for_od_and_lambda():
    od = ODScheme()
    assert "line_strength" not in od.recompute_keys()
    od_params = _params(
        od, model="85Rb D1 hyperfine", temp_c=50, cell_mm=12.5)
    od_raw = od.compute(od_params)
    od_full = od.headless_observables(od_raw, od_params)
    od_half = od.headless_observables(
        od_raw, dict(od_params, line_strength=0.5))
    full_peak = float(od_full["metrics"][0]["value"])
    half_peak = float(od_half["metrics"][0]["value"])
    assert np.isclose(half_peak / full_peak, 0.5, atol=0.01)

    eit = schemes.get("eit")
    assert "line_strength" not in eit.recompute_keys()
    eit_params = _params(eit, temp_c=50, cell_mm=10, doppler="off")
    eit_raw = eit.compute(eit_params)
    eit_full = eit.headless_observables(eit_raw, eit_params)
    eit_half = eit.headless_observables(
        eit_raw, dict(eit_params, line_strength=0.5))
    full_transmission = float(eit_full["metrics"][0]["value"])
    half_transmission = float(eit_half["metrics"][0]["value"])
    assert half_transmission > full_transmission


def test_at_splitting_equals_coupling_rabi():
    at = schemes.get("at")
    for Oc in (6.0, 8.0, 12.0):
        Oc_mhz = Oc * GMHZ
        x, alpha, _, _ = _curve(at.compute(_params(
            at, coupling_rabi_source="Manual", coupling_rabi_mhz=Oc_mhz, doppler="off")))
        xl = x[x < 0][np.argmax(alpha[x < 0])]
        xr = x[x > 0][np.argmax(alpha[x > 0])]
        assert abs((xr - xl) / Oc_mhz - 1.0) < 0.05


def test_lambda_coupling_power_and_diameter_scale_rabi():
    from gabes import species
    at = schemes.get("at")
    base = _params(at, coupling_power_mw=1.0, coupling_diameter_mm=1.0, doppler="off")
    rabi = at.compute(base)["coupling_rabi_mhz"]
    # Same first-principles conversion as FWM: 2P/(pi w^2), Gamma*sqrt(I/2Isat).
    expected = species.pump_rabi_from_power(
        1.0, 0.5, 2 * np.pi * 5.75e6, iso=species.RB85, line="D1") / (2 * np.pi * 1e6)
    assert rabi == pytest.approx(expected, rel=1e-12)
    assert rabi == pytest.approx(30.63, abs=0.01)
    assert at.compute(dict(base, coupling_power_mw=4.0))["coupling_rabi_mhz"] == pytest.approx(2 * rabi, rel=1e-12)
    assert at.compute(dict(base, coupling_diameter_mm=2.0))["coupling_rabi_mhz"] == pytest.approx(rabi / 2, rel=1e-12)
    manual = dict(base, coupling_rabi_source="Manual", coupling_rabi_mhz=8.0 * GMHZ)
    assert at.compute(manual)["coupling_rabi_mhz"] == pytest.approx(8.0 * GMHZ, abs=1e-12)


def test_lambda_beam_angle_mismatch_broadens_warm_eit():
    eit = schemes.get("eit")
    base = _params(
        eit, temp_c=50, cell_mm=1, doppler="on", coupling_rabi_mhz=3.0 * GMHZ,
        beam_angle_mrad=0.0)
    angled = dict(base, beam_angle_mrad=10.0)

    raw0 = eit.compute(base)
    raw1 = eit.compute(angled)
    x0, _, T0, _ = _curve(raw0)
    x1, _, T1, _ = _curve(raw1)
    ic0 = int(np.argmin(np.abs(x0)))
    ic1 = int(np.argmin(np.abs(x1)))

    assert raw1["two_photon_k_ratio"] > 0.009
    assert T1[ic1] < 0.5 * T0[ic0]
    assert window_fwhm(x1, T1, ic1) > 5.0 * window_fwhm(x0, T0, ic0)


@pytest.mark.parametrize("mode", ["eit", "at", "cpt"])
@pytest.mark.parametrize("compiled", [False, True])
def test_lambda_cold_spectrum_is_independent_of_beam_angle(mode, compiled, monkeypatch):
    from gabes import kernels

    if compiled and not kernels.available():
        pytest.skip("Numba kernel unavailable")
    monkeypatch.setattr(kernels, "NUMBA_AVAILABLE", compiled)
    sc = schemes.get(mode)
    params = _params(sc, doppler="off", coupling_detuning_mhz=2.7)
    straight = sc.compute(dict(params, beam_angle_mrad=0.0))
    angled = sc.compute(dict(params, beam_angle_mrad=10.0))
    assert np.array_equal(straight["scan"], angled["scan"])
    np.testing.assert_allclose(
        straight["chi_bar"], angled["chi_bar"], rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("doppler_on", [False, True])
@pytest.mark.parametrize("compiled", [False, True])
def test_lambda_angle_response_matches_explicit_stationary_hamiltonians(
        doppler_on, compiled, monkeypatch):
    """Separate probe scan and velocity shifts in an independent complex solve.

    The explicit Scalar selection uses one longitudinal velocity coordinate.
    """
    from gabes import atoms, core, doppler, kernels
    from gabes.schemes.absorption import PROBE_RABI

    if compiled and not kernels.available():
        pytest.skip("Numba kernel unavailable")
    monkeypatch.setattr(kernels, "NUMBA_AVAILABLE", compiled)
    sc = schemes.get("eit")
    params = _params(
        sc, doppler="on" if doppler_on else "off", beam_angle_mrad=10.0,
        coupling_detuning_mhz=2.7, angled_doppler_model="Scalar")
    detunings = 2 * np.pi * 1e6 * np.array([-11.0, -0.7, 0.0, 2.7, 8.0])
    monkeypatch.setattr(sc, "_scan", lambda *args, **kwargs: detunings)
    raw = sc.compute(params)
    gamma = raw["gamma"]
    probe = PROBE_RABI * gamma
    atom = atoms.lambda3(
        gamma=gamma, gamma_gg=raw["buffer_ground_relax_khz"] * 2 * np.pi * 1e3)
    if doppler_on:
        # Natural Rb's scalar medium uses abundance-weighted mass.
        from gabes.schemes.absorption import _medium_from_params
        medium = _medium_from_params(params)
        # The step resolves the natural width; the mean is the exact Maxwell average.
        v, weights = doppler.velocity_grid(
            raw["T"], mass=medium["mass"], dv=0.5, cutoff_sigma=8.0)
    else:
        v, weights = np.zeros(1), np.ones(1)
    shifts = raw["k_vec"] * v
    expected = []
    trace = np.eye(3).ravel()
    rhs = np.zeros((v.size, 9), dtype=complex)
    rhs[:, 0] = 1.0
    for scan in detunings:
        matrices = []
        for kv in shifts:
            H = np.zeros((3, 3), dtype=complex)
            H[1, 1] = raw["Dc"] - scan + raw["two_photon_k_ratio"] * kv
            H[2, 2] = -scan + kv
            H[0, 2] = H[2, 0] = probe / 2
            H[1, 2] = H[2, 1] = raw["coupling_rabi_mhz"] * 2 * np.pi * 1e6 / 2
            matrices.append(core.build_liouvillian(H, atom))
        matrices = np.asarray(matrices)
        matrices[:, 0, :] = trace
        rho = np.linalg.solve(matrices, rhs[..., None])[..., 0].reshape(-1, 3, 3)
        expected.append(np.dot(weights, rho[:, 2, 0]) / probe)
    np.testing.assert_allclose(raw["chi_bar"], expected, rtol=1e-10, atol=1e-16)


def test_eit_transparency():
    eit = schemes.get("eit")
    raw = eit.compute(_params(
        eit, temp_c=25, cell_mm=3, doppler="off",
        coupling_rabi_mhz=3.0 * GMHZ))
    x, _, T, _ = _curve(raw)
    ic = int(np.argmin(np.abs(x)))
    assert T[ic] > 0.8 and T[ic] > 10 * T.min()


def test_cpt_subnatural_dark_resonance():
    cpt = schemes.get("cpt")
    # Textbook solver check at the former 0.005 Gamma rate; the default now
    # derives a faster ground relaxation from 1 mm beam transit.
    raw = cpt.compute(_params(cpt, doppler="off", ground_relax_source="Manual",
                              buffer_ground_relax_khz=0.005 * GMHZ * 1e3))
    x, _, T, _ = _curve(raw)
    ic = int(np.argmin(np.abs(x)))
    peak, floor = T[ic], T.min()
    thr = 0.5 * (peak + floor)
    i, j = ic, ic
    while i > 0 and T[i] >= thr:
        i -= 1
    while j < T.size - 1 and T[j] >= thr:
        j += 1
    dark_fwhm_mhz = x[j] - x[i]
    assert T[ic] > 0.7
    assert dark_fwhm_mhz < GMHZ             # sub-natural


def test_lambda_regime_defaults_are_mode_driven():
    sc = schemes.get("lambda")
    sets = sc.recommended_defaults(sc.defaults())
    assert set(sets) == {"EIT", "AT", "CPT"}
    assert sets["EIT"]["view"] == "EIT"
    assert sets["AT"]["view"] == "AT"
    assert sets["CPT"]["view"] == "CPT"
    assert sets["AT"]["coupling_rabi_mhz"] > sets["EIT"]["coupling_rabi_mhz"]
    specs = {sp.name: sp for sp in sc.param_schema()}
    assert specs["view"].control == "segmented"
    assert specs["view"].applies_defaults
    assert "coupling_power_mw" in specs
    assert "coupling_diameter_mm" in specs
    assert specs["beam_angle_mrad"].advanced
    assert "coupling_rabi" not in specs and "gamma_gg" not in specs


def test_lambda_unresolved_features_use_status_heroes():
    sc = schemes.get("lambda")

    eit = sc.recommended_defaults(sc.defaults())["EIT"]
    eit.update(temp_c=200.0, cell_mm=200.0, doppler="off")
    eit_view = sc.headless_observables(sc.compute(eit), eit)
    eit_heroes = [m for m in eit_view["metrics"] if m.get("tier") == "hero"]
    assert [m["label"] for m in eit_heroes] == [
        "Transmission at resonance", "Window status"]
    assert eit_heroes[1].get("kind") == "status" and eit_heroes[1]["tone"] == "warn"
    assert all("nan" not in str(m["value"]).lower() for m in eit_heroes)

    at = sc.recommended_defaults(sc.defaults())["AT"]
    # Former anchor 0.1 MHz scaled by sqrt(0.01)/5 -> 0.002 MHz effective.
    at.update(coupling_rabi_source="Manual", coupling_rabi_mhz=0.002, coupling_power_mw=0.01,
              coupling_diameter_mm=5.0, doppler="off")
    at_view = sc.headless_observables(sc.compute(at), at)
    at_heroes = [m for m in at_view["metrics"] if m.get("tier") == "hero"]
    assert [m["label"] for m in at_heroes] == [
        "AT status", "Transmission at center"]
    assert at_heroes[0].get("kind") == "status" and at_heroes[0]["tone"] == "warn"
    split = next(m for m in at_view["metrics"] if m["label"] == "AT splitting")
    assert split["value"] == "—"

@pytest.mark.parametrize("mode", ["eit", "cpt"])
def test_lambda_default_window_matches_dense_reference(mode, monkeypatch):
    scheme = schemes.get(mode)
    params = scheme.defaults()
    raw = scheme.compute(params)
    view = scheme.headless_observables(raw, params)["lambda_readout"]
    assert raw["scan"].size == 601
    assert view["experimental_visibility"] == "not assessed"
    measured = view["window"]
    assert measured["status"] == "resolved"
    assert measured["samples_per_fwhm"] >= 8
    assert measured["edge_clearance_fwhm"] >= 1
    assert measured["group_delay_s"] > 0
    bounds = raw["scan"][[0, -1]]
    monkeypatch.setattr(scheme, "_scan", lambda *args, **kwargs: np.linspace(*bounds, 12001))
    dense = scheme.headless_observables(scheme.compute(params), params)["lambda_readout"]["window"]
    assert measured["width_mhz"] == pytest.approx(dense["width_mhz"], rel=0.02)
    assert measured["group_index"] == pytest.approx(dense["group_index"], rel=0.02)


@pytest.mark.parametrize("species_key", ["Rb (natural)", "⁸⁵Rb", "⁸⁷Rb", "¹³³Cs"])
def test_lambda_collinear_raman_rms_matches_ground_frequency(species_key):
    from gabes import constants, species
    from gabes.schemes.absorption import _medium_from_params

    scheme = schemes.get("eit")
    params = dict(scheme.defaults(), species=species_key, beam_angle_mrad=0.0)
    medium = _medium_from_params(params)
    raw = scheme.compute(params)
    isotope = max(species.SPECIES[species_key], key=lambda entry: entry[1])[0]
    sigma_v = np.sqrt(constants.KB * medium["T"] / medium["mass"])
    rms_hz = raw["two_photon_k_ratio"] * raw["k_vec"] * sigma_v / (2 * np.pi)
    expected_hz = (isotope.I + 0.5) * isotope.A_S * 1e6 * sigma_v / constants.C_LIGHT
    assert rms_hz == pytest.approx(expected_hz, rel=1e-10)
