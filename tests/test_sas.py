"""
Physics checks for the merged absorption scheme (OD / SAS).

Data layer (gabes.species):
  6j/3j strengths reproduce the validated ⁸⁵Rb D1 CF2; Casimir HF energies match
  the known ground/excited splittings; correct hyperfine line counts.

Pump off (P = 0) → OD:
  reduces to linear Doppler-broadened absorption; ⁸⁵Rb D1 reproduces the AutoOD
  scale (integrated + peak) and the 7/5 F=3/F=2 manifold ratio.

Pump on → SAS:
  sharp Doppler-free features appear (Lamb dips + crossovers); crossovers are
  enhanced and grow as the transit rate falls — the hyperfine-pumping signature.

Generic Γ-unit hole-burning fallback: Voigt background, Lamb dip, crossover.

    python -m pytest -q tests/test_sas.py
"""
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pytest


from gabes import (  # noqa: E402
    atoms, collisions, core, doppler, schemes, constants, observables, species, hyperfine)
from gabes.schemes.sas import (  # noqa: E402
    AUTO_WEAK_PROBE,
    EXACT_WEAK_PROBE,
    GAUSSIAN_TRANSIT_NTOTAL_MODEL,
    PUMPED_MAXWELL,
    GENERIC,
    LEGACY_WEAK_PROBE,
    _basis_reset_pump_pops,
    _coated_ground_transfer,
    _lock_readout_metrics,
    _pump_detuning_axis,
    _pump_pops,
    _stationary_ground_populations,
    _velocity_correlated_average,
)
from gabes.schemes.absorption import ODScheme  # noqa: E402
from gabes.vapor_cell import CellTemperatureError  # noqa: E402
from gabes.lineshape import narrowest_subdoppler, subdoppler_feature  # noqa: E402

G = constants.GAMMA
GMHZ = G / (2 * np.pi) / 1e6
SAS = schemes.get("sas")
_tz = getattr(np, "trapezoid", getattr(np, "trapz", None))
RB85_KEY, RB87_KEY, CS_KEY = (species.SPECIES_ORDER[1], species.SPECIES_ORDER[2],
                              species.SPECIES_ORDER[3])


def _params(**over):
    p = SAS.defaults()
    p.update(over)
    return p


def test_pump_off_skips_pump_population_solve():
    params = _params(
        species=RB85_KEY, line="D1", pump_power_mw=0.0,
        probe_power_uw=0.0, scan_points=401)
    with patch("gabes.schemes.sas._pump_pops",
               side_effect=AssertionError("pump-off solve")):
        raw = SAS.compute(params)
    assert np.all(np.isfinite(raw["alpha_unit"]))


@pytest.mark.parametrize("line", ["D1", "D2"])
@pytest.mark.parametrize(("pump", "probe", "pressure"), [(0.0, 0.0, 0.0), (2.0, 20.0, 10.0)])
def test_cesium_self_broadening_is_omitted_and_reported(line, pump, probe, pressure):
    params = _params(species=CS_KEY, line=line, temp_c=120.0, scan_points=401,
                     pump_power_mw=pump, probe_power_uw=probe, ne_pressure_torr=pressure)
    raw = SAS.compute(params)
    view = SAS.headless_observables(raw, params)
    natural_gamma = species.CS133.line(line)[2] * species.MHZ
    assert raw["gamma_eff_max"] == natural_gamma + constants.neon_buffer_broadening(pressure)
    record = raw["self_broadening"]
    assert record["status"] == "unsupported"
    assert record["isotope"] == "Cs133"
    assert record["line"] == line
    assert record["coefficient_rad_s_m3"] is None
    assert record["applied_fwhm_rad_s"] == 0.0
    assert view["optical_readout"]["self_broadening"] == record
    status = next(metric for metric in view["metrics"] if metric["label"] == "Self-broadening")
    assert status["kind"] == "status"
    assert status["value"] == f"Unsupported for Cs {line}"
    assert np.isfinite(raw["alpha_unit"]).all()


def test_generic_pump_off_skips_pump_population_solve():
    params = _params(
        species=GENERIC, transitions="two lines", pump_power_mw=0.0)
    with patch("gabes.schemes.sas._pump_pops",
               side_effect=AssertionError("pump-off solve")):
        raw = SAS.compute(params)
    assert np.all(np.isfinite(raw["alpha_unit"]))



def test_generic_pump_off_profile_is_free_of_velocity_grid_ripple():
    """k·dv below Γ/2: the pump-off Doppler sum matches a smooth Voigt shape."""
    from gabes import doppler
    raw = SAS.compute(_params(species=GENERIC, transitions="single line",
                              pump_power_mw=0.0, scan_points=1201))
    scan, alpha = raw["scan"], raw["alpha_unit"]
    sigma = raw["dopp_fwhm"] / np.sqrt(8 * np.log(2))
    voigt = doppler.voigt_profile(scan, raw["gamma_eff"], sigma)
    core = np.abs(scan) < 2 * sigma
    ratio = alpha[core] / voigt[core]
    assert np.ptp(ratio) / np.mean(ratio) < 1e-3

def _spectrum(**over):
    raw = SAS.compute(_params(**over))
    return raw["scan"] / (2 * np.pi) / 1e9, raw["alpha_unit"], raw     # GHz, 1/m


def _metric_number(view, label):
    value = next(m["value"] for m in view["metrics"] if m["label"] == label)
    return float(value.split()[0])


# ---------------------------------------------------------------- data layer
@pytest.mark.parametrize("iso", [species.RB85, species.RB87, species.CS133])
@pytest.mark.parametrize("line", ["D1", "D2"])
def test_thermal_absorption_oscillator_sum_and_manifold_ratio(iso, line):
    """Lifetime sum rule and degeneracy ratio, independent of frozen spectra."""
    density = 2.3e16
    _, nu, linewidth_mhz, _, _ = iso.line(line)
    wavelength = constants.C_LIGHT / nu
    gamma = 2 * np.pi * linewidth_mhz * 1e6
    areas = species.line_integrated_alpha(iso, line, density)
    # Integrating alpha over angular frequency gives N*Gamma*lambda^2/4
    # for D1 and twice that for D2, from the dipole lifetime relation.
    expected = density * gamma * wavelength**2 / (4 if line == "D1" else 2)
    np.testing.assert_allclose(sum(areas.values()), expected, rtol=2e-13)
    lower, upper = sorted({fg for fg, _ in areas})
    groups = {fg: sum(a for (g, _), a in areas.items() if g == fg)
              for fg in (lower, upper)}
    np.testing.assert_allclose(groups[upper] / groups[lower],
                               (2*upper+1)/(2*lower+1), rtol=2e-13)
    man = species.build_manifold(iso, line)
    for g in range(len(man.Fg)):
        np.testing.assert_allclose(man.S_abs[man.g_idx == g].sum(), 1., rtol=2e-13)


def test_cf2_matches_validated_85rb_d1():
    for (Fg, Fe), ref in hyperfine.CF2.items():
        assert abs(species.cf2(Fg, Fe, 2.5, 0.5, 0.5) - ref) < 1e-9


def test_reduced_dipole_and_density_match_od():
    lam = constants.C_LIGHT / species.RB85.nu_D1
    d2 = species.reduced_dipole_sq(2 * np.pi * 5.75e6, lam, 0.5, 0.5)
    assert abs(d2 / hyperfine.DIPOLE_SQ - 1.0) < 1e-3
    assert abs(species.number_density(species.RB85, 363.15)
               / hyperfine.number_density(363.15) - 1.0) < 1e-6


def test_hf_energies_match_known_splittings():
    assert abs(species.hf_energy_mhz(species.RB85.A_S, 0, 2.5, 0.5, 3)
               - species.hf_energy_mhz(species.RB85.A_S, 0, 2.5, 0.5, 2) - 3035.732) < 0.01
    assert abs(species.hf_energy_mhz(species.RB87.A_S, 0, 1.5, 0.5, 2)
               - species.hf_energy_mhz(species.RB87.A_S, 0, 1.5, 0.5, 1) - 6834.683) < 0.01
    assert abs(species.hf_energy_mhz(species.CS133.A_S, 0, 3.5, 0.5, 4)
               - species.hf_energy_mhz(species.CS133.A_S, 0, 3.5, 0.5, 3) - 9192.632) < 0.01


def test_manifold_line_counts():
    assert len(species.build_manifold(species.RB85, "D2").omega) == 6
    assert len(species.build_manifold(species.RB87, "D2").omega) == 6
    assert len(species.build_manifold(species.CS133, "D2").omega) == 6
    assert len(species.build_manifold(species.RB85, "D1").omega) == 4


def test_decay_branching_sums_and_values():
    man = species.build_manifold(species.RB85, "D1")
    br = {}
    for (frm, to, rate) in man.atom.decay:
        if frm in man.atom.excited:
            br.setdefault(frm, {})[to] = rate / man.gamma
    for d in br.values():
        assert abs(sum(d.values()) - 1.0) < 1e-9
    e2 = man.atom.ground[-1] + 1                      # first excited (Fe=2)
    assert abs(br[e2][0] - 2.0 / 9.0) < 1e-6          # → Fg=2
    assert abs(br[e2][1] - 7.0 / 9.0) < 1e-6          # → Fg=3


def test_cell_type_choice_preserves_boolean_coating_and_recomputes():
    spec = {item.name: item for item in SAS.param_schema()}["paraffin_coated"]
    assert spec.default is False
    assert spec.advanced
    assert spec.label == "Cell type"
    assert spec.choices == (False, True)
    assert spec.choice_labels == {False: "Uncoated", True: "Paraffin coated"}
    assert spec.recompute
    assert GENERIC not in spec.visible_if["species"]


def test_basis_resets_span_the_legacy_thermal_transit_state():
    """Basis-conditioned reloads reproduce any incoherent transit reservoir."""
    gt = 2 * np.pi * 100e3
    bare = species.build_manifold(species.RB85, "D1", transit_rate=0.0)
    thermal = species.build_manifold(species.RB85, "D1", transit_rate=gt)
    pump = species.pump_hamiltonian(bare, 0.35 * bare.gamma)
    deff = bare.omega[0] + bare.gamma * np.array([-1.0, 0.0, 1.0])
    basis = _basis_reset_pump_pops(bare, pump, deff, gt)
    mixed = np.einsum("g,gdl->dl", bare.p_ground, basis)
    expected = _pump_pops(
        core.build_liouvillian(pump, thermal.atom), deff,
        thermal.atom.S_v, thermal.n_levels)
    np.testing.assert_allclose(mixed, expected, rtol=2e-11, atol=2e-12)

    transfer = _coated_ground_transfer(
        bare, basis, deff, np.zeros(1), deff, np.full(deff.size, 1.0 / deff.size))
    assert np.isfinite(transfer).all()
    assert np.all(transfer >= 0.0)
    np.testing.assert_allclose(transfer.sum(axis=1), 1.0,
                               rtol=0.0, atol=2e-15)
    cycle_rate = 2 * np.pi * 100e3
    stationary = _stationary_ground_populations(
        transfer, bare.p_ground, cycle_rate=cycle_rate)
    mapped = np.einsum("sgh,sh->sg", transfer, stationary)
    wall_rate = 1.0 / 25.1e-3
    residual = (cycle_rate * (mapped - stationary)
                + wall_rate * (bare.p_ground - stationary))
    assert np.max(np.abs(residual)) < 2e-10


def test_coated_pump_axis_far_wings_converge_without_edge_clamping():
    man = species.build_manifold(species.RB85, "D1", transit_rate=0.0)
    gamma = man.gamma
    gt = 2 * np.pi * 100e3
    pump = species.pump_hamiltonian(man, 0.5 * gamma)
    scan_detuning = np.array([
        man.omega.min() - 80 * gamma,
        man.omega.mean(),
        man.omega.max() + 80 * gamma,
    ])
    velocity_shift = np.linspace(-60 * gamma, 60 * gamma, 9)
    reached = scan_detuning[:, None] + velocity_shift[None, :]
    z = np.linspace(-2.0, 2.0, velocity_shift.size)
    weights = np.exp(-0.5 * z**2)
    weights /= weights.sum()

    def reservoir(axis):
        basis = _basis_reset_pump_pops(man, pump, axis, gt)
        transfer = _coated_ground_transfer(
            man, basis, axis, scan_detuning, velocity_shift, weights)
        return _stationary_ground_populations(
            transfer, man.p_ground, cycle_rate=gt)

    covered_axis = _pump_detuning_axis(
        man.omega, gamma, (reached.min(), reached.max()))
    padded_axis = _pump_detuning_axis(
        man.omega, gamma,
        (reached.min() - 30 * gamma, reached.max() + 30 * gamma))
    covered = reservoir(covered_axis)
    padded = reservoir(padded_axis)

    assert covered_axis[0] <= reached.min()
    assert covered_axis[-1] >= reached.max()
    np.testing.assert_allclose(covered, padded, rtol=0.0, atol=1e-6)


def test_coated_reservoir_identity_map_returns_thermal_population():
    transfer = np.broadcast_to(np.eye(2), (4, 2, 2)).copy()
    thermal = np.array([5.0 / 12.0, 7.0 / 12.0])
    populations = _stationary_ground_populations(
        transfer, thermal, cycle_rate=2 * np.pi * 100e3)
    np.testing.assert_allclose(populations, np.broadcast_to(thermal, (4, 2)),
                               rtol=0.0, atol=2e-13)
    np.testing.assert_allclose(populations.sum(axis=1), 1.0,
                               rtol=0.0, atol=2e-15)

    zero_cycle = _stationary_ground_populations(
        np.broadcast_to(np.array([[[0.8, 0.1], [0.2, 0.9]]]), (4, 2, 2)),
        thermal, cycle_rate=0.0)
    np.testing.assert_allclose(zero_cycle, np.broadcast_to(thermal, (4, 2)),
                               rtol=0.0, atol=2e-15)


def test_velocity_average_keeps_pump_and_probe_in_the_same_class():
    prepared = np.array([[0.0, 1.0]])
    probe = np.array([[1.0, 0.0]])
    weights = np.array([0.5, 0.5])
    correlated = _velocity_correlated_average(prepared, probe, weights)
    factorized = (prepared @ weights) * (probe @ weights)
    np.testing.assert_array_equal(correlated, np.array([0.0]))
    assert factorized[0] == 0.25


# ---------------------------------------------------- pump off (OD) fidelity
def test_pump_off_closes_against_internal_od_85rb_d1():
    """Pump-off area and peak agree with the independently implemented OD model."""
    raw = SAS.compute(_params(species=RB85_KEY, line="D1", pump_power_mw=0.0,
                              temp_c=90.0, cell_mm=12.5))
    od = ODScheme()
    ro = od.compute({**od.defaults(), "model": "85Rb D1 hyperfine",
                     "temp_c": 90.0, "cell_mm": 12.5, "doppler": "on"})
    int_ratio = _tz(raw["alpha_unit"], raw["scan"]) / _tz(ro["alpha"], ro["scan"])
    peak_ratio = raw["alpha_unit"].max() / ro["alpha"].max()
    assert abs(int_ratio - 1.0) < 1e-3
    assert abs(peak_ratio - 1.0) < 1e-3


def test_paraffin_coating_has_no_direct_pump_off_optical_loss():
    common = dict(species=RB85_KEY, line="D1", pump_power_mw=0.0,
                  weak_probe_profile=LEGACY_WEAK_PROBE,
                  temp_c=45.0, scan_points=401)
    plain = SAS.compute(_params(**common, paraffin_coated=False))
    coated = SAS.compute(_params(**common, paraffin_coated=True))
    np.testing.assert_array_equal(coated["scan"], plain["scan"])
    np.testing.assert_array_equal(coated["alpha_unit"], plain["alpha_unit"])
    assert coated["paraffin_t1_s"] > 0.0


def test_paraffin_population_memory_is_opt_in_and_changes_pumped_sas():
    common = dict(species=RB85_KEY, line="D1", pump_power_mw=0.5,
                  temp_c=45.0, scan_points=401)
    explicit_off = SAS.compute(_params(**common, paraffin_coated=False))
    missing = _params(**common)
    missing.pop("paraffin_coated")
    legacy = SAS.compute(missing)
    coated = SAS.compute(_params(**common, paraffin_coated=True))

    np.testing.assert_array_equal(legacy["alpha_unit"],
                                  explicit_off["alpha_unit"])
    assert np.isfinite(coated["alpha_unit"]).all()
    assert np.all(coated["alpha_unit"] >= 0.0)
    change = np.max(np.abs(coated["alpha_unit"] - explicit_off["alpha_unit"]))
    assert change > 1e-3 * explicit_off["alpha_unit"].max()


def test_paraffin_provenance_is_visible_in_plots_and_headless_export():
    params = _params(species=RB85_KEY, line="D1", pump_power_mw=0.5,
                     paraffin_coated=True, temp_c=45.0, scan_points=401)
    raw = SAS.compute(params)
    headless = SAS.headless_observables(raw, params)
    rendered = SAS.observables(raw, params)
    try:
        detail = headless["optical_readout"]["paraffin_population_memory"]
        assert detail == rendered["optical_readout"]["paraffin_population_memory"]
        assert detail["model"] == "ground-hyperfine populations only"
        assert detail["t1_reference_doi"] == "10.1063/1.4729925"
        assert detail["assumed_cycle_rate_s_1"] > 0.0
        assert detail["optical_throughput_loss_applied"] is False
        assert "reference T1 = 25.1 ms" in rendered["figure"].axes[0].get_title()
        assert any("Gaussian pump beam" in table["markdown"] for table in headless["tables"])
    finally:
        plt.close("all")
    pump_off = dict(params, pump_power_mw=0.0)
    inactive = SAS.headless_observables(SAS.compute(pump_off), pump_off)
    assert inactive["optical_readout"]["paraffin_population_memory"]["status"] == "inactive-pump-off"
    off = dict(params, paraffin_coated=False)
    ordinary = SAS.headless_observables(SAS.compute(off), off)
    assert "paraffin_population_memory" not in ordinary["optical_readout"]


def test_paraffin_checkbox_is_inert_for_generic_toy():
    common = dict(species=GENERIC, transitions="single line", scan_points=401)
    plain = SAS.compute(_params(**common, paraffin_coated=False))
    coated = SAS.compute(_params(**common, paraffin_coated=True))
    np.testing.assert_array_equal(coated["scan"], plain["scan"])
    np.testing.assert_array_equal(coated["alpha_unit"], plain["alpha_unit"])


def test_pump_off_is_smooth_and_7_5():
    p = _params(species=RB85_KEY, line="D1", pump_power_mw=0.0, temp_c=45.0)
    raw = SAS.compute(p)
    x, a = raw["scan"] / (2 * np.pi) / 1e9, raw["alpha_unit"]
    f2 = a[x > 0.5].sum()
    f3 = a[x < -0.5].sum()
    assert 1.36 <= f3 / f2 <= 1.44                    # thermal 7/5 = 1.4
    assert np.abs(np.diff(a, 2)).max() / max(a.max(), 1e-9) < 0.02   # no features

    view = SAS.observables(raw, p, include_figures=False)
    assert view["hero_count"] == 1
    assert [metric["label"] for metric in view["metrics"]] == [
        "Peak absorbance A10", "Peak optical depth tau",
        "Gaussian Doppler FWHM", "Peak phase shift", "Transit γₜ/2π", "Weak-probe line profile",
    ]
    assert view["metrics"][0]["tier"] == "hero"
    broad = next(m for m in view["metrics"] if m["label"] == "Gaussian Doppler FWHM")
    assert "not a measured Voigt" in broad["help"]
    assert "cell temperature" in broad["help"]


# ------------------------------------------------------ pump on (SAS) physics
def test_pump_creates_subdoppler_features():
    _, a_off, _ = _spectrum(species=RB85_KEY, line="D2", pump_power_mw=0.0, temp_c=30.0)
    _, a_on, _ = _spectrum(species=RB85_KEY, line="D2", pump_power_mw=1.5, temp_c=30.0)

    def rough(a):
        return np.abs(np.diff(a, 2)).max() / max(a.max(), 1e-9)
    assert rough(a_on) > 5 * rough(a_off)             # sharp features only with pump
    assert a_on.sum() < a_off.sum()                   # pump reduces total absorption


def test_hyperfine_pumping_enhances_crossover():
    """Crossover transmission rises as the transit rate falls (pumping signature)."""
    co = 1.719                                        # ⁸⁵Rb D2 F=2 (2′×3′) crossover [GHz]
    Tco = []
    for gt in (2000.0, 100.0, 20.0):
        x, a, _ = _spectrum(species=RB85_KEY, line="D2", pump_power_mw=1.5,
                            temp_c=30.0, cell_mm=50.0, transit_khz=gt, od_transit_model="fixed")
        i = int(np.argmin(np.abs(x - co)))
        Tco.append(observables.transmission(a, 0.05)[i])
    assert Tco[0] < Tco[1] < Tco[2]                   # smaller γ_t → stronger crossover
    x, a, raw = _spectrum(species=RB85_KEY, line="D2", pump_power_mw=1.5,
                          temp_c=30.0, cell_mm=50.0)
    Ttr = observables.transmission(a, 0.05)
    dips = [Ttr[int(np.argmin(np.abs(x - gx)))] for gx, _ in raw["markers"] if gx > 1.0]
    assert Ttr[int(np.argmin(np.abs(x - co)))] > max(dips)   # crossover > Lamb dips


def test_natural_rb_overlays_both_isotopes():
    raw = SAS.compute(_params(species="Rb (natural)", line="D2", temp_c=40.0))
    assert len(raw["markers"]) == 12                  # 6 (⁸⁵Rb) + 6 (⁸⁷Rb)
    labels = " ".join(lbl for _, lbl in raw["markers"])
    assert species.RB85.label in labels and species.RB87.label in labels


def test_recommended_defaults_od_and_sas():
    sets = SAS.recommended_defaults(dict(species=CS_KEY, line="D2"))
    assert set(sets) == {"OD default", "SAS default"}
    assert sets["OD default"]["pump_power_mw"] == 0.0          # OD = pump off
    assert sets["SAS default"]["pump_power_mw"] > 0.0          # SAS = pump on
    assert sets["OD default"]["temp_c"] == sets["SAS default"]["temp_c"]   # same cell/T
    d1 = SAS.recommended_defaults(dict(species=CS_KEY, line="D1"))
    assert d1["SAS default"] != sets["SAS default"]            # genuinely per-line


def test_observables_render_species():
    p = _params(species=CS_KEY, line="D2", temp_c=35.0)
    view = SAS.observables(SAS.compute(p), p)
    assert view["figure"] is not None
    figure_views = view["figure_views"]
    assert [item["label"] for item in figure_views] == [
        "Transmission", "Decadic absorbance A10", "Optical depth tau", "Dispersion"
    ]
    assert figure_views[0]["figure"] is view["figure"]
    assert all(len(item["figure"].axes) == 1 for item in figure_views)
    assert figure_views[0]["figure"].axes[0].get_ylabel() == "Transmission"
    assert figure_views[1]["figure"].axes[0].get_ylabel() == (
        "Decadic absorbance A10 = -log10(T)  [dimensionless]")
    assert figure_views[2]["figure"].axes[0].get_ylabel() == (
        "Optical depth tau = -ln(T)  [dimensionless]")
    dispersion_label = figure_views[3]["figure"].axes[0].get_ylabel()
    assert dispersion_label == "Refractive index  n - 1  [ppm]"
    assert dispersion_label.isascii()                 # mathtext layout lock
    assert view["comparison"]["axis_index"] == 0
    assert view["comparison"]["x_unit"] == "GHz"
    assert view["comparison"]["raw_x_unit"] == "Arb. unit"
    assert view["hero_count"] == 1
    labels = [m["label"] for m in view["metrics"]]
    assert labels[:4] == [
        "SAS resolution", "Sub-Doppler FWHM", "Half-height edges", "Samples / FWHM"
    ]
    assert [m["label"] for m in view["metrics"] if m.get("tier") == "hero"] == [
        "SAS resolution"
    ]
    assert _metric_number(view, "Samples / FWHM") < 6.0
    assert _metric_number(view, "Scan-edge distance") > 0.0
    assert "Gaussian Doppler FWHM" in labels
    assert "Doppler FWHM" not in labels
    assert "Buffer Gas Broadening" not in {m["label"] for m in view["metrics"]}


def test_default_underresolved_feature_reports_diagnostics_instead_of_lock_hero():
    from gabes_ui.readout import partition_readout, present_metrics
    p = _params()
    raw = SAS.compute(p)
    x = raw["scan"] / (2 * np.pi) / 1e9
    alpha = raw["alpha_unit"] * p["line_strength"]
    T_trans = observables.transmission(alpha, p["cell_mm"] * 1e-3)
    feature = subdoppler_feature(x, T_trans)

    view = SAS.observables(raw, p, include_figures=False)
    labels = [m["label"] for m in view["metrics"]]
    heroes = [m["label"] for m in view["metrics"] if m.get("tier") == "hero"]

    assert feature.detected and feature.status == "resolution-limited"
    assert heroes == ["SAS resolution"]
    assert "Lock Slope" not in labels and "Lock Detuning" not in labels
    assert {"Sub-Doppler FWHM", "Half-height edges", "Samples / FWHM",
            "Scan-edge distance"}.issubset(labels)
    display = present_metrics(view["metrics"], scheme_name="sas")
    width, = partition_readout(display, hero_count=1)[0]
    assert width["label"] == "Sub-Doppler FWHM"
    assert width["status"]["value"] == feature.status
    assert f"{feature.samples_per_fwhm:.1f} samples/FWHM · minimum 6" == width["delta"]


def test_pump_on_unresolved_feature_makes_status_hero_and_hides_envelope_slope():
    p = _params(pump_power_mw=0.01, temp_c=200.0, cell_mm=200.0)
    view = SAS.headless_observables(SAS.compute(p), p)
    heroes = [m for m in view["metrics"] if m.get("tier") == "hero"]
    labels = [m["label"] for m in view["metrics"]]
    assert [(m["label"], m["value"]) for m in heroes] == [
        ("SAS resolution", "unresolved")
    ]
    assert "Lock Slope" not in labels and "Lock Detuning" not in labels


def test_legacy_subdoppler_wrapper_keeps_nan_nan_for_a_flat_trace():
    x = np.linspace(-1.0, 1.0, 11)
    width, center = narrowest_subdoppler(x, np.ones_like(x))
    assert np.isnan(width) and np.isnan(center)


def test_rb85_d1_fixed_window_4x_8x_readouts_converge_within_five_percent():
    """Reference-only refinement: freeze the baseline window before 4x/8x solves."""
    p = _params(species=RB85_KEY, line="D1")
    p.update(SAS.recommended_defaults(p)["SAS default"])
    baseline_points = int(p["scan_points"])

    def measure(points, search_window=None):
        q = {**p, "scan_points": points}
        raw = SAS.compute(q)
        x = raw["scan"] / (2 * np.pi) / 1e9
        T_trans = observables.transmission(
            raw["alpha_unit"] * q["line_strength"], q["cell_mm"] * 1e-3)
        feature = subdoppler_feature(x, T_trans, search_window=search_window)
        view = SAS.headless_observables(raw, q)
        return x, T_trans, feature, view

    x1, _, feature1, _ = measure(baseline_points)
    assert feature1.status == "resolution-limited"
    assert feature1.detected and feature1.samples_per_fwhm < 6.0
    # Both half-height edges must come from interpolation, not sample snapping.
    assert not np.any(np.isclose(x1, feature1.left_half_height, rtol=0.0, atol=1e-12))
    assert not np.any(np.isclose(x1, feature1.right_half_height, rtol=0.0, atol=1e-12))

    fixed_window = (
        feature1.center - feature1.fwhm,
        feature1.center + feature1.fwhm,
    )
    # Corrected absorption makes the 2x feature span only about 5.96 samples;
    # keep the six-sample resolution gate and compare genuinely resolved grids.
    # (N-1) sets the sample intervals, so these are exactly 4x and 8x density.
    x4, T4, feature4, view4 = measure(4 * (baseline_points - 1) + 1, fixed_window)
    x8, T8, feature8, view8 = measure(8 * (baseline_points - 1) + 1, fixed_window)

    for feature in (feature4, feature8):
        assert feature.resolved
        assert fixed_window[0] <= feature.center <= fixed_window[1]
        assert feature.scan_edge_distance > feature.fwhm
    assert 1.9 <= feature8.samples_per_fwhm / feature4.samples_per_fwhm <= 2.1
    for view in (view4, view8):
        heroes = [m["label"] for m in view["metrics"] if m.get("tier") == "hero"]
        assert heroes == ["Lock Slope"]
        assert next(m["value"] for m in view["metrics"]
                    if m["label"] == "SAS resolution") == "resolved"

    lock4 = _lock_readout_metrics(
        x4, T4, 1000.0, search_window=fixed_window)
    lock8 = _lock_readout_metrics(
        x8, T8, 1000.0, search_window=fixed_window)
    slope4 = float(lock4[0]["value"].split()[0])
    slope8 = float(lock8[0]["value"].split()[0])

    assert abs(feature8.fwhm - feature4.fwhm) / feature8.fwhm <= 0.05
    assert abs(slope8 - slope4) / slope8 <= 0.05


def test_mode_and_buffer_pressure_control_metric_hierarchy():
    for atom in (RB85_KEY, GENERIC):
        for pump_power in (0.0, 0.5):
            for pressure in (0.0, 1.0):
                p = _params(
                    species=atom,
                    pump_power_mw=pump_power,
                    ne_pressure_torr=pressure,
                    scan_points=401,
                )
                view = SAS.headless_observables(SAS.compute(p), p)
                labels = [metric["label"] for metric in view["metrics"]]
                heroes = [
                    metric["label"] for metric in view["metrics"]
                    if metric.get("tier") == "hero"
                ]

                assert view["hero_count"] == 1
                assert "Gaussian Doppler FWHM" in labels
                assert "Doppler FWHM" not in labels
                if pump_power > 0.0:
                    assert heroes == ["SAS resolution"]
                    assert labels[0] == "SAS resolution"
                    assert not any(label.startswith("Lock ") for label in labels)
                else:
                    assert heroes == ["Peak absorbance A10"]
                    assert labels[0] == "Peak absorbance A10"
                    assert not any(label.startswith("Lock ") for label in labels)

                if pressure > 0.0:
                    assert labels[-1] == "Buffer Gas Broadening"
                    assert _metric_number(view, "Buffer Gas Broadening") > 0.0
                else:
                    assert "Buffer Gas Broadening" not in labels


# -------------------------------------------------------------- generic mode
def test_generic_lamb_dip_and_crossover():
    raw = SAS.compute(_params(species=GENERIC, transitions="single line", pump_power_mw=1.0))
    x = raw["scan"] / (2 * np.pi) / 1e6
    a = raw["alpha_unit"]
    ic, ish = int(np.argmin(np.abs(x))), int(np.argmin(np.abs(x - 15 * GMHZ)))
    assert a[ic] < 0.7 * a[ish]                       # sub-Doppler Lamb dip

    p2 = _params(species=GENERIC, transitions="two lines (crossover)",
                 splitting=60.0, pump_power_mw=1.0)
    raw2 = SAS.compute(p2)
    x2, a2 = raw2["scan"] / (2 * np.pi) / 1e6, raw2["alpha_unit"]
    assert a2[int(np.argmin(np.abs(x2)))] < a2[int(np.argmin(np.abs(x2 - 8 * GMHZ)))]

    # This default grid does not resolve a local discriminator.  The broad
    # Doppler-envelope flank must not be substituted as a lock slope.
    rendered = SAS.observables(raw2, p2)
    assert [item["label"] for item in rendered["figure_views"]] == [
        "Transmission", "Decadic absorbance A10", "Optical depth tau", "Dispersion"
    ]
    assert rendered["figure_views"][0]["figure"] is rendered["figure"]
    view2 = SAS.observables(raw2, p2, include_figures=False)
    assert view2["figure_views"] == []
    assert view2["comparison"]["x_unit"] == "MHz"
    assert view2["hero_count"] == 1
    labels = [m["label"] for m in view2["metrics"]]
    heroes = [m["label"] for m in view2["metrics"] if m.get("tier") == "hero"]
    assert labels[0] == "SAS resolution"
    assert heroes == ["SAS resolution"]
    assert not any(label.startswith("Lock ") for label in labels)


# ------------------------------------------------- dispersion (Re chi) layer
def _voigt_reference(scan, iso, line, T_density, T_doppler):
    """Independent Faddeeva reference for both weak-probe quadratures.

    At pump = 0 the velocity-resolved population difference is 1, so the
    scheme's explicit velocity quadrature must reproduce the analytic complex
    Voigt profile  P(δ) = w((δ + i·hwhm)/(σ√2)) / (σ√(2π)):  Re P is the
    unit-area absorption profile and Im P its Kramers-Kronig partner.
    """
    from scipy.special import wofz

    N = species.number_density(iso, T_density)
    man = species.build_manifold(iso, line)
    k = man.k_vec
    hwhm = (man.gamma + species.self_broadening(iso, N)) / 2.0
    sigma = k * np.sqrt(constants.KB * T_doppler / iso.mass)
    A = species.line_integrated_alpha(iso, line=line, N=N)
    ng = len(man.Fg)
    alpha = np.zeros(scan.size)
    chi_real = np.zeros(scan.size)
    for t in range(man.omega.size):
        strength = A[(man.Fg[man.g_idx[t]], man.Fe[man.e_idx[t] - ng])]
        profile = wofz((scan - man.omega[t] + 1j * hwhm) / (sigma * np.sqrt(2.0)))
        profile /= sigma * np.sqrt(2.0 * np.pi)
        alpha += strength * profile.real
        chi_real -= (strength / k) * profile.imag
    return alpha, chi_real


def test_legacy_velocity_sum_matches_independent_voigt_reference_at_zero_pump():
    """Check both quadratures of the discrete pump-solver limit."""
    for temp_c in (25.0, 90.0):
        p = _params(species=RB85_KEY, line="D1", pump_power_mw=0.0,
                    temp_c=temp_c, scan_points=1201, weak_probe_profile=LEGACY_WEAK_PROBE)
        raw = SAS.compute(p)
        a_ref, chi_ref = _voigt_reference(
            raw["scan"], species.RB85, "D1", temp_c + 273.15, temp_c + 273.15)
        assert np.abs(raw["alpha_unit"] - a_ref).max() / a_ref.max() < 1e-3
        assert (np.abs(raw["chi_real_unit"] - chi_ref).max()
                / np.abs(chi_ref).max()) < 1e-3


@pytest.mark.parametrize("line", ["D1", "D2"])
@pytest.mark.parametrize("medium", [
    {"species": "Rb (natural)"},
    {"species": RB85_KEY},
    {"species": RB87_KEY},
    {"species": "Rb (natural)", "rb_composition": "Custom", "rb85_fraction": 0.36},
], ids=["natural", "rb85", "rb87", "custom"])
def test_default_weak_probe_uses_exact_maxwell_voigt(line, medium, monkeypatch):
    def unexpected_grid(*args, **kwargs):
        raise AssertionError("Automatic weak-probe OD should not allocate a velocity grid")

    monkeypatch.setattr(doppler, "velocity_grid", unexpected_grid)
    params = _params(**medium, line=line, pump_power_mw=0.0, scan_points=401)
    assert params["weak_probe_profile"] == AUTO_WEAK_PROBE
    exact = SAS.compute(dict(params, weak_probe_profile=EXACT_WEAK_PROBE))
    missing = {key: value for key, value in params.items() if key != "weak_probe_profile"}
    for settings in (params, missing):
        raw = SAS.compute(settings)
        for key in ("scan", "alpha_unit", "chi_real_unit"):
            np.testing.assert_array_equal(raw[key], exact[key])
        assert raw["probe_model"] == GAUSSIAN_TRANSIT_NTOTAL_MODEL
        profile = raw["weak_probe_profile"]
        assert profile["requested"] == AUTO_WEAK_PROBE
        assert profile["applied"] == EXACT_WEAK_PROBE
        assert profile["status"] == "active"
        readout = SAS.headless_observables(raw, settings)["optical_readout"]
        assert readout["weak_probe_profile"] == profile


@pytest.mark.parametrize(("model_set", "transit_fwhm", "model_id"), [
    ("pre_d20", 0.0, "weak_probe_exact_maxwell_voigt"),
    ("d20", 2.0, "od_weak_exact_voigt_transit_v1"),
])
def test_exact_voigt_mode_preserves_species_axes_and_both_quadratures(
        monkeypatch, model_set, transit_fwhm, model_id):
    """Closed-form check; d20 adds twice the transit rate to the FWHM (U1)."""
    from scipy.special import wofz

    def unexpected_grid(*args, **kwargs):
        raise AssertionError("Exact weak-probe OD should not allocate a velocity grid")

    monkeypatch.setattr(doppler, "velocity_grid", unexpected_grid)
    scan = 2 * np.pi * np.array([1.1e10, -3.0e9, 0.0, 0.0, 5.1e9, -1.1e10])
    for line in ("D1", "D2"):
        p = _params(species="Rb (natural)", line=line, pump_power_mw=0.0,
                    temp_c=90.0, constrain_doppler_temp=False, doppler_temp_c=125.0,
                    rb_composition="Custom", rb85_fraction=0.36,
                    weak_probe_profile=EXACT_WEAK_PROBE, od_model=model_set)
        raw = SAS._compute_species(p, scan_rad_s=scan, extra_homogeneous_fwhm_hz=2.0e6)
        transit = transit_fwhm * 2 * np.pi * p["transit_khz"] * 1e3
        expected_alpha = np.zeros_like(scan)
        expected_chi = np.zeros_like(scan)
        reference = species.RB85.line(line)[1]
        for isotope, fraction in ((species.RB85, 0.36), (species.RB87, 1.0 - 0.36)):
            m = species.build_manifold(isotope, line)
            density = (fraction * species.number_density(isotope, 363.15)
                       * (363.15 / 398.15))
            gamma = m.gamma + species.self_broadening(isotope, density) + 2 * np.pi * 2.0e6 + transit
            sigma = m.k_vec * np.sqrt(constants.KB * 398.15 / isotope.mass)
            shift = 2 * np.pi * (m.nu0 - reference)
            areas = species.line_integrated_alpha(isotope, line, density)
            for center, g, e in zip(m.omega, m.g_idx, m.e_idx, strict=True):
                area = areas[m.Fg[g], m.Fe[e - len(m.Fg)]]
                normal = sigma * np.sqrt(2 * np.pi)
                profile = wofz((scan - shift - center + 0.5j * gamma)
                               / (sigma * np.sqrt(2))) / normal
                expected_alpha += area * profile.real
                expected_chi -= area * profile.imag / m.k_vec
        np.testing.assert_array_equal(raw["scan"], scan)
        np.testing.assert_allclose(raw["alpha_unit"], expected_alpha, rtol=4e-10)
        np.testing.assert_allclose(raw["chi_real_unit"], expected_chi, rtol=4e-10)
        assert raw["chi_real_unit"][0] < 0 < raw["chi_real_unit"][-1]
        assert raw["probe_model"] == model_id
        view = SAS.headless_observables(raw, p)["optical_readout"]
        assert view["weak_probe_profile"]["applied"] == EXACT_WEAK_PROBE
        assert view["weak_probe_profile"]["status"] == "active"
        np.testing.assert_allclose(view["transmission"],
                                   np.exp(-expected_alpha * p["cell_mm"] * 1e-3),
                                   rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("changes", [
    {"probe_power_mw": 0.002},
    {"paraffin_coated": True},
    {"ne_pressure_torr": 2.0},
    {"cell_propagation": "Segmented reference"},
    {"optical_collision_model": collisions.REFERENCE_COLLISIONS},
    {"species": CS_KEY},
    {"species": GENERIC},
], ids=["finite-probe", "coated", "neon", "axial", "measured-ne", "cs", "generic"])
def test_ineligible_exact_voigt_is_reported_but_automatic_falls_back_quietly(changes):
    params = _params(**{"pump_power_mw": 0.0, "scan_points": 401, "od_transit_model": "fixed", **changes})
    legacy = SAS.compute(dict(params, weak_probe_profile=LEGACY_WEAK_PROBE))
    automatic = SAS.compute(params)
    exact = SAS.compute(dict(params, weak_probe_profile=EXACT_WEAK_PROBE))
    assert "weak_probe_profile" not in legacy
    assert "weak_probe_profile" not in automatic
    assert "weak_probe_profile" not in SAS.headless_observables(
        automatic, params)["optical_readout"]
    profile = exact["weak_probe_profile"]
    assert profile["applied"] == LEGACY_WEAK_PROBE
    assert profile["status"] == "inactive"
    assert profile["scope"]
    assert SAS.headless_observables(exact, params)["optical_readout"]["weak_probe_profile"] == profile
    for raw in (automatic, exact):
        assert raw.get("probe_model") == legacy.get("probe_model")
        for key in ("scan", "alpha_unit", "chi_real_unit"):
            np.testing.assert_array_equal(raw[key], legacy[key])


def test_pumped_velocity_sum_tends_to_explicit_legacy_at_zero_pump():
    params = _params(line="D1", pump_power_mw=0.0, scan_points=401, od_transit_model="fixed")
    legacy = SAS.compute(dict(params, weak_probe_profile=LEGACY_WEAK_PROBE))
    exact = SAS.compute(params)
    with core.blas_single_thread():
        pumped = SAS.compute(dict(params, pump_power_mw=1e-8,
                                  weak_probe_profile=LEGACY_WEAK_PROBE))
    assert legacy["probe_model"] == pumped["probe_model"] == "weak_probe_grid_ntotal_v1"
    np.testing.assert_array_equal(pumped["scan"], legacy["scan"])
    np.testing.assert_array_equal(exact["scan"], legacy["scan"])
    for key in ("alpha_unit", "chi_real_unit"):
        scale = np.max(np.abs(legacy[key]))
        assert np.max(np.abs(pumped[key] - legacy[key])) < 1e-6 * scale
        assert np.max(np.abs(pumped[key] - exact[key])) > 1e-5 * scale


def test_automatic_pumped_sas_is_continuous_at_hot_rb87_window_boundary():
    params = dict(SAS.defaults(), species=species.RB87.label, line="D2",
                  temp_c=90.0, cell_mm=75.0, scan_points=1201, pump_power_mw=0.0)
    off = SAS.compute(params)
    pumped_params = dict(params, pump_power_mw=1e-10)
    with core.blas_single_thread():
        on = SAS.compute(pumped_params)
        legacy = SAS.compute(dict(pumped_params, weak_probe_profile=LEGACY_WEAK_PROBE))
        explicit_exact = SAS.compute(dict(pumped_params, weak_probe_profile=EXACT_WEAK_PROBE))
        bare = SAS.compute({k: v for k, v in pumped_params.items() if k != "weak_probe_profile"})

    def transmission(raw, conditions):
        return SAS.headless_observables(raw, conditions)["optical_readout"]["transmission"]

    np.testing.assert_array_equal(on["scan"], off["scan"])
    before = transmission(off, params)
    after = transmission(on, pumped_params)
    np.testing.assert_allclose(after, before, rtol=0.0, atol=1e-6)
    assert np.max(np.abs(transmission(legacy, pumped_params) - before)) > 0.05
    assert on["weak_probe_profile"]["applied"] == PUMPED_MAXWELL
    assert explicit_exact["weak_probe_profile"]["status"] == "inactive"
    for key in ("alpha_unit", "chi_real_unit"):
        np.testing.assert_array_equal(explicit_exact[key], legacy[key])
        np.testing.assert_array_equal(bare[key], legacy[key])


def test_weak_probe_quadrature_ratio_fixes_the_dispersion_sign():
    """Homogeneous limit: Re χ / Im χ = −δ/hwhm in the GABES χ convention.

    The species path writes that partner analytically; the OBE steady state is
    the independent check that its sign and width convention are right.
    """
    two = atoms.two_level(gamma=G)
    rabi = 1e-4 * G
    H = np.zeros((2, 2), dtype=complex)
    H[0, 1] = H[1, 0] = rabi / 2
    detuning = G * np.array([-8.0, -3.0, -0.7, 0.7, 3.0, 8.0])
    rho = core.steady_state_batched(
        core.build_liouvillian(H, two), detuning, two.S_v, 2)
    chi = observables.chi_phys(rho[:, 1, 0] / rabi, 1e17, line_strength=1.0)
    np.testing.assert_allclose(np.real(chi) / np.imag(chi),
                               -detuning / (G / 2.0), rtol=2e-8)
    assert np.real(chi)[0] > 0.0                      # n > 1 below resonance
    assert np.real(chi)[-1] < 0.0


def test_dispersion_sign_and_zero_crossing_around_the_lines():
    raw = SAS.compute(_params(species=RB85_KEY, line="D1", pump_power_mw=0.0,
                              temp_c=25.0, scan_points=2001))
    x = raw["scan"] / (2 * np.pi) / 1e9
    chi_real = raw["chi_real_unit"]
    lowest = min(gx for gx, _ in raw["markers"])
    highest = max(gx for gx, _ in raw["markers"])
    assert chi_real[int(np.argmin(np.abs(x - (lowest - 0.35))))] > 0.0
    assert chi_real[int(np.argmin(np.abs(x - (highest + 0.35))))] < 0.0
    inside = (x > lowest) & (x < highest)
    assert np.any(np.diff(np.sign(chi_real[inside])) != 0)   # crosses through


def test_dispersion_follows_the_pumped_populations():
    """Sub-Doppler structure must appear in Re χ too, not only in α."""
    def roughness(y):
        return np.abs(np.diff(y, 2)).max() / max(np.abs(y).max(), 1e-30)

    common = dict(species=RB85_KEY, line="D2", temp_c=30.0, scan_points=1401)
    off = SAS.compute(_params(**common, pump_power_mw=0.0))
    on = SAS.compute(_params(**common, pump_power_mw=1.5))
    assert roughness(on["chi_real_unit"]) > 5 * roughness(off["chi_real_unit"])
    # same velocity-resolved population difference: both quadratures respond
    assert roughness(on["alpha_unit"]) > 5 * roughness(off["alpha_unit"])


def test_line_strength_scales_both_quadratures_and_phase_metric():
    p = _params(species=RB85_KEY, line="D1", pump_power_mw=0.0, temp_c=60.0,
                cell_mm=10.0, scan_points=801)
    raw = SAS.compute(p)
    scaled = {**p, "line_strength": 0.5}
    view = SAS.observables(raw, scaled, include_figures=False)
    phase = observables.single_pass_phase(
        0.5 * raw["chi_real_unit"], raw["k_vec"], scaled["cell_mm"] * 1e-3)
    metric = next(m for m in view["metrics"] if m["label"] == "Peak phase shift")
    assert metric["value"].endswith("mrad")           # below 1 rad here
    assert abs(float(metric["value"].split()[0])
               - np.abs(phase).max() * 1e3) < 0.05
    full = SAS.observables(raw, p, include_figures=False)
    # Both readouts are rounded to 0.1 mrad: |round(2x) - 2 round(x)| <= 0.15.
    assert abs(_metric_number(full, "Peak phase shift")
               - 2.0 * _metric_number(view, "Peak phase shift")) <= 0.15 + 1e-9

    # A thick, hot cell leaves the mrad scale; the unit switches with it.
    thick = _params(species=RB85_KEY, line="D1", pump_power_mw=0.0, temp_c=120.0,
                    cell_mm=100.0, scan_points=801)
    thick_view = SAS.observables(SAS.compute(thick), thick, include_figures=False)
    thick_metric = next(m for m in thick_view["metrics"]
                        if m["label"] == "Peak phase shift")
    assert thick_metric["value"].endswith("rad")
    assert not thick_metric["value"].endswith("mrad")
    assert float(thick_metric["value"].split()[0]) >= 1.0
    assert "not a group delay" in thick_metric["help"]


def test_observables_survive_a_raw_dict_without_the_dispersion_key():
    """Legacy cached results keep rendering; they just lose the extra view."""
    p = _params(species=RB85_KEY, line="D1", pump_power_mw=0.0, temp_c=45.0,
                scan_points=401)
    raw = SAS.compute(p)
    legacy = {key: value for key, value in raw.items()
              if key not in ("chi_real_unit", "k_vec")}
    view = SAS.observables(raw, p)
    legacy_view = SAS.observables(legacy, p)
    assert [item["label"] for item in view["figure_views"]][-1] == "Dispersion"
    assert [item["label"] for item in legacy_view["figure_views"]] == [
        "Transmission", "Decadic absorbance A10", "Optical depth tau"
    ]
    assert "Peak phase shift" not in {m["label"] for m in legacy_view["metrics"]}


# ---------------------------------------------- density / Doppler temperature
def test_doppler_temperature_is_tied_by_default():
    common = dict(species=RB85_KEY, line="D1", pump_power_mw=0.5, temp_c=60.0,
                  scan_points=401)
    default = SAS.compute(_params(**common))
    explicit = SAS.compute(_params(**common, constrain_doppler_temp=True,
                                   doppler_temp_c=140.0))
    released_same = SAS.compute(_params(**common, constrain_doppler_temp=False,
                                        doppler_temp_c=60.0))
    legacy = _params(**common)
    for key in ("constrain_doppler_temp", "doppler_temp_c"):
        legacy.pop(key)
    legacy_raw = SAS.compute(legacy)

    for other in (explicit, released_same, legacy_raw):
        np.testing.assert_array_equal(other["alpha_unit"], default["alpha_unit"])
        np.testing.assert_array_equal(other["chi_real_unit"],
                                      default["chi_real_unit"])
    assert default["doppler_temp_tied"] and default["density_temp_c"] == 60.0
    assert not released_same["doppler_temp_tied"]


def test_released_doppler_temperature_sets_width_and_ideal_gas_density():
    common = dict(species=RB85_KEY, line="D1", pump_power_mw=0.0, temp_c=60.0,
                  constrain_doppler_temp=False, scan_points=2001)
    cold = SAS.compute(_params(**common, doppler_temp_c=60.0))
    hot = SAS.compute(_params(**common, doppler_temp_c=140.0))

    # Doppler width follows only the released temperature ...
    expected = np.sqrt((140.0 + 273.15) / (60.0 + 273.15))
    assert abs(hot["dopp_fwhm"] / cold["dopp_fwhm"] - expected) < 1e-6
    # ... and the cold spot fixes the pressure, so the beam-path density (the
    # integrated absorption) is the ideal gas n_sat(T_cold)*T_cold/T_Doppler.
    area_cold = _tz(cold["alpha_unit"], cold["scan"])
    area_hot = _tz(hot["alpha_unit"], hot["scan"])
    ideal_gas = (60.0 + 273.15) / (140.0 + 273.15)
    assert abs(area_hot / area_cold / ideal_gas - 1.0) < 2e-3
    assert hot["alpha_unit"].max() < cold["alpha_unit"].max()

    # The mirror case: density temperature alone moves the area, not the width.
    base = SAS.compute(_params(**common, doppler_temp_c=100.0))
    denser = SAS.compute(_params(**{**common, "temp_c": 80.0},
                                 doppler_temp_c=100.0))
    assert abs(denser["dopp_fwhm"] / base["dopp_fwhm"] - 1.0) < 1e-12
    assert _tz(denser["alpha_unit"], denser["scan"]) > 2.0 * _tz(base["alpha_unit"], base["scan"])
    # User decision 2026-11-18: a beam path colder than the cold spot is rejected.
    with pytest.raises(CellTemperatureError):
        SAS.compute(_params(**{**common, "temp_c": 80.0}, doppler_temp_c=60.0))


def test_released_temperature_is_reported_and_labelled():
    p = _params(species=RB85_KEY, line="D1", pump_power_mw=0.0, temp_c=60.0,
                constrain_doppler_temp=False, doppler_temp_c=140.0,
                scan_points=401)
    view = SAS.observables(SAS.compute(p), p, include_figures=False)
    by_label = {m["label"]: m for m in view["metrics"]}
    assert by_label["Doppler-width temperature"]["value"].startswith("140")
    assert "60 °C" in by_label["Doppler-width temperature"]["help"]
    assert "Doppler-width temperature" in by_label["Gaussian Doppler FWHM"]["help"]

    tied = _params(species=RB85_KEY, line="D1", pump_power_mw=0.0, temp_c=60.0,
                   scan_points=401)
    tied_view = SAS.observables(SAS.compute(tied), tied, include_figures=False)
    assert "Doppler-width temperature" not in {
        m["label"] for m in tied_view["metrics"]}


def test_doppler_temperature_schema_is_advanced_and_gated():
    specs = {item.name: item for item in SAS.param_schema()}
    tie = specs["constrain_doppler_temp"]
    released = specs["doppler_temp_c"]
    assert tie.default is True and tie.control == "checkbox" and tie.advanced
    assert released.advanced and released.visible_if == {
        "constrain_doppler_temp": False}
    assert tie.advanced_group == released.advanced_group == "Cell temperatures"
    assert tie.recompute and released.recompute


@pytest.mark.parametrize("pure_rb85", [False, True])
def test_quantitative_export_requires_independent_sas_grid_convergence(pure_rb85, monkeypatch):
    import json

    from gabes_ui.export import build_export_payload

    params = _params(od_transit_model="fixed")
    if pure_rb85:
        params.update(species=RB85_KEY, line="D1")
        params.update(SAS.recommended_defaults(params)["SAS default"])
    compute = SAS.compute
    points = []

    def trace_compute(condition):
        points.append(condition["scan_points"])
        return compute(condition)

    raw = compute(params)
    monkeypatch.setattr(SAS, "compute", trace_compute)
    view = SAS.headless_observables(raw, params)
    assert [m["label"] for m in view["metrics"] if m.get("tier") == "hero"] == ["SAS resolution"]
    args = dict(scheme=SAS, raw=raw, params=params, view=view, plot_payloads=[],
                comparison_payload=None, cache_version=SAS.cache_version,
                readout_cache_version="test")
    initial = build_export_payload(**args)
    assert points == []
    assert "quantitative_subdoppler" not in initial["view"]["optical_readout"]

    result = build_export_payload(**args, include_quantitative=True)
    json.dumps(result, allow_nan=False)
    assert points == [4001, 8001]
    optical = result["view"]["optical_readout"]
    quantitative = optical["quantitative_subdoppler"]
    assert "quantitative_subdoppler" not in view["optical_readout"]
    assert [check["points"] for check in quantitative["checks"]] == points
    assert quantitative["coarse_status"] == "resolution-limited"
    errors = quantitative["comparison"]["flank_slope_relative_errors"]
    if pure_rb85:
        assert quantitative["status"] == "converged"
        # D20 default (M2b, U3): pre_d20 gave 14.702 MHz and 0.05065 /MHz.
        assert quantitative["linewidth_mhz"] == pytest.approx(14.774, rel=.01)
        assert quantitative["lock_slope_per_mhz"] == pytest.approx(.04993, rel=.01)
        assert max(errors) <= .05
    else:
        assert max(errors) > .05
        assert quantitative["status"] == "unresolved"
        assert quantitative["linewidth_mhz"] is None
        assert quantitative["lock_slope_per_mhz"] is None


def test_quantitative_export_rejects_overlapping_discriminators(monkeypatch):
    def compute(condition):
        x = np.linspace(-45.,45.,condition["scan_points"])
        center = .17
        width = .3
        signal = .8 + .002*x
        for shift in (-center, center):
            signal -= .15 * np.exp(-4*np.log(2)*((x-shift)/width)**2)
        return dict(scan=x * 2*np.pi*1e6, mode="generic", alpha_unit=-np.log(signal))

    monkeypatch.setattr(SAS, "compute", compute)
    params = _params(pump_power_mw=1.0, line_strength=1.0, cell_mm=1000.0)
    displayed = dict(x=np.linspace(-45.,45.,1401), x_unit="MHz",
                     resolution=dict(status="resolved", center_mhz=0., width_mhz=.6, polarity=-1))
    result = SAS.quantitative_export(params, displayed)
    assert result["status"] == "unresolved"
    assert result["linewidth_mhz"] is None and result["lock_slope_per_mhz"] is None
    assert all("Competing" in check["reason"] for check in result["checks"])


def test_pumped_maxwell_with_no_pump_keeps_only_the_exact_background():
    """If the solve finds no pump while the profile chose the correction, W - 1 = 0."""
    params = _params(species=RB85_KEY, line="D1", probe_power_uw=0.0, scan_points=401,
                     weak_probe_profile=AUTO_WEAK_PROBE)
    off = SAS.compute(dict(params, pump_power_mw=0.0))
    with patch("gabes.species.pump_rabi_from_power", return_value=0.0):
        on = SAS.compute(dict(params, pump_power_mw=0.5))
    assert on["weak_probe_profile"]["applied"] == PUMPED_MAXWELL
    for key in ("alpha_unit", "chi_real_unit"):
        np.testing.assert_allclose(on[key], off[key], rtol=1e-12,
                                   atol=1e-12 * np.max(np.abs(off[key])))


def test_spline_population_sums_weight_every_reservoir_source():
    """The NumPy spline path, its chunked form and the kernel share one source weighting."""
    from scipy.interpolate import CubicSpline
    from gabes import kernels
    from gabes.schemes.sas import _chunked_pumped_velocity_sums, _velocity_sums

    rng = np.random.default_rng(7)
    axis = np.linspace(-40.0, 40.0, 161) * G
    shape = np.exp(-(axis / (6.0 * G)) ** 2)
    tables = np.stack([np.stack([0.5 - 0.3 * shape, 0.1 * shape, 0.4 - 0.2 * shape]),
                       np.stack([0.5 + 0.2 * shape, 0.05 * shape, 0.4 + 0.1 * shape])])
    detuning = np.linspace(-5.0, 5.0, 5) * G
    kv = np.linspace(-20.0, 20.0, 40001) * G
    weights = np.exp(-(kv / (8.0 * G)) ** 2)
    weights /= weights.sum()
    reservoir = rng.uniform(0.2, 0.8, size=(detuning.size, 2))
    reservoir /= reservoir.sum(axis=1, keepdims=True)
    args = (detuning, kv, weights, np.array([0.0, 3.0 * G]), 0.5 * G, [0, 2], [1, 1],
            np.array([0.5, 0.4]))
    options = dict(axis=axis, tables=tables, reservoir=reservoir,
                   population_spline=CubicSpline(axis, tables, axis=-1), population_delta=True)
    whole = _velocity_sums(*args, **options)
    chunked = _chunked_pumped_velocity_sums(*args, **options)
    source0 = _velocity_sums(*args, **dict(options, reservoir=None))
    for got, want in zip(chunked, whole):
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-15)
    assert np.max(np.abs(whole[0] - source0[0])) > 0.1 * np.max(np.abs(source0[0]))
    if kernels.available():
        compiled = kernels.sas_velocity_sums(*args, **options)
        for got, want in zip(compiled[:2], whole[:2]):
            np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-12)


# --- B3 · pump-state table coverage (product review DAG S0) ------------------
#
# Reference: the same scheme with the pump-state table replaced by an
# independent axis (np.arange, half-step phase offset) that covers the whole
# scan plus the thermal velocity span. Interpolation is the only difference
# where the production table already covers the requested detunings; the
# half-step phase shift alone moves values by up to ~3e-7 relative.

def _covering_pump_axis(width):
    def axis(omega, gamma_eff, covered_detunings=None, **_ignored):
        step = gamma_eff / 8.0
        lo, hi = float(np.min(omega)) - width, float(np.max(omega)) + width
        return np.arange(lo + 0.5 * step, hi + step, step)
    return axis


def _pump_table_reference(params):
    raw = SAS.compute(params)
    span = float(np.max(np.abs(raw["scan"])))
    with patch("gabes.schemes.sas._pump_detuning_axis",
               _covering_pump_axis(span + 2 * np.pi * 1.5e9)):
        reference = SAS.compute(params)
    return raw, reference


_PUMP_TABLE_CASES = {
    "rb85_legacy_zero_probe": dict(
        species=RB85_KEY, line="D1", temp_c=40.0, pump_power_mw=0.5,
        probe_power_uw=0.0, scan_points=101, weak_probe_profile=LEGACY_WEAK_PROBE),
    "rb85_automatic_finite_probe": dict(
        species=RB85_KEY, line="D1", temp_c=40.0, pump_power_mw=0.5,
        probe_power_uw=10.0, scan_points=101),
    "cs_automatic_zero_probe": dict(
        species=CS_KEY, line="D1", temp_c=40.0, pump_power_mw=0.5,
        probe_power_uw=0.0, scan_points=101),
}


@pytest.mark.parametrize("case", sorted(_PUMP_TABLE_CASES))
def test_pump_table_interior_matches_covering_reference(case):
    raw, reference = _pump_table_reference(_params(**_PUMP_TABLE_CASES[case]))
    scan_mhz = raw["scan"] / (2 * np.pi * 1e6)
    # Re χ collects far velocity classes, so "interior" is the band whose
    # whole thermal reach stays inside the legacy table.
    interior = np.abs(scan_mhz) < 300.0
    assert interior.sum() >= 5
    for key in ("alpha_unit", "chi_real_unit"):
        scale = np.max(np.abs(reference[key]))
        np.testing.assert_allclose(raw[key][interior], reference[key][interior],
                                   rtol=1e-5, atol=1e-6 * scale)


@pytest.mark.parametrize("case", sorted(_PUMP_TABLE_CASES))
def test_pump_table_wings_match_covering_reference(case):
    raw, reference = _pump_table_reference(_params(**_PUMP_TABLE_CASES[case]))
    # Off resonance the table phase is irrelevant at 1e-5; on the narrow Cs
    # resonances the Γ_eff/8 node spacing itself sets a ~2e-4 interpolation
    # spread between the two phases, unchanged by coverage.
    off_resonance = reference["alpha_unit"] < 0.01 * np.max(reference["alpha_unit"])
    assert off_resonance[:5].all() and off_resonance[-5:].all()
    for key in ("alpha_unit", "chi_real_unit"):
        scale = np.max(np.abs(reference[key]))
        np.testing.assert_allclose(raw[key][off_resonance],
                                   reference[key][off_resonance],
                                   rtol=1e-5, atol=1e-9 * scale)
        np.testing.assert_allclose(raw[key], reference[key], rtol=5e-4,
                                   atol=1e-6 * scale)


def test_rb85_legacy_and_cs_wing_counterexamples_from_track_b():
    # Former clamped values: 1.147446 and 0.546527 /m (−24.05 %, −34.33 %).
    for case, where_mhz, covered in (
        ("rb85_legacy_zero_probe", 2471.861, 1.510813),
        # Steck rev. 2.3.4 Cs widths/HF (pre-G1b: 0.832292).
        ("cs_automatic_zero_probe", 6194.859, 0.835455),
    ):
        raw = SAS.compute(_params(**_PUMP_TABLE_CASES[case]))
        index = int(np.argmin(np.abs(raw["scan"] / (2 * np.pi * 1e6) - where_mhz)))
        assert raw["alpha_unit"][index] == pytest.approx(covered, rel=1e-5)


def test_extended_pump_axis_keeps_core_step_and_phase():
    man = species.build_manifold(species.RB85, "D1", transit_rate=0.0)
    gamma = man.gamma
    lines = (man.omega.min(), man.omega.max())
    core = _pump_detuning_axis(man.omega, gamma, lines, extend_core_grid=True)
    assert core[0] == pytest.approx(lines[0] - 14 * gamma)
    assert core[-1] == pytest.approx(lines[1] + 14 * gamma)
    span = (core[0] - 1234.5 * gamma, core[-1] + 987.25 * gamma)
    extended = _pump_detuning_axis(man.omega, gamma, span, extend_core_grid=True)
    start = int(np.argmin(np.abs(extended - core[0])))
    np.testing.assert_array_equal(extended[start:start + core.size], core)
    np.testing.assert_allclose(np.diff(extended), core[1] - core[0], rtol=1e-9)
    assert extended[0] <= span[0] < extended[1]
    assert extended[-2] < span[1] <= extended[-1]
    inside = _pump_detuning_axis(man.omega, gamma, (core[1], core[-2]),
                                 extend_core_grid=True)
    np.testing.assert_array_equal(inside, core)


def test_pathological_pump_span_is_rejected_before_solving():
    man = species.build_manifold(species.RB85, "D1", transit_rate=0.0)
    for extend in (True, False):
        with pytest.raises(ValueError, match="Pump-state table would need"):
            _pump_detuning_axis(man.omega, man.gamma, (-1e15, 1e15),
                                extend_core_grid=extend)


def test_pump_table_has_no_clamped_option():
    # The ±14Γ_eff-only table is retired: the coverage span is required.
    man = species.build_manifold(species.RB85, "D1", transit_rate=0.0)
    with pytest.raises(TypeError):
        _pump_detuning_axis(man.omega, man.gamma)


@pytest.mark.parametrize("case", ["rb85_legacy_zero_probe", "cs_automatic_zero_probe"])
def test_extended_pump_table_numpy_and_compiled_sums_agree(case, monkeypatch):
    from gabes import kernels
    if not kernels.available():
        pytest.skip("Numba not available")
    params = _params(**_PUMP_TABLE_CASES[case])
    compiled = SAS.compute(params)
    monkeypatch.setattr(kernels, "available", lambda: False)
    numpy_path = SAS.compute(params)
    for key in ("alpha_unit", "chi_real_unit"):
        scale = np.max(np.abs(numpy_path[key]))
        np.testing.assert_allclose(compiled[key], numpy_path[key], rtol=1e-10,
                                   atol=1e-12 * scale)


def test_pumped_maxwell_route_already_covers_scan_and_velocity_span():
    params = _params(species=RB85_KEY, line="D1", temp_c=40.0, pump_power_mw=0.5,
                     probe_power_uw=0.0, scan_points=101)
    raw, reference = _pump_table_reference(params)
    assert raw["weak_probe_profile"]["applied"] == PUMPED_MAXWELL
    for key in ("alpha_unit", "chi_real_unit"):
        scale = np.max(np.abs(reference[key]))
        np.testing.assert_allclose(raw[key], reference[key], rtol=1e-5,
                                   atol=1e-9 * scale)
