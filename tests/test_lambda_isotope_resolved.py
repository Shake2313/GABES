"""I1: isotope-resolved Λ sum and selected isotope density (option paths only).

The default (effective single atom, menu densities) stays bit-identical;
I2 decides any default switch.
"""
import numpy as np
import pytest

from gabes import schemes, species
from gabes.schemes import absorption as ab

T50 = 323.15


@pytest.fixture(scope="module", params=["eit", "at", "cpt"])
def regime(request):
    scheme = schemes.get(request.param)
    return scheme, dict(scheme.defaults())


def test_default_is_the_effective_menu_density_bit_for_bit(regime):
    scheme, params = regime
    base = scheme.compute(params)
    explicit = scheme.compute(dict(params, isotope_model="effective", isotope_density="cell"))
    np.testing.assert_array_equal(explicit["chi_bar"], base["chi_bar"])
    assert explicit["N"] == base["N"] and "isotope_resolved" not in base


@pytest.mark.parametrize("key", ["⁸⁵Rb", "⁸⁷Rb", "¹³³Cs"])
def test_pure_isotope_limit_reduces_to_the_effective_model(regime, key):
    scheme, params = regime
    effective = scheme.compute(dict(params, species=key))
    resolved = scheme.compute(dict(params, species=key, isotope_model="resolved"))
    np.testing.assert_array_equal(resolved["chi_bar"], effective["chi_bar"])
    assert resolved["N"] == effective["N"]
    assert [c["chi_weight"] for c in resolved["isotope_resolved"]["components"]] == [1.0]


def test_natural_sum_keeps_total_density_and_splits_it_by_abundance(regime):
    scheme, params = regime
    effective = scheme.compute(params)
    resolved = scheme.compute(dict(params, isotope_model="resolved"))
    parts = {c["isotope"]: c["density_m3"] for c in resolved["isotope_resolved"]["components"]}
    total = species.number_density(species.RB85, effective["T"])
    assert resolved["N"] == pytest.approx(effective["N"], rel=1e-15)
    assert parts["⁸⁵Rb"] == pytest.approx(species.RB85.abundance * total, rel=1e-15)
    assert parts["⁸⁷Rb"] == pytest.approx(species.RB87.abundance * total, rel=1e-15)
    assert resolved["medium_disclosure"]["isotope_density_m3"] == parts
    assert "isotope-resolved sum" in resolved["medium_disclosure"]["density_basis"]


def test_sum_equals_each_pure_isotope_at_its_own_detunings(regime):
    """Line separation, per-isotope mass (Doppler width) and coupling detuning."""
    scheme, params = regime
    resolved = scheme.compute(dict(params, isotope_model="resolved"))
    scan = resolved["scan"]
    comps = {c["isotope"]: c for c in resolved["isotope_resolved"]["components"]}
    probe87, coupling87 = species.lambda_isotope_offsets_rad_s(species.RB87, species.RB85, "D1")
    assert comps["⁸⁷Rb"]["probe_offset_mhz"] == pytest.approx(
        (species.RB87.nu_D1 - species.RB85.nu_D1) / 1e6, rel=1e-12)
    assert comps["⁸⁷Rb"]["mass_u"] == pytest.approx(86.909180527)
    pure85 = scheme._solve(dict(params, species="⁸⁵Rb"), scan)
    dc = params.get("coupling_detuning_mhz", 0.0)
    pure87 = scheme._solve(dict(params, species="⁸⁷Rb",
                                coupling_detuning_mhz=dc - coupling87 / ab.MHZ), scan - probe87)
    expected = comps["⁸⁵Rb"]["chi_weight"] * pure85["chi_bar"] \
        + comps["⁸⁷Rb"]["chi_weight"] * pure87["chi_bar"]
    np.testing.assert_allclose(resolved["chi_bar"], expected, rtol=1e-12,
                               atol=1e-12 * np.max(np.abs(expected)))
    assert comps["⁸⁷Rb"]["coupling_detuning_mhz"] == pytest.approx(dc - coupling87 / ab.MHZ)


def test_selected_density_uses_only_the_isotope_share(regime):
    scheme, params = regime
    pure = scheme.compute(dict(params, species="⁸⁵Rb"))
    share = scheme.compute(dict(params, species="⁸⁵Rb", isotope_density="natural_share"))
    np.testing.assert_array_equal(share["chi_bar"], pure["chi_bar"])
    assert share["N"] == pytest.approx(species.rb85_natural_density(pure["T"]), rel=1e-15)
    assert share["N"] / pure["N"] == pytest.approx(species.RB85.abundance, rel=1e-15)
    alpha = lambda raw, p: scheme.headless_observables(raw, p)["lambda_readout"]["absorption_per_m"]
    np.testing.assert_allclose(alpha(share, params), species.RB85.abundance * alpha(pure, params),
                               rtol=1e-13)
    assert share["medium_disclosure"]["density_basis"].startswith("selected ⁸⁵Rb share")
    natural = scheme.compute(dict(params, isotope_density="natural_share"))
    assert natural["N"] == scheme.compute(params)["N"]


def test_absorption_area_scales_with_density_dipole_and_wavenumber():
    """Pure isotopes in their own resonant Λ: same per-atom area, alpha by N d^2 k."""
    scheme = schemes.get("eit")
    params = dict(scheme.defaults(), coupling_power_mw=0.01, temp_c=50.0)
    scan = 2 * np.pi * 1e6 * np.linspace(-2500.0, 2500.0, 4001)
    raws = {key: scheme._solve(dict(params, species=key), scan) for key in ("⁸⁵Rb", "⁸⁷Rb")}
    chi_area = {k: np.trapezoid(np.imag(r["chi_bar"]), scan) for k, r in raws.items()}
    assert chi_area["⁸⁷Rb"] == pytest.approx(chi_area["⁸⁵Rb"], rel=1e-3)
    alpha = {k: scheme.headless_observables(r, params)["lambda_readout"]["absorption_per_m"]
             for k, r in raws.items()}
    alpha_area = {k: np.trapezoid(a, scan) for k, a in alpha.items()}
    a85, a87 = raws["⁸⁵Rb"], raws["⁸⁷Rb"]
    expected = (a87["N"] * a87["dipole"] ** 2 * a87["k_vec"] * chi_area["⁸⁷Rb"]) / (
        a85["N"] * a85["dipole"] ** 2 * a85["k_vec"] * chi_area["⁸⁵Rb"])
    assert alpha_area["⁸⁷Rb"] / alpha_area["⁸⁵Rb"] == pytest.approx(expected, rel=1e-12)
    # The selected share scales the area by abundance only.
    share = scheme._solve(dict(params, species="⁸⁷Rb", isotope_density="natural_share"), scan)
    share_alpha = scheme.headless_observables(share, params)["lambda_readout"]["absorption_per_m"]
    assert np.trapezoid(share_alpha, scan) / alpha_area["⁸⁷Rb"] == pytest.approx(
        species.RB87.abundance, rel=1e-12)


def test_species_helpers():
    parts = species.isotope_densities("Rb (natural)", T50)
    assert sum(d for _, d in parts) == pytest.approx(species.number_density(species.RB85, T50),
                                                     rel=1e-15)
    pure = species.isotope_densities("⁸⁷Rb", T50)
    share = species.isotope_densities("⁸⁷Rb", T50, density="natural_share")
    assert share[0][1] == pytest.approx(species.RB87.abundance * pure[0][1], rel=1e-15)
    probe, coupling = species.lambda_isotope_offsets_rad_s(species.RB87, species.RB85, "D1")
    split = species.ground_splitting_hz(species.RB87) - species.ground_splitting_hz(species.RB85)
    assert coupling == pytest.approx(probe - 2 * np.pi * split, rel=1e-15)
    assert species.lambda_isotope_offsets_rad_s(species.RB85, species.RB85, "D2") == (0.0, 0.0)
    with pytest.raises(ValueError):
        species.isotope_densities("Rb (natural)", T50, density="enriched")


def test_generic_and_rydberg_are_unchanged_by_the_isotope_options():
    lam = schemes.get("eit")
    generic = dict(lam.defaults(), species=ab.LAMBDA_GENERIC)
    np.testing.assert_array_equal(lam.compute(dict(generic, isotope_model="resolved"))["chi_bar"],
                                  lam.compute(generic)["chi_bar"])
    ryd = schemes.get("rydberg_eit")
    base = ryd.compute(dict(ryd.defaults()))
    other = ryd.compute(dict(ryd.defaults(), isotope_model="resolved",
                             isotope_density="natural_share"))
    np.testing.assert_array_equal(other["chi_bar"], base["chi_bar"])
    assert other["N"] == base["N"]


def test_invalid_options_and_unsupported_joint_angle_are_refused():
    lam = schemes.get("eit")
    params = dict(lam.defaults())
    with pytest.raises(ValueError, match="isotope_model"):
        lam.compute(dict(params, isotope_model="mixed"))
    with pytest.raises(ValueError, match="isotope_density"):
        lam.compute(dict(params, isotope_density="enriched"))
    with pytest.raises(ValueError, match="joint Maxwell"):
        lam.compute(dict(params, isotope_model="resolved", doppler="on", beam_angle_mrad=2.0))
