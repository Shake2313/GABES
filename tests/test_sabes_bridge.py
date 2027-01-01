"""
SABES bridge and detection checks.

    python -m pytest -q tests/test_sabes_bridge.py

The load-bearing test here is
`test_reference_geometry_reproduces_the_gabes_default_diagnostic`: fed the paper's
own geometry, the whole lab-settings-to-diagnostic pipeline must land on the number
GABES produces when driven by hand. Everything else in SABES is only meaningful if
that holds.
"""
import math
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest


from gabes.schemes import fwm  # noqa: E402
from sabes import bridge, detection  # noqa: E402
from sabes.beamline import SetupSettings, build_source_chain  # noqa: E402
from sabes.calibration import default_calibration  # noqa: E402
from sabes.detection import DetectionSettings  # noqa: E402
from sabes.layout import parts as layout_parts  # noqa: E402


@pytest.fixture(scope="module")
def detector_ultra_scheme():
    """One real Ultra solve for detector-only cases with identical full inputs.

    Keep every bridge/geometry/readout call real. Unlike a production cache key,
    compare the entire parameter dict, so a newly coupled detector control fails
    explicitly instead of silently reusing an inappropriate atomic result.
    Copies isolate consumers from mutations by other tests or readouts.
    """
    class DetectorReference(fwm.FWMScheme):
        reference_params = None
        reference_raw = None

        def compute(self, params):
            if self.reference_params is None:
                self.reference_params = deepcopy(params)
                self.reference_raw = super().compute(params)
            else:
                assert params == self.reference_params, (
                    "Detector-only fixture inputs changed; use an independent solve")
            return deepcopy(self.reference_raw)

    return DetectorReference()


def _reference_overrides():
    """Swap SABES's own geometry for the paper values the GABES defaults use."""
    defaults = fwm.FWMScheme().defaults()
    return dict(seeded_gain_model=fwm.SEEDED_GAIN_LUMPED,      # plane waves at the point too
                pump_waist_um=defaults["pump_waist_um"],
                probe_waist_um=defaults["probe_waist_um"],
                qe_pct=defaults["qe_pct"],
                after_cell_eff_pct=defaults["after_cell_eff_pct"],
                seeded_angle_deg=defaults["seeded_angle_deg"])


# ------------------------------------------------------------------ the bridge

def test_bridge_derives_every_knob_it_claims_to_own():
    result = bridge.run(solve=False)
    for key in bridge.DERIVED_KEYS:
        assert key in result.params
        assert np.isfinite(float(result.params[key])), key
    # And it leaves the rest of the scheme alone, so runs stay comparable.
    defaults = fwm.FWMScheme().defaults()
    untouched = set(defaults) - set(bridge.DERIVED_KEYS) - {"mode"}
    for key in untouched:
        assert result.params[key] == defaults[key], key


def test_reference_geometry_reproduces_the_gabes_default_diagnostic():
    """The completion criterion for the bridge: same inputs, same answer."""
    scheme = fwm.FWMScheme()
    defaults = dict(scheme.defaults(), seeded_gain_model=fwm.SEEDED_GAIN_LUMPED)
    reference = scheme.compute(defaults)
    reference_view = scheme.headless_observables(reference, defaults)
    reference_db = reference_view["noise_operating_point"]["NF_dB"]

    result = bridge.run(**_reference_overrides())
    for key in ("opd", "tpd", "temp_c", "cell_mm", "pump_mw", "probe_uw"):
        assert result.params[key] == pytest.approx(defaults[key], rel=1e-5), key
    assert result.gain_referred_noise_db == pytest.approx(reference_db, abs=1e-6)
    # Not bit-identical: the split half-wave plate is solved numerically, so the
    # pump lands on 600.0008 mW rather than exactly 600. That residual is the
    # only thing between the two runs.
    assert result.gains[0] == pytest.approx(
        reference_view["gain_operating_point"]["G_s"], rel=1e-5)


def test_native_geometry_differs_only_through_qe_and_waists():
    """The SABES-native answer must be explainable, not merely close."""
    native = bridge.run()
    assert native.params["qe_pct"] == pytest.approx(90.45, abs=0.01)
    assert native.params["pump_waist_um"] == pytest.approx(540.0, abs=1.0)
    assert native.params["probe_waist_um"] == pytest.approx(324.0, abs=1.0)

    qe_only = bridge.run(qe_pct=fwm.FWMScheme().defaults()["qe_pct"])
    reference = bridge.run(**_reference_overrides())
    assert {key for key in native.params if native.params[key] != qe_only.params[key]} == {"qe_pct"}
    assert {key for key in qe_only.params if qe_only.params[key] != reference.params[key]} == {
        "pump_waist_um", "probe_waist_um", "seeded_gain_model"}
    # Symmetric detector loss gives NF(eta) = 1 + eta * (NF_cell - 1).
    # At fixed geometry QE leaves both atomic gains unchanged.
    np.testing.assert_allclose(qe_only.gains, native.gains, rtol=1e-12)
    expected_nf = 1.0 + (qe_only.eta / native.eta) * (native.noise_factor - 1.0)
    assert qe_only.noise_factor == pytest.approx(expected_nf, rel=1e-9)
    assert qe_only.eta == reference.eta
    assert not np.allclose(qe_only.gains, reference.gains)


def test_two_photon_detuning_needs_no_calibration_coefficient():
    from gabes import constants
    for tpd_mhz in (-8.0, 0.0, +12.5):
        settings = replace(
            SetupSettings(),
            eom_frequency_hz=constants.NU_GROUND_HF - tpd_mhz * 1e6)
        result = bridge.run(settings, solve=False)
        assert result.params["tpd"] == pytest.approx(tpd_mhz, abs=1e-6)
        assert settings.f_eom_mhz == settings.eom_frequency_hz / 1e6
        assert settings.internal_delta_mhz == settings.tpd_mhz == tpd_mhz
        assert settings.lab_tpd_mhz == -tpd_mhz
        assert result.chain.seed_offset_hz == -settings.eom_frequency_hz
        lab = bridge.derived_table(result)[0]
        assert lab[2:] == ("Lab TPD", f"{-tpd_mhz or 0.0:+.3f} MHz")


def test_raw_generator_and_solver_grid_remain_distinct():
    settings = SetupSettings(eom_frequency_hz=3_034_000_000.125)
    result = bridge.run(settings, solve=False)
    assert settings.lab_tpd_mhz == -1_732_438.875 / 1e6
    assert SetupSettings.eom_hz_from_lab_tpd_mhz(settings.lab_tpd_mhz) == settings.eom_frequency_hz
    assert result.params["tpd"] == 1.732
    assert bridge.derived_table(result)[0] == (
        "Signal generator", "3034.000000 MHz", "Lab TPD", "-1.732 MHz")
    exact = bridge.to_gabes_params(result.chain, settings, result.geometry, quantize=False)
    assert exact["tpd"] == settings.internal_delta_mhz


def test_model_coordinate_overrides_do_not_reconfigure_the_modulator():
    default = bridge.run(solve=False)
    expected = bridge.run(solve=False, tpd=1.732439)
    for alternative in (dict(f_eom_mhz=3034.), dict(lab_tpd_mhz=-1.732439)):
        result = bridge.run(solve=False, **alternative)
        assert result.params == expected.params
        assert not {"f_eom_mhz", "lab_tpd_mhz", "internal_delta_mhz"} & result.params.keys()
        assert bridge.solve_key(result.params) == bridge.solve_key(default.params)
        assert result.chain.seed_offset_hz == default.chain.seed_offset_hz
        assert bridge.derived_table(result)[0][1:] == (
            "3027.732439 MHz", "Lab TPD", "-1.732 MHz")
    with pytest.raises(ValueError, match="Conflicting"):
        bridge.run(solve=False, tpd=1., lab_tpd_mhz=1.)


def test_crossing_angle_comes_from_millimetres_at_the_mirrors():
    result = bridge.run(solve=False)
    assert result.params["seeded_angle_deg"] == pytest.approx(0.32, abs=1e-4)


def test_geometry_is_computable_without_the_solve():
    """External optical loss is available before the atomic solve/readout."""
    result = bridge.run(solve=False)
    assert result.raw is None and result.readout is None
    assert result.params["loss_pct"] > 0.0
    assert result.geometry.eta > 0.0


# --------------------------------------------------------------- detection

def test_loss_pct_is_the_per_optic_product_times_the_measured_residual():
    """The per-optic numbers are guesses; 5.5 % is the one measured total."""
    result = bridge.run(solve=False)
    assert result.params["loss_pct"] == pytest.approx(5.5, abs=0.01)

    calibration = default_calibration()
    residual = calibration.value("loss_post_cell_residual")
    probe = layout_parts.transmission_of(
        layout_parts.ROUTE_POST_CELL_PROBE, calibration) * residual
    conjugate = layout_parts.transmission_of(
        layout_parts.ROUTE_POST_CELL_CONJUGATE, calibration) * residual
    assert result.geometry.optics_transmission == pytest.approx(
        0.5 * (probe + conjugate), rel=1e-9)
    by_arm = {arm.name: arm for arm in result.geometry.arms}
    assert by_arm["probe"].optics_transmission == pytest.approx(probe)
    assert by_arm["conjugate"].optics_transmission == pytest.approx(conjugate)


def test_dirtying_one_post_cell_optic_shows_up_in_the_loss():
    """Which is the point of per-optic transmissions over one lumped number."""
    calibration = default_calibration()
    dirty = calibration.with_value("t_lens_probe", 0.80)
    clean = bridge.run(solve=False)
    smudged = bridge.run(calibration=dirty, solve=False)
    clean_arms = {arm.name: arm for arm in clean.geometry.arms}
    dirty_arms = {arm.name: arm for arm in smudged.geometry.arms}
    assert dirty_arms["probe"].optics_transmission < (
        clean_arms["probe"].optics_transmission)
    assert dirty_arms["conjugate"].optics_transmission == pytest.approx(
        clean_arms["conjugate"].optics_transmission)
    assert smudged.params["loss_pct"] > clean.params["loss_pct"]
    assert dirty.get("t_lens_probe").provenance == "hand"


def test_detector_power_uses_each_arms_own_post_cell_transmission():
    calibration = default_calibration().with_value("t_lens_conj", 0.50)
    result = bridge.run(calibration=calibration)
    geom = {arm.name: arm for arm in result.geometry.arms}
    readout = {arm.name: arm for arm in result.readout.arms}
    probe_gain, conjugate_gain = result.gains
    assert readout["conjugate"].power_w == pytest.approx(
        result.chain.seed_power_w * conjugate_gain
        * geom["conjugate"].optics_transmission)
    assert geom["conjugate"].optics_transmission < (
        geom["probe"].optics_transmission)
    assert readout["probe"].power_w > (
        result.chain.seed_power_w * probe_gain
        * geom["probe"].optics_transmission)


def test_separation_margin_saturates_with_distance():
    """The margin rises with distance but is capped at angle / divergence.

    Near the cell the beam barely grows, so separation wins and the margin climbs
    linearly. Far away both grow together and the ratio locks onto
    `theta * pi * w0 / lambda`. Moving the D-shaped mirrors back therefore buys a
    bounded amount, and only a larger waist or a larger angle raises the ceiling.
    """
    settings = SetupSettings()
    chain = build_source_chain(settings)
    margins = []
    for distance in (0.2, 0.5842, 2.0, 8.0):
        # Swept through the layout, not a coefficient: moving the mirrors is a
        # change to the table, and that is now where distances live.
        geom = detection.geometry(
            chain, settings, DetectionSettings(),
            layout=layout_parts.with_detection_distances(
                cell_to_dmirror=distance))
        margins.append(geom.separation_margin)
    assert margins == sorted(margins)                 # monotone increasing
    limit = (math.radians(settings.crossing_angle_deg)
             / chain.seed.mode.divergence_rad)
    assert margins[-1] == pytest.approx(limit, rel=0.02)
    # At the actual 23 inch the margin is already most of the way to the ceiling,
    # so there is little left to win by lengthening the path.
    assert 0.75 * limit < margins[1] < 0.90 * limit


def test_a_much_larger_waist_breaks_the_pump_separation():
    """Waist is a design variable, so the overlap limit has to be checkable."""
    settings = SetupSettings()
    base = detection.geometry(build_source_chain(settings), settings)
    assert base.separation_margin > detection.SEPARATION_MARGIN_WARN
    assert not any("twin radii" in w for w in base.warnings)

    fat = replace(settings, seed_telescope_f1_mm=100.0)   # 4x the seed waist
    wide = detection.geometry(build_source_chain(fat), fat)
    assert wide.separation_margin < detection.SEPARATION_MARGIN_WARN
    assert any("twin radii" in w for w in wide.warnings)


def test_pump_leakage_is_observed_rather_than_derived():
    """A Gaussian tail claimed 1e-9 rejection: useless, and contradicted.

    The paper identifies pump scatter as a real experimental limit, so leakage is
    a measured detector input rather than a geometry-derived noise coefficient.
    """
    settings = SetupSettings()
    chain = build_source_chain(settings)
    geom = detection.geometry(chain, settings)

    quiet = detection.readout(geom, chain, (14.0, 13.0), settings,
                              detection=DetectionSettings(pump_leakage_dbm=-80.0))
    loud = detection.readout(geom, chain, (14.0, 13.0), settings,
                             detection=DetectionSettings(pump_leakage_dbm=-50.0))
    assert loud.arms[0].residual_pump_w == pytest.approx(
        1000.0 * quiet.arms[0].residual_pump_w, rel=1e-6)
    # And it no longer depends on beam geometry at all.
    assert not hasattr(geom.arms[0], "pump_leak_fraction")


def test_clearance_matches_the_closed_form_and_scales_with_power():
    cal = default_calibration()
    responsivity = cal.value("pd_responsivity_a_per_w")
    nep = cal.value("bpd_nep_w_per_rthz")
    settings = SetupSettings()
    chain = build_source_chain(settings)
    geom = detection.geometry(chain, settings)

    read = detection.readout(geom, chain, (14.0, 13.0), settings)
    # The electronics at 1 MHz: the band figure R NEP spread as A (1 + (f/f_c)^2).
    corner, bandwidth = cal.value("bpd_dark_noise_corner_hz"), cal.value("bpd_bandwidth_hz")
    spread = (1.0 + (1e6/corner)**2)/(1.0 + (bandwidth/corner)**2*(1.0 - math.pi/4)/(math.pi/4))
    expected = 20.0 * math.log10(
        math.sqrt(2.0 * detection.ELEMENTARY_CHARGE * responsivity
                  * read.total_power_w) / (responsivity * nep * math.sqrt(spread)))
    assert read.clearance_db == pytest.approx(expected, abs=1e-9)

    louder = detection.readout(geom, chain, (140.0, 130.0), settings)
    assert louder.clearance_db == pytest.approx(read.clearance_db + 10.0, abs=0.1)


def test_power_for_clearance_inverts_the_clearance_formula():
    target = 20.0
    power = detection.power_for_clearance(target)
    assert power == pytest.approx(0.56e-3, rel=0.1)    # ~0.56 mW at 1 MHz, well under 9 mW
    cal = default_calibration()
    responsivity = cal.value("pd_responsivity_a_per_w")
    nep = cal.value("bpd_nep_w_per_rthz")
    corner, bandwidth = cal.value("bpd_dark_noise_corner_hz"), cal.value("bpd_bandwidth_hz")
    spread = (1.0 + (1e6/corner)**2)/(1.0 + (bandwidth/corner)**2*(1.0 - math.pi/4)/(math.pi/4))
    got = 20.0 * math.log10(
        math.sqrt(2.0 * detection.ELEMENTARY_CHARGE * responsivity * power)
        / (responsivity * nep * math.sqrt(spread)))
    assert got == pytest.approx(target, abs=1e-9)


def test_corrected_absolute_normalization_exposes_paper_power_mismatch(detector_ultra_scheme):
    """Do not silently retune the coupling to the paper power.

    With the pump-index phase mismatch (2026-12-08) the lumped
    model's absolute gain falls below the measured operating point (G_s about
    1.3 against 13.9), so the twin beams reach the detector at about 10 uW
    instead of mW. Until the remaining response is rebuilt, this disagreement
    is a model diagnostic, not detector-clearance evidence for the experiment.
    """
    result = bridge.run(resolution=fwm.FIDELITY_ULTRA, scheme=detector_ultra_scheme,
                        seeded_gain_model=fwm.SEEDED_GAIN_LUMPED)
    assert result.readout.total_power_w < 1.0e-4
    assert not result.readout.measurable
    assert not any("linearity limit" in w for w in result.warnings)


def test_detector_uses_zeeman_gain_on_explicit_selection():
    """Report either model's detector power without retuning it to measured power."""
    result = bridge.run(seeded_gain_model=fwm.SEEDED_GAIN_ZEEMAN24)
    legacy = detection.readout(result.geometry, result.chain, result.raw_gains, result.settings)
    assert legacy.total_power_w < 1.0e-4
    assert not legacy.measurable
    assert not any("linearity limit" in warning for warning in legacy.warnings)
    assert result.readout.total_power_w > 10.0 * legacy.total_power_w
    assert "Zeeman24" in result.readout_evidence["gain"]["reference_model"]
    for geom, arm, gain in zip(result.geometry.arms, result.readout.arms, result.gains, strict=True):
        unwanted = result.readout.eom_noise.unwanted_detector_power_w if arm.name == "probe" else 0.0
        assert arm.power_w == pytest.approx(result.chain.seed_power_w * gain * geom.optics_transmission + unwanted)


def test_more_seed_power_buys_clearance_the_atoms_do_not_notice():
    """The free lunch: seed power is inert for the physics but sets clearance."""
    settings = SetupSettings()
    chain = build_source_chain(settings)
    geom = detection.geometry(chain, settings)
    base = detection.readout(geom, chain, (14.0, 13.0), settings)

    # Trim wide open: no rotation, so the Glan-Taylor passes everything.
    louder = replace(settings, seed_trim_hwp_deg=0.0)
    chain_louder = build_source_chain(louder)
    assert chain_louder.seed_power_w > 10.0 * chain.seed_power_w
    read = detection.readout(detection.geometry(chain_louder, louder),
                             chain_louder, (14.0, 13.0), louder)
    assert read.clearance_db > base.clearance_db + 9.0
    assert read.measurable


def test_hard_focus_onto_the_diode_breaks_the_linearity_limit():
    """f=75/100 mm puts the twins far inside the Thorlabs 4 W/cm^2 limit.

    Detector geometry only: the measured paper gains (14, 13) set the power,
    so the check does not depend on the atomic model's absolute gain.
    """
    settings = SetupSettings()
    chain = build_source_chain(settings)
    read = detection.readout(detection.geometry(chain, settings), chain, (14.0, 13.0), settings)
    probe = read.arms[0]
    assert probe.spot_radius_m < 50e-6
    assert probe.power_density_w_per_cm2 > 4.0
    assert any("linearity limit" in w for w in read.warnings)


@pytest.mark.parametrize("optics", [
    DetectionSettings(probe_lens_focal_mm=600.0, conjugate_lens_focal_mm=600.0),
    DetectionSettings(pd_defocus_mm=40.0),
], ids=("longer-focal-length", "defocus"))
def test_larger_detector_spot_reduces_density_at_fixed_power(detector_ultra_scheme, optics):
    nominal = bridge.run(resolution=fwm.FIDELITY_ULTRA, scheme=detector_ultra_scheme,
                         seeded_gain_model=fwm.SEEDED_GAIN_LUMPED)
    wider = bridge.run(detection=optics, resolution=fwm.FIDELITY_ULTRA, scheme=detector_ultra_scheme,
                       seeded_gain_model=fwm.SEEDED_GAIN_LUMPED)
    calibration = default_calibration()
    limit = calibration.value("pd_max_power_density_w_per_cm2")
    active_radius = 0.5e-3 * calibration.value("pd_active_diameter_mm")
    for before, after in zip(nominal.readout.arms, wider.readout.arms):
        assert before.spot_radius_m < after.spot_radius_m < active_radius
        assert after.power_w == pytest.approx(before.power_w)
        expected_density = 2 * before.power_w / (math.pi * after.spot_radius_m**2) / 1e4
        assert after.power_density_w_per_cm2 == pytest.approx(expected_density)
        assert after.power_density_w_per_cm2 < before.power_density_w_per_cm2
        warned = any(w.startswith(after.name + ":") and "linearity limit" in w for w in wider.warnings)
        assert warned == (expected_density > limit)

    # Isolate the optics with prescribed gains at which enlarging the spot
    # actually crosses the detector threshold on both arms.
    gains = (14.0, 13.0)
    hard = detection.readout(nominal.geometry, nominal.chain, gains, nominal.settings)
    soft = detection.readout(wider.geometry, wider.chain, gains, wider.settings, optics)
    for before, after in zip(hard.arms, soft.arms):
        assert after.power_density_w_per_cm2 < limit < before.power_density_w_per_cm2
    assert not any("linearity limit" in w for w in soft.warnings)


def test_focal_length_helper_hits_the_requested_density():
    wavelength = 795e-9
    radius_at_lens = 700e-6
    focal = detection.focal_length_for_density(4.0, 100e-6, radius_at_lens,
                                              wavelength)
    spot = wavelength * focal / (math.pi * radius_at_lens)
    assert 2.0 * 100e-6 / (math.pi * spot ** 2) / 1e4 == pytest.approx(4.0,
                                                                      rel=1e-9)


# --------------------------------------------------------------- reporting

def test_derived_table_pairs_every_setting_with_its_gabes_quantity():
    result = bridge.run(solve=False)
    rows = bridge.derived_table(result)
    assert len(rows) >= 8
    for setting_label, setting_value, derived_label, derived_value in rows:
        assert setting_label and setting_value and derived_label and derived_value
    joined = " ".join(r[2] for r in rows)
    for expected in ("TPD", "Pump power", "Seed power", "Crossing angle",
                     "Detector QE"):
        assert expected in joined


def test_warnings_aggregate_from_every_stage():
    """A fat seed beam makes the pump-separation warning fire in geometry, and
    the readout adds its own on top."""
    fat = replace(SetupSettings(), seed_telescope_f1_mm=100.0)
    result = bridge.run(fat, resolution=fwm.FIDELITY_ULTRA)
    assert any("twin radii" in w for w in result.geometry.warnings)
    assert len(result.warnings) >= len(result.geometry.warnings)


def test_one_cell_length_drives_optical_geometry_and_the_solver():
    calibration = default_calibration().with_value("cell_length_mm", 19.0)
    result = bridge.run(calibration=calibration, solve=False)
    assert result.params["cell_mm"] == 19.0
    assert result.geometry.mode_to_dmirror_m - result.geometry.exit_to_dmirror_m == pytest.approx(0.0095)
    override = bridge.run(calibration=calibration, solve=False, cell_mm=22.0)
    assert override.params["cell_mm"] == 22.0
    assert override.geometry.mode_to_dmirror_m - override.geometry.exit_to_dmirror_m == pytest.approx(0.011)
    assert calibration.value("cell_length_mm") == 19.0
    assert "post_cell_loss_pct" not in calibration
    assert "pump_seed_angle_deg" not in calibration
