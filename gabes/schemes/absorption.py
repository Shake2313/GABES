"""
Cluster A — weak-probe absorption / dispersion schemes.

OD  : 2-level Doppler-broadened absorption (the validation backbone).
EIT : Λ system, weak probe + strong coupling → transparency window + dispersion.
AT  : same Λ in the strong-coupling regime → Autler-Townes doublet (split ≈ Ω_c).
CPT : same Λ, narrow two-photon scan → sub-natural dark resonance.

The four-line OD model evaluates normalized weak-probe profiles through
Faddeeva. Single-line OD and the Λ schemes solve the rotating-frame steady
state and read the probe coherence ρ_eg/Ω_p = χ̄. The single-line OD uses
the closed-form Maxwell average. Co-propagating geometry is
the default: the optical line is Doppler-broadened and the Λ two-photon
resonance retains the small longitudinal wave-vector difference. Angled beams
can use a scalar residual shift or a joint Maxwell reference calculation.

Spectroscopic knobs are in units of Γ (natural linewidth) so the physics is
atom-agnostic and validation is direct (AT splitting reads Ω_c). Temperature sets
the Doppler width and the 85Rb number density (hence the absorption scale).
"""
import numpy as np

from .. import atoms, beam, collisions, constants, doppler, hyperfine, observables, species
from ..constants import GAMMA, K_VEC, OMEGA_D1
from .. import affine_doppler, core, transit
from ..linear_hyperfine import rb85_d1_alpha_faddeeva
from ..lineshape import MIN_SUBDOPPLER_EDGE_CLEARANCE_FWHM, fwhm_halfmax, level_crossing
from ..report import derived_table
from .base import ParamSpec, Preset, Scheme, beam_conditions

PROBE_RABI = 1e-3              # weak probe, in units of Γ
GAMMA_MHZ = GAMMA / (2 * np.pi) / 1e6
MHZ = 2 * np.pi * 1e6
KHZ = 2 * np.pi * 1e3

def _ne_optics(params, T, isotope="Rb85", line="D1"):
    mode = params.get("optical_collision_model", collisions.LEGACY_COLLISIONS)
    return collisions.pressure_effects(
        isotope, line, params.get("ne_pressure_torr", 0.0), T, mode=mode)


def _ne_reference_selected(params):
    return params.get("optical_collision_model") == collisions.REFERENCE_COLLISIONS


def _collision_model_spec(default=collisions.LEGACY_COLLISIONS):
    return ParamSpec("optical_collision_model", "Optical collisions", "Cell & beams",
                     default, choices=collisions.COLLISION_CHOICES, advanced=True,
                     help="The opt-in Ne reference applies measured elastic width and a "
                          "signed optical line shift. It reports source uncertainty.")


def _ne_record(params, T, isotope="Rb85", line="D1", *, legacy_applied=True):
    """Default and measured Ne coefficients for the record (DAG N0); changes nothing."""
    return collisions.coefficient_record(
        isotope, line, params.get("ne_pressure_torr", 0.0), T,
        applied=params.get("optical_collision_model", collisions.LEGACY_COLLISIONS),
        legacy_applied=legacy_applied)


def _ne_record_rows(raw):
    record = raw.get("ne_coefficients")
    if not record or record["pressure_torr"] == 0.0:
        return []
    return collisions.coefficient_rows(record)


def _collision_rows(raw):
    report = raw.get("optical_collisions")
    if report is None:
        return _ne_record_rows(raw)
    return [*_ne_record_rows(raw),
        ("Optical collision model", report["status"]),
        ("Optical line shift", f"{report['shift_mhz']:+.3f} MHz"),
        ("Added homogeneous FWHM", f"{report['fwhm_mhz']:.3f} MHz"),
        *(("Reference scope", warning) for warning in report["warnings"]),
    ]


def _od_atom(natural_and_self, effects, reference):
    if reference:
        atom = atoms.two_level(gamma=natural_and_self)
        return atom.with_optical_dephasing(effects.optical_dephasing_rad_s)
    return atoms.two_level(gamma=natural_and_self + effects.fwhm_rad_s)


def _hyperfine_alpha(scan, params, line_strength=None):
    T = params["temp_c"] + 273.15
    effects = _ne_optics(params, T)
    reference = _ne_reference_selected(params)
    strength = params.get("line_strength", 1.0) if line_strength is None else float(line_strength)
    alpha, components, info = rb85_d1_alpha_faddeeva(
        scan, T, line_strength=strength, doppler_on=params.get("doppler", "on") == "on",
        buffer_gamma=effects.fwhm_rad_s, shift_rad_s=effects.shift_rad_s)
    if reference:
        info["optical_collisions"] = effects.readout()
    info["ne_coefficients"] = _ne_record(params, T)
    return alpha, components, info


# =========================================================
# OD — 2-level Doppler-broadened absorption
# =========================================================
class ODScheme(Scheme):
    name = "od"
    cache_version = "ne-optical-reference-v3-single-exact-maxwell"
    cluster = "A — Absorption"
    title = "Optical absorption (OD)"
    supports_headless_observables = True
    caption = ("Weak-probe absorption. The full 85Rb D1 four-line hyperfine "
               "spectrum with thermal sublevel normalization, or a single "
               "bare 2-level Voigt. Doppler-broadened in a warm vapor; natural-"
               "linewidth Lorentzian when Doppler is off.")

    def param_schema(self):
        return [
            ParamSpec("model", "Absorption model", "Model", "85Rb D1 hyperfine",
                      choices=("85Rb D1 hyperfine", "single 2-level"),
                      help="Hyperfine: the full 85Rb D1 four-line spectrum (CG "
                      "strengths, ground populations, self-broadening) compared "
                      "against the normalization-corrected AutoOD calculator. Single: one bare 2-level "
                      "Voigt — the validation backbone the Λ schemes reduce to."),
            ParamSpec("temp_c", "Temperature", "Cell & beams", 50.0, 20.0, 200.0, 1.0, "°C",
                      help="Sets the 85Rb density (absorption scale) and Doppler width."),
            ParamSpec("cell_mm", "Cell length", "Cell & beams", 10.0, 0.5, 200.0, 0.5, "mm",
                      recompute=False),
            ParamSpec("line_strength", "Line-strength factor", "Detection & scaling", 1.0,
                      0.01, 2.0, 0.01, "", help="Effective |d|² calibration knob. Single: "
                      "=1.0 reproduces the textbook 3λ²/2π cross-section. Hyperfine: "
                      "=1.0 uses the lifetime-derived dipole and thermal sublevel populations.",
                      recompute=False, advanced=True, hidden=True),
            ParamSpec("doppler", "Doppler (vapor motion)", "Numerics", "on",
                      choices=("on", "off"), advanced=True),
            _collision_model_spec(),
            ParamSpec("ne_pressure_torr", "Ne buffer pressure", "Cell & beams", 0.0,
                      0.0, 200.0, 1.0, "Torr", advanced=True,
                      help="Ne partial pressure at the operating temperature."),
        ]

    def presets(self):
        return [
            Preset("85Rb D1 cell (90 °C, 12.5 mm)",
                   values=dict(model="85Rb D1 hyperfine", temp_c=90.0, cell_mm=12.5),
                   icon="🧪", help="Thermally normalized warm-cell spectrum."),
            Preset("Single line (cold)",
                   values=dict(model="single 2-level", temp_c=25.0, cell_mm=3.0,
                               doppler="off"), icon="📏"),
        ]

    # ---- hyperfine (validated full-D1) ----
    def _compute_hyperfine(self, params):
        T = params["temp_c"] + 273.15
        sigma_v = constants.thermal_speed(T, constants.MASS_85RB)
        dopp_fwhm = np.sqrt(8 * np.log(2)) * K_VEC * sigma_v
        N = hyperfine.number_density(T)
        effects = _ne_optics(params, T)
        gamma_eff = hyperfine.self_broadened_gamma(N) + effects.fwhm_rad_s
        width = dopp_fwhm if params["doppler"] == "on" else gamma_eff

        shifts = np.array([2 * np.pi * v + effects.shift_rad_s
                           for v in hyperfine.LINE_SHIFT_HZ.values()])
        margin = max(2 * np.pi * 1.5e9, 6 * width)
        lo, hi = shifts.min() - margin, shifts.max() + margin
        n = int(np.clip((hi - lo) / (width / 8.0), 1201, 8000))
        scan = np.linspace(lo, hi, n)

        alpha, components, info = _hyperfine_alpha(
            scan, params, line_strength=1.0)
        return dict(model="hyperfine", scan=scan, alpha=alpha,
                    components={f"{Fg}-{Fe}": v for (Fg, Fe), v in components.items()},
                    L=params.get("cell_mm", 10.0) * 1e-3, T=T, **info)

    def _observables_hyperfine(self, raw, params, include_figures=True):
        x = raw["scan"] / (2 * np.pi) / 1e9                      # GHz
        alpha = raw["alpha"] * float(params.get("line_strength", 1.0))
        L = params["cell_mm"] * 1e-3            # navigate-only knob: read live
        OD = observables.optical_density(alpha, L)
        T_trans = observables.transmission(alpha, L)
        shift_hz = raw.get("optical_collisions", {}).get("shift_mhz", 0.0) * 1e6

        fig = None
        if include_figures:
            import matplotlib.pyplot as plt

            fig, (axT, axOD) = plt.subplots(2, 1, figsize=(8.5, 6.4), sharex=True)
            axT.plot(x, T_trans, color="#1f77b4", lw=1.6)
            axT.set_ylabel("Transmission")
            axT.set_ylim(-0.02, 1.04)
            axT.set_title(f"85Rb D1 hyperfine:  T = {params['temp_c']:.0f} °C,  "
                          f"L = {params['cell_mm']:.1f} mm,  "
                          f"Doppler {params['doppler']}")
            axOD.plot(x, OD, color="#d62728", lw=1.6)
            axOD.set_ylabel("Optical density  (−log₁₀T)")
            axOD.set_xlabel("Detuning  [GHz]  (ref: 87Rb F=2→F′=2)")
            for (Fg, Fe), sh in hyperfine.LINE_SHIFT_HZ.items():
                for a in (axT, axOD):
                    a.axvline((sh + shift_hz) / 1e9, color="gray", ls=":", lw=0.7)
                axOD.annotate(f"{Fg}→{Fe}′", ((sh + shift_hz) / 1e9, 0), xytext=(0, 2),
                              textcoords="offset points", ha="center", va="bottom",
                              fontsize=7, color="gray")
            fig.tight_layout()

        buffer_mhz = raw.get("buffer_gamma", 0.0) / (2 * np.pi) / 1e6
        self_gamma = raw["gamma_eff"] - GAMMA - raw.get("buffer_gamma", 0.0)
        sb_mhz = self_gamma / (2 * np.pi) / 1e6
        metrics = [
            dict(label="Peak OD", value=f"{np.nanmax(OD):.3f}",
                 help="Largest −log₁₀(T) across the four-line spectrum."),
            dict(label="Min transmission", value=f"{np.nanmin(T_trans):.3e}"),
            dict(label="Doppler FWHM", value=f"{raw['dopp_fwhm']/(2*np.pi)/1e6:.0f} MHz",
                 help="Gaussian (Doppler) width of each hyperfine line."),
        ]
        rows = "".join(
            f"| {Fg}→{Fe}′ | {(hyperfine.LINE_SHIFT_HZ[(Fg, Fe)] + shift_hz)/1e9:.3f} | "
            f"{hyperfine.CF2[(Fg, Fe)]:.4f} |\n"
            for (Fg, Fe) in hyperfine.TRANSITIONS)
        derived = derived_table([
            ("N(85Rb), pure cell", f"{raw['N']:.3e} /m³"),
            ("σ_v (1-D)", f"{raw['sigma_v']:.1f} m/s"),
            ("Doppler FWHM", f"{raw['dopp_fwhm']/(2*np.pi)/1e6:.1f} MHz"),
            ("Γ_eff / 2π (self + Ne broadened)",
             f"{raw['gamma_eff']/(2*np.pi)/1e6:.3f} MHz (+{sb_mhz:.3f})"),
            ("Ne buffer pressure", f"{params.get('ne_pressure_torr', 0.0):.0f} Torr"),
            ("Ne broadening / 2π", f"{buffer_mhz:.3f} MHz"),
            ("Natural Γ / 2π", f"{GAMMA_MHZ:.3f} MHz"),
            *_collision_rows(raw),
        ])
        lines = ("| Line | Center [GHz] | C_F² |\n|---|---|---|\n" + rows)
        view = dict(metrics=metrics, figure=fig, tables=[
            derived,
            {"title": "Hyperfine lines (relative strength)", "markdown": lines}])
        if "optical_collisions" in raw:
            view["optical_collisions"] = raw["optical_collisions"]
        if "ne_coefficients" in raw:
            view["ne_coefficients"] = raw["ne_coefficients"]
        return view

    # ---- single bare 2-level line (validation backbone) ----
    def _compute_single(self, params):
        T = params["temp_c"] + 273.15
        sigma_v = constants.thermal_speed(T, constants.MASS_85RB)
        dopp_fwhm = np.sqrt(8 * np.log(2)) * K_VEC * sigma_v
        effects = _ne_optics(params, T)
        reference = _ne_reference_selected(params)
        buffer_gamma = effects.fwhm_rad_s
        gamma_eff = GAMMA + buffer_gamma
        half = (max(10 * gamma_eff, 3.5 * dopp_fwhm)
                if params["doppler"] == "on" else 12 * gamma_eff)
        centered_scan = np.linspace(-half, half, 601)
        scan = centered_scan + effects.shift_rad_s

        probe = PROBE_RABI * GAMMA
        if params["doppler"] == "on":
            optical_hwhm = gamma_eff / 2
            radiative_gamma = GAMMA if reference else gamma_eff
            # The steady-state reduced coherence is (Δ − iγ₂)/[2(Δ² + b²)],
            # where b includes the small broadening from the fixed probe drive.
            broadened_hwhm = np.sqrt(optical_hwhm**2 + probe**2 * optical_hwhm / radiative_gamma)
            mean = doppler.maxwell_resolvent_mean(
                centered_scan + 1j * broadened_hwhm, 0.0, K_VEC * sigma_v)
            chi_bar = (mean.real + 1j * (optical_hwhm / broadened_hwhm) * mean.imag) / 2
        else:
            atom = _od_atom(GAMMA, effects, reference)
            H = np.array([[0.0, probe / 2], [probe / 2, 0.0]], dtype=complex)
            generator = core.build_liouvillian(H, atom)
            rho = core.steady_state_batched(generator, centered_scan, atom.S_v, atom.n_levels)
            chi_bar = rho[:, 1, 0] / probe
        N = species.rb85_natural_density(T)
        raw = dict(model="single", scan=scan, chi_bar=chi_bar, N=N, T=T,
                   L=params.get("cell_mm", 10.0) * 1e-3, ls=1.0,
                   sigma_v=sigma_v, dopp_fwhm=dopp_fwhm,
                   gamma_eff=gamma_eff, buffer_gamma=buffer_gamma)
        if reference:
            raw["optical_collisions"] = effects.readout()
        raw["ne_coefficients"] = _ne_record(params, T)
        return raw

    def _observables_single(self, raw, params, include_figures=True):
        x = raw["scan"] / (2 * np.pi) / 1e6                      # MHz
        alpha, _ = observables.absorption_coefficient(
            raw["chi_bar"], K_VEC, raw["N"],
            line_strength=float(params.get("line_strength", 1.0)))
        L = params["cell_mm"] * 1e-3           # navigate-only knob: read live
        OD = observables.optical_density(alpha, L)
        T_trans = observables.transmission(alpha, L)
        shift_hz = raw.get("optical_collisions", {}).get("shift_mhz", 0.0) * 1e6

        fig = None
        if include_figures:
            import matplotlib.pyplot as plt

            fig, (axT, axOD) = plt.subplots(2, 1, figsize=(8.5, 6.4), sharex=True)
            axT.plot(x, T_trans, color="#1f77b4", lw=1.8)
            axT.set_ylabel("Transmission")
            axT.set_ylim(-0.02, 1.02)
            axT.set_title(f"Single 2-level:  T = {params['temp_c']:.0f} °C,  "
                          f"L = {params['cell_mm']:.0f} mm,  "
                          f"Doppler {params['doppler']}")
            axOD.plot(x, OD, color="#d62728", lw=1.8)
            axOD.set_ylabel("Optical density  (−log₁₀T)")
            axOD.set_xlabel("Probe detuning  [MHz]")
            for a in (axT, axOD):
                a.axvline(shift_hz / 1e6, color="gray", ls=":", lw=0.8)
            fig.tight_layout()

        fwhm_mhz = fwhm_halfmax(x, OD)
        buffer_mhz = raw.get("buffer_gamma", 0.0) / (2 * np.pi) / 1e6
        metrics = [
            dict(label="Peak OD", value=f"{np.nanmax(OD):.3f}",
                 help="On-line optical density −log₁₀(T)."),
            dict(label="Min transmission", value=f"{np.nanmin(T_trans):.3f}"),
            dict(label="Line FWHM", value=f"{fwhm_mhz:.1f} MHz",
                 help="Voigt width (Doppler on) or natural Γ (Doppler off)."),
        ]
        derived = derived_table([
            ("Ne buffer pressure", f"{params.get('ne_pressure_torr', 0.0):.0f} Torr"),
            ("Ne broadening / 2π", f"{buffer_mhz:.3f} MHz"),
            ("Γ_eff / 2π", f"{raw.get('gamma_eff', GAMMA)/(2*np.pi)/1e6:.3f} MHz"),
            ("N(85Rb), natural Rb", f"{raw['N']:.3e} /m³"),
            ("σ_v (1-D)", f"{raw['sigma_v']:.1f} m/s"),
            ("Doppler FWHM", f"{raw['dopp_fwhm']/(2*np.pi)/1e6:.1f} MHz"),
            ("Natural Γ / 2π", f"{GAMMA_MHZ:.3f} MHz"),
            *_collision_rows(raw),
        ])
        view = dict(metrics=metrics, figure=fig, tables=[derived])
        if "optical_collisions" in raw:
            view["optical_collisions"] = raw["optical_collisions"]
        if "ne_coefficients" in raw:
            view["ne_coefficients"] = raw["ne_coefficients"]
        return view

    def compute(self, params):
        if params.get("model", "85Rb D1 hyperfine") == "single 2-level":
            return self._compute_single(params)
        return self._compute_hyperfine(params)

    def observables(self, raw, params, include_figures=True):
        if raw.get("model") == "single":
            return self._observables_single(
                raw, params, include_figures=include_figures)
        return self._observables_hyperfine(
            raw, params, include_figures=include_figures)

LAMBDA_GENERIC = "Generic"
# Atom / Isotope rows of the Λ species knob (rendered as two selectors).
LAMBDA_ATOM_MENU = (
    ("Rb", "Natural", "Rb (natural)", {}),
    ("Rb", "85", "⁸⁵Rb", {}),
    ("Rb", "87", "⁸⁷Rb", {}),
    ("Cs", "133", "¹³³Cs", {}),
    (LAMBDA_GENERIC, LAMBDA_GENERIC, LAMBDA_GENERIC, {}),
)


def _medium_from_params(params, default_temp_c=50.0):
    """Scalar D-line medium used by the Lambda/Rydberg linear readout models."""
    T = float(params.get("temp_c", default_temp_c)) + 273.15
    line = params.get("line", "D1")
    key = params.get("species", "Rb (natural)")
    if key == LAMBDA_GENERIC:
        N = species.rb85_natural_density(T)
        medium = dict(
            key=key, label=key, line=line, T=T, N=N,
            gamma=GAMMA, gamma_mhz=GAMMA_MHZ, k_vec=K_VEC, omega0=OMEGA_D1,
            dipole=constants.DIPOLE_D1, mass=constants.MASS_85RB,
            ground_hf_hz=constants.NU_GROUND_HF,
        )
        medium["disclosure"] = _medium_disclosure(
            key, line, T, N, [(species.RB85, species.RB85.abundance)], species.RB85,
            constants.MASS_85RB, generic=True)
        return medium

    comps = species.SPECIES.get(key, species.SPECIES["Rb (natural)"])
    density_mode = _isotope_density_mode(params)
    iso_ref = max(comps, key=lambda item: item[1])[0]
    Je, nu0, gamma_mhz, _, _ = iso_ref.line(line)
    gamma = gamma_mhz * MHZ
    lam = constants.C_LIGHT / nu0
    total_weight = sum(weight for _, weight in comps)
    if density_mode == species.ISOTOPE_DENSITY_CELL:
        N = sum(species.number_density(iso, T) * weight for iso, weight in comps)
        mass = sum(iso.mass * weight for iso, weight in comps) / max(total_weight, 1e-30)
    else:
        # I1 selected density: the isotope's natural share of the vapour only.
        comps = [(iso, iso.abundance) for iso, _ in comps]
        N = sum(density for _, density in species.isotope_densities(
            species.isotope_key(iso_ref) if len(comps) == 1 else key, T, density=density_mode))
        mass = (sum(iso.mass * weight for iso, weight in comps)
                / max(sum(weight for _, weight in comps), 1e-30))
    dipole = np.sqrt(species.reduced_dipole_sq(gamma, lam, iso_ref.Jg, Je))
    return dict(
        key=key, label=key, line=line, T=T, N=N, gamma=gamma,
        gamma_mhz=gamma_mhz, k_vec=2 * np.pi / lam, omega0=2 * np.pi * nu0,
        dipole=dipole, mass=mass,
        ground_hf_hz=(iso_ref.I + 0.5) * iso_ref.A_S * 1e6,
        disclosure=_medium_disclosure(key, line, T, N, comps, iso_ref, mass,
                                      density_mode=density_mode),
    )


ISOTOPE_MODEL_EFFECTIVE = "effective"
ISOTOPE_MODEL_RESOLVED = "resolved"
ISOTOPE_MODELS = (ISOTOPE_MODEL_EFFECTIVE, ISOTOPE_MODEL_RESOLVED)


def _isotope_density_mode(params):
    mode = params.get("isotope_density", species.ISOTOPE_DENSITY_CELL)
    if mode not in species.ISOTOPE_DENSITY_MODES:
        raise ValueError(f"isotope_density must be one of {species.ISOTOPE_DENSITY_MODES}")
    return mode


def _isotope_model(params):
    model = params.get("isotope_model", ISOTOPE_MODEL_EFFECTIVE)
    if model not in ISOTOPE_MODELS:
        raise ValueError(f"isotope_model must be one of {ISOTOPE_MODELS}")
    return model


def _isotope_medium(iso, density_m3, line, T):
    """Scalar Λ medium of one isotope with its own constants and density (I1)."""
    Je, nu0, gamma_mhz, _, _ = iso.line(line)
    gamma = gamma_mhz * MHZ
    lam = constants.C_LIGHT / nu0
    key = species.isotope_key(iso)
    return dict(
        key=key, label=key, line=line, T=T, N=float(density_m3), gamma=gamma,
        gamma_mhz=gamma_mhz, k_vec=2 * np.pi / lam, omega0=2 * np.pi * nu0,
        dipole=np.sqrt(species.reduced_dipole_sq(gamma, lam, iso.Jg, Je)), mass=iso.mass,
        ground_hf_hz=species.ground_splitting_hz(iso), isotope=iso,
    )


def _medium_disclosure(key, line, T, N, comps, iso_ref, mass, *, generic=False,
                       density_mode=species.ISOTOPE_DENSITY_CELL):
    """What the scalar Λ medium's density, mass and transition stand for (DAG I0).

    Display only: the returned record describes the values already in use.
    ``density_m3`` is the N the model uses; ``isotope_density_m3`` splits it by
    isotope, and ``rb85_density_m3`` is the ⁸⁵Rb share alone, so a reader can
    see the natural-mixture factor before any change of convention (I1/I2).
    """
    parts = {iso.label: float(species.number_density(iso, T) * weight) for iso, weight in comps}
    natural_85 = float(species.rb85_natural_density(T))
    if generic:
        density_basis = ("⁸⁵Rb share of natural Rb vapour (natural abundance × total Rb "
                         "density); ⁸⁷Rb atoms are not counted")
        mass_basis = "⁸⁵Rb mass"
        target = ("⁸⁵Rb D1 constants (Γ, dipole, wavelength, ground splitting); "
                  "the line selector does not change them")
    elif len(comps) > 1:
        density_basis = ("total of every isotope at natural abundance, used as one "
                         "effective atom")
        mass_basis = "abundance-weighted mean mass"
        target = (f"{iso_ref.label} {line} constants (dominant isotope); the other "
                  "isotopes' lines are not modelled separately")
    elif density_mode == species.ISOTOPE_DENSITY_NATURAL_SHARE:
        density_basis = (f"selected {iso_ref.label} share of natural vapour (natural "
                         "abundance × vapour density); other isotopes not counted")
        mass_basis = f"{iso_ref.label} mass"
        target = f"{iso_ref.label} {line} constants"
    else:
        density_basis = f"isotopically pure {iso_ref.label} cell (full vapour density)"
        mass_basis = f"{iso_ref.label} mass"
        target = f"{iso_ref.label} {line} constants"
    return dict(
        species=key, line=line, temp_k=float(T),
        density_m3=float(N), density_basis=density_basis,
        isotope_density_m3=parts,
        rb85_density_m3=parts.get(species.RB85.label, 0.0) if not generic else float(N),
        natural_rb85_density_m3=natural_85,
        density_over_natural_rb85=float(N / natural_85) if natural_85 > 0 else float("nan"),
        mass_u=float(mass / constants.ATOMIC_MASS_UNIT), mass_basis=mass_basis,
        transition_target=target, transition_isotope=iso_ref.label,
    )


def medium_disclosure_rows(disclosure):
    """Table rows for the Λ details table (DAG I0)."""
    if not disclosure:
        return []
    rows = [
        ("Density used", f"{disclosure['density_m3']:.3e} /m³: {disclosure['density_basis']}"),
    ]
    parts = disclosure["isotope_density_m3"]
    if len(parts) > 1:
        rows.append(("Density by isotope", ", ".join(
            f"{label} {value:.3e} /m³" for label, value in parts.items())))
    rows += [
        ("Density / natural ⁸⁵Rb share", f"{disclosure['density_over_natural_rb85']:.4f}"),
        ("Mass", f"{disclosure['mass_u']:.4f} u ({disclosure['mass_basis']})"),
        ("Transition constants", disclosure["transition_target"]),
    ]
    return rows


def _mkey(params, new_key, old_key, scale, default):
    """Read a physical-unit key, with old Gamma-unit Lambda params as fallback."""
    if new_key in params:
        return float(params[new_key])
    if old_key in params:
        return float(params[old_key]) * scale
    return default


# =========================================================
# Λ system — EIT / AT / CPT (one engine, three presentations)
# =========================================================
LAMBDA_COUPLING_POWER_REF_MW = 1.0
LAMBDA_COUPLING_DIAMETER_REF_MM = 1.0
LAMBDA_AUTO_DOPPLER = "Automatic"
LAMBDA_JOINT_MAXWELL = "Joint Maxwell (reference)"
LAMBDA_MAX_ANGLE_MRAD = 20.0


GROUND_FROM_BEAM = "Beam transit"
GROUND_MANUAL = "Manual"
RABI_FROM_BEAM = "Beam power"
RABI_MANUAL = "Manual"


class LambdaScheme(Scheme):
    cluster = "A — Absorption"
    cache_version = "physical-units-v11-transit-provenance"
    defaults_version = "physical-units-v3"
    supports_headless_observables = True
    model_comparison_parameter = "coupling_power_mw"
    model_comparison_controls = ("lambda_compare",)
    workspace_inputs = ("coupling_power_mw",)

    _TITLE = {
        "eit": "Electromagnetically induced transparency (EIT)",
        "at":  "Autler-Townes splitting (AT)",
        "cpt": "Coherent population trapping (CPT)",
    }
    _CAPTION = {
        "eit": ("Λ system: a strong coupling field opens a transparency "
                "window for a weak probe at two-photon resonance."),
        "at":  ("Strong coupling dresses the excited state; the weak-probe "
                "absorption line splits into a doublet separated by ≈ Ω_c."),
        "cpt": ("Narrow two-photon (Raman) scan: atoms are pumped into a "
                "dark state, giving a sub-natural absorption dip."),
    }

    # Per-regime defaults converted from the old Gamma-unit controls into lab units.
    # power_mw (2026-12-08): coupling power that gives roughly the former regime
    # anchors (3, 8, 1 Gamma) from first principles for Rb D1 at 1 mm; oc_mhz is
    # only the manual-override default.
    _DEF = {
        "eit": dict(oc_mhz=3.0 * GAMMA_MHZ, gg_khz=0.01 * GAMMA_MHZ * 1e3, power_mw=0.32,
                    temp=50.0, cell=15.0, dopp="on"),
        "at":  dict(oc_mhz=8.0 * GAMMA_MHZ, gg_khz=0.01 * GAMMA_MHZ * 1e3, power_mw=2.26,
                    temp=25.0, cell=3.0, dopp="off"),
        "cpt": dict(oc_mhz=1.0 * GAMMA_MHZ, gg_khz=0.005 * GAMMA_MHZ * 1e3, power_mw=0.04,
                    temp=25.0, cell=3.0, dopp="off"),
    }

    def __init__(self, mode=None):
        self.mode = mode                       # None → merged EIT/AT/CPT dropdown entry
        if mode is None:
            self.name = "lambda"
            self.title = "Λ coherence (EIT / AT / CPT)"
            self.caption = ("One Λ system, three regimes of the same coupling field Ω_c: a "
                            "weak coupling opens an EIT transparency window, a strong one "
                            "splits the line into an Autler-Townes doublet, and a narrow "
                            "two-photon scan reveals the CPT dark resonance.")
        else:
            self.name = mode
            self.title = self._TITLE[mode]
            self.caption = self._CAPTION[mode]

    def _mode(self, params):
        """Effective regime: pinned (alias instance) or the merged `view` knob."""
        return self.mode or str(params.get("view", "eit")).lower()

    def atom_conditions(self, params):
        fields = ("species", "line", "temp_c", "cell_mm")
        # The Generic medium uses the 85Rb D1 constants even if the last
        # real atom selected D2. Preserve that selection for the return trip.
        fixed = {"Transition line": "D1"} if params.get("species") == LAMBDA_GENERIC else {}
        return dict(fields=tuple(name for name in fields if name not in self.comparison_input_names(params)),
                    line="line", fixed=fixed)

    def condition_groups(self, params):
        note = ""
        if params.get("doppler") == "off" and params.get("lambda_compare") == "Beam angle":
            note = "Turn on Doppler averaging to see the effect of beam angle."
        return (
            beam_conditions("Coupling Beam", "coupling_power_mw", diameter="coupling_diameter_mm",
                            extra=("coupling_detuning_mhz", "beam_angle_mrad"), note=note),
            dict(title="Cell environment", fields=("optical_collision_model", "ne_pressure_torr"),
                 advanced=True),
            dict(title="Velocity averaging", fields=("doppler", "angled_doppler_model"),
                 advanced=True),
        )

    def inactive_controls(self, params):
        inactive = set()
        if params.get("species") == LAMBDA_GENERIC:
            inactive.add("line")
        if params.get("lambda_compare") != "Beam angle":
            if params.get("doppler") == "off":
                inactive.add("beam_angle_mrad")
            if (not params.get("beam_angle_mrad", 0.)
                    and params.get("angled_doppler_model", LAMBDA_AUTO_DOPPLER) == LAMBDA_AUTO_DOPPLER):
                inactive.add("angled_doppler_model")
        return inactive

    def condition_options(self, params):
        # Automatic already chooses Joint Maxwell at nonzero angle. A pinned
        # reference or an existing angle scan remains inspectable and editable.
        options = {}
        if params.get("angled_doppler_model") != LAMBDA_JOINT_MAXWELL:
            options["angled_doppler_model"] = (LAMBDA_AUTO_DOPPLER, "Scalar")
        if params.get("doppler") == "off" and params.get("lambda_compare") != "Beam angle":
            options["lambda_compare"] = ("Coupling power", "Detuning map")
        return options

    def inline_condition_names(self, params):
        from .lambda_comparison import comparison_key
        return (comparison_key(params),)

    def comparison_input_names(self, params):
        from .lambda_comparison import comparison_key
        return tuple(dict.fromkeys(("coupling_power_mw", comparison_key(params))))

    def migrate_default_params(self, params):
        migrated = dict(params)
        if migrated.get("lambda_compare") == "Ground relaxation":
            migrated["lambda_compare"] = "Coupling power"
        return migrated

    def default_import_disclosure(self, raw_params, params, *, version=1):
        mode = self._mode(params)
        medium = _medium_from_params(params)
        gamma_mhz = medium["gamma_mhz"]
        applied_oc_mhz = self._coupling_rabi_from_params(
            params, gamma_mhz, self._DEF[mode]["oc_mhz"])
        applied_gg_khz = self._ground_relax_khz(params, medium, mode)
        rabi_source = params.get("coupling_rabi_source", RABI_FROM_BEAM)
        relax_source = params.get("ground_relax_source", GROUND_FROM_BEAM)
        legacy_missing = [
            key for key in ("coupling_rabi_source", "ground_relax_source")
            if key not in raw_params
        ]
        superseded = {}
        if "coupling_rabi_source" not in raw_params and "coupling_rabi_mhz" in raw_params:
            saved_oc = float(raw_params["coupling_rabi_mhz"])
            if abs(saved_oc - applied_oc_mhz) > 1e-9:
                superseded["coupling_rabi_mhz"] = {"saved": saved_oc, "applied": float(applied_oc_mhz)}
        if "ground_relax_source" not in raw_params and "buffer_ground_relax_khz" in raw_params:
            saved_gg = float(raw_params["buffer_ground_relax_khz"])
            if abs(saved_gg - applied_gg_khz) > 1e-9:
                superseded["buffer_ground_relax_khz"] = {"saved": saved_gg, "applied": float(applied_gg_khz)}
        migrated_compare = (
            raw_params.get("lambda_compare") == "Ground relaxation"
            and params.get("lambda_compare") == "Coupling power"
        )
        parts = [
            f"Applied Ωc/2π = {applied_oc_mhz:.4g} MHz ({rabi_source}), "
            f"γgg/2π = {applied_gg_khz:.4g} kHz ({relax_source})."
        ]
        if superseded:
            notes = []
            if "coupling_rabi_mhz" in superseded:
                info = superseded["coupling_rabi_mhz"]
                notes.append(f"saved Ωc/2π {info['saved']:.4g} MHz superseded by {info['applied']:.4g} MHz")
            if "buffer_ground_relax_khz" in superseded:
                info = superseded["buffer_ground_relax_khz"]
                notes.append(f"saved γgg/2π {info['saved']:.4g} kHz superseded by {info['applied']:.4g} kHz")
            parts.append("Legacy values superseded: " + "; ".join(notes) + ".")
        if migrated_compare:
            parts.append("Removed Compare choice 'Ground relaxation' mapped to 'Coupling power'.")
        parts.append(
            "Replay scope: inputs only on the current engine and grid; "
            "exact historical replay requires the original engine revision and sampler."
        )
        return dict(
            version=int(version),
            legacy_missing_keys=legacy_missing,
            applied_coupling_rabi_mhz=float(applied_oc_mhz),
            applied_coupling_rabi_source=str(rabi_source),
            applied_ground_relax_khz=float(applied_gg_khz),
            applied_ground_relax_source=str(relax_source),
            superseded=superseded,
            migrated_compare=bool(migrated_compare),
            replay_scope="inputs_only",
            exact_replay_requires=("original_engine_revision", "original_sampler"),
            message=" ".join(parts),
        )

    def param_schema(self):
        d = self._DEF[self.mode or "eit"]
        specs = []
        if self.mode is None:
            specs.append(ParamSpec(
                "view", "Regime", "Regime", "EIT", choices=("EIT", "AT", "CPT"),
                control="segmented", applies_defaults=True,
                help="EIT: weak-coupling transparency window. AT: strong-coupling "
                     "doublet (split ≈ Ω_c). CPT: narrow two-photon dark resonance. "
                     "One Λ engine — the presets set textbook values for each."))
        specs += [
            ParamSpec("lambda_compare", "Compare", "Comparison", "Coupling power",
                      choices=("Coupling power", "Beam angle", "Detuning map"),
                      recompute=False,
                      help="Compare one physical control. Detuning map uses Δp × Δc; other CPT views use δ = Δp − Δc."),
            ParamSpec("species", "Atom", "Atomic", "Rb (natural)",
                      choices=tuple(species.SPECIES_ORDER) + (LAMBDA_GENERIC,),
                      atom_menu=LAMBDA_ATOM_MENU,
                      help="Natural Rb uses abundance-weighted density. Generic uses ⁸⁵Rb D1 constants."),
            ParamSpec("line", "Transition line", "Atomic", "D1",
                      choices=("D1", "D2"),
                      help="Sets linewidth, wavelength, Doppler scale and dipole moment."),
            ParamSpec("coupling_detuning_mhz", "Coupling detuning", "Detunings", 0.0,
                      -80.0, 80.0, 0.1, "MHz"),
            ParamSpec("coupling_power_mw", "Coupling power", "Fields",
                      d["power_mw"], 0.01, 50.0, 0.01, "mW",
                      help="Coupling-field power. Ω_c follows from the Gaussian peak "
                           "intensity 2P/(πw²) and Ω = Γ√(I/2I_sat), as in FWM."),
            ParamSpec("coupling_diameter_mm", "Coupling beam diameter", "Fields",
                      LAMBDA_COUPLING_DIAMETER_REF_MM, 0.05, 5.0, 0.05, "mm",
                      help="1/e² coupling-beam diameter; sets the peak intensity and "
                           "the transit ground relaxation."),
            ParamSpec("beam_angle_mrad", "Beam angle mismatch", "Fields",
                      0.0, 0.0, LAMBDA_MAX_ANGLE_MRAD, 0.1, "mrad", advanced=True,
                      help="Included angle between probe and coupling beams. "
                           "At 0 mrad only the optical-frequency difference "
                           "contributes to the Raman Doppler width."),
            ParamSpec("coupling_rabi_source", "Coupling Rabi", "Fields", RABI_FROM_BEAM,
                      choices=(RABI_FROM_BEAM, RABI_MANUAL), advanced=True, hidden=True,
                      help="Beam power derives Ω_c from power and diameter. Manual is an API override."),
            ParamSpec("coupling_rabi_mhz", "Manual coupling Rabi", "Fields", d["oc_mhz"],
                      0.1, 120.0, 0.1, "MHz", advanced=True, hidden=True,
                      help="Ω_c/2π used only when the source is Manual."),
            ParamSpec("ground_relax_source", "Ground relaxation", "Atomic", GROUND_FROM_BEAM,
                      choices=(GROUND_FROM_BEAM, GROUND_MANUAL), advanced=True, hidden=True,
                      help="Beam transit derives the ground-coherence relaxation from the "
                           "coupling-beam diameter and temperature. Manual is an API override."),
            ParamSpec("buffer_ground_relax_khz", "Manual ground relaxation", "Atomic",
                      d["gg_khz"], 0.0, 2000.0, 1.0, "kHz", advanced=True, hidden=True,
                      help="Ground-state coherence relaxation / 2π used only when the "
                           "source is Manual; sets the EIT/CPT linewidth floor."),
            _collision_model_spec(),
            ParamSpec("ne_pressure_torr", "Ne buffer pressure", "Cell & beams", 0.0,
                      0.0, 200.0, 1.0, "Torr", advanced=True,
                      visible_if={"optical_collision_model": collisions.REFERENCE_COLLISIONS},
                      help="Ne partial pressure at the operating temperature."),
            ParamSpec("temp_c", "Temperature", "Cell & beams", d["temp"], 20.0, 200.0, 1.0, "°C"),
            ParamSpec("cell_mm", "Cell length", "Cell & beams", d["cell"], 0.5, 200.0, 0.5, "mm",
                      recompute=False),
            ParamSpec("line_strength", "Line-strength factor", "Detection & scaling", 1.0,
                      0.01, 2.0, 0.01, "", advanced=True, hidden=True, recompute=False),
            ParamSpec("doppler", "Doppler (vapor motion)", "Numerics", d["dopp"],
                      choices=("on", "off"), advanced=True),
            ParamSpec("angled_doppler_model", "Angled Doppler model", "Numerics", LAMBDA_AUTO_DOPPLER,
                      choices=(LAMBDA_AUTO_DOPPLER, "Scalar", LAMBDA_JOINT_MAXWELL), advanced=True,
                      choice_labels={LAMBDA_AUTO_DOPPLER: "Automatic (joint Maxwell at nonzero angle)",
                                     "Scalar": "Scalar (1D comparison)"},
                      visible_if={"doppler": "on"},
                      help="Automatic uses joint Maxwell averaging for nonparallel beams with Doppler on. "
                           "The optical and Raman shifts share the longitudinal velocity; "
                           "the transverse motion is averaged independently. "
                           "Angled scans can take several seconds. Select Scalar for the one-dimensional approximation."),
        ]
        return specs

    def presets(self):
        if self.mode is None:
            return []
        label = self._TITLE[self.mode].split("(")[-1].rstrip(")")
        return [Preset(f"{label} default", values=self._default_values(self.mode))]

    def _default_values(self, mode):
        d = self._DEF[mode]
        view = {"eit": "EIT", "at": "AT", "cpt": "CPT"}[mode]
        return dict(
            view=view, coupling_detuning_mhz=0.0,
            coupling_rabi_mhz=d["oc_mhz"], buffer_ground_relax_khz=d["gg_khz"],
            coupling_power_mw=d["power_mw"],
            coupling_diameter_mm=LAMBDA_COUPLING_DIAMETER_REF_MM,
            beam_angle_mrad=0.0,
            temp_c=d["temp"], cell_mm=d["cell"], doppler=d["dopp"],
            line_strength=1.0,
        )

    @staticmethod
    def _coupling_rabi_from_params(params, gamma_mhz, default_mhz):
        """Ω_c/2π in MHz.

        2026-12-08 user decision: the same first-principles conversion as FWM
        (species.pump_rabi_from_power: I = 2P/(πw²), Ω = Γ√(I/2I_sat) with the
        line's I_sat) replaces the regime anchor scaled by √P/d. A manual value
        stays as a hidden API override; legacy Gamma-unit ``coupling_rabi``
        inputs are treated as manual.
        """
        if params.get("coupling_rabi_source", RABI_FROM_BEAM) == RABI_MANUAL or (
                "coupling_rabi" in params and "coupling_rabi_mhz" not in params):
            return _mkey(params, "coupling_rabi_mhz", "coupling_rabi", gamma_mhz, default_mhz)
        medium = _medium_from_params(params)
        if medium["key"] == LAMBDA_GENERIC:
            isotope, line = species.RB85, "D1"
        else:
            components = species.SPECIES.get(medium["key"], [(species.RB85, 1.0)])
            isotope, line = max(components, key=lambda c: c[1])[0], medium["line"]
        p = float(params.get("coupling_power_mw", LAMBDA_COUPLING_POWER_REF_MW))
        d = float(params.get("coupling_diameter_mm", LAMBDA_COUPLING_DIAMETER_REF_MM))
        if not (np.isfinite(d) and d > 0):
            raise ValueError("Coupling beam diameter must be positive.")
        omega = species.pump_rabi_from_power(p, 0.5 * d, medium["gamma"], iso=isotope, line=line)
        return float(omega) / MHZ

    @staticmethod
    def _wave_numbers(medium):
        # Probe addresses the lower hyperfine ground level in this Lambda model.
        k_probe = medium["k_vec"]
        return k_probe, k_probe - 2.0 * np.pi * medium["ground_hf_hz"] / constants.C_LIGHT

    @classmethod
    def _two_photon_k_ratio(cls, params, medium):
        angle = float(params.get("beam_angle_mrad", 0.0))
        k_probe, k_coupling = cls._wave_numbers(medium)
        if angle == 0.0:
            return beam.collinear_residual_k_ratio(k_probe, k_coupling)
        # Scalar angle approximation. Joint transverse averaging is a separate model.
        return np.copysign(beam.angled_residual_k_ratio(
            k_probe, k_coupling, angle_mrad=angle), k_probe - k_coupling)

    def recommended_defaults(self, params):
        if self.mode is not None:
            return {self._TITLE[self.mode].split("(")[-1].rstrip(")"):
                    self._default_values(self.mode)}
        return {
            "EIT": self._default_values("eit"),
            "AT": self._default_values("at"),
            "CPT": self._default_values("cpt"),
        }

    def _scan(self, params, medium=None, mode=None, Oc_mhz=None, Dc_mhz=None,
              gg_khz=None):
        m = self._mode(params) if mode is None else mode
        medium = _medium_from_params(params) if medium is None else medium
        gamma_mhz = medium["gamma_mhz"]
        Oc = (self._coupling_rabi_from_params(params, gamma_mhz, self._DEF[m]["oc_mhz"])
              if Oc_mhz is None else Oc_mhz)
        Dc = (_mkey(params, "coupling_detuning_mhz", "coupling_detuning", gamma_mhz, 0.0)
              if Dc_mhz is None else Dc_mhz)
        gg_khz = (self._ground_relax_khz(params, medium, m)
                  if gg_khz is None else gg_khz)
        gg = gg_khz / (gamma_mhz * 1e3)
        Oc_g = Oc / gamma_mhz
        Dc_g = Dc / gamma_mhz
        if m == "cpt":
            dark = gg + Oc_g**2          # power-broadened dark width (Gamma units)
            half = max(0.05, 12.0 * dark)
        elif m == "at":
            half = max(10.0, 3.0 * Oc_g)
        else:
            half = max(8.0, 4.0 * Oc_g)
        if m == "at":
            offsets = np.linspace(-half, half, 601)
        else:
            # Reserve half the points for the dark resonance, while keeping
            # the original scan extent to bracket the background and crossings.
            local = min(half, max(0.015, min(0.22, 2.0 * (gg + Oc_g**2))))
            wings = np.linspace(local, half, 151)[1:]
            offsets = np.concatenate((-wings[::-1], np.linspace(-local, local, 301), wings))
        return (Dc_g + offsets) * medium["gamma"]

    @staticmethod
    def _uses_manual_ground_relaxation(params):
        return (params.get("ground_relax_source", GROUND_FROM_BEAM) == GROUND_MANUAL
                or ("gamma_gg" in params and "buffer_ground_relax_khz" not in params))

    def _ground_relax_khz(self, params, medium, mode):
        """Ground-coherence relaxation / 2π in kHz.

        2026-12-08 user decision: ballistic Gaussian transit of the coupling beam
        (1/e² radius = coupling diameter / 2) instead of a free rate. Buffer-gas
        diffusion is outside this model.
        """
        if self._uses_manual_ground_relaxation(params):
            return _mkey(params, "buffer_ground_relax_khz", "gamma_gg",
                         medium["gamma_mhz"] * 1e3, self._DEF[mode]["gg_khz"])
        diameter_mm = float(params.get("coupling_diameter_mm", LAMBDA_COUPLING_DIAMETER_REF_MM))
        rate = transit.gaussian_transit_rate_s(diameter_mm * 5e-4, medium["T"], medium["mass"])
        return rate / KHZ

    def preview_profile(self, params):
        from ..preview import Profile, transmission
        return Profile(transmission("lambda_readout", "x_mhz", "MHz"), numpy_only=True)

    @staticmethod
    def _joint_selected(params):
        model = params.get("angled_doppler_model", LAMBDA_AUTO_DOPPLER)
        return model == LAMBDA_JOINT_MAXWELL or (
            model == LAMBDA_AUTO_DOPPLER and params.get("doppler", "off") == "on"
            and float(params.get("beam_angle_mrad", 0.0)) != 0.0)

    def compute(self, params):
        return self._solve(params)

    def _solve(self, params, scan=None, *, _medium=None, _oc_mhz=None, _dc_shift_mhz=0.0):
        """Native solve; an explicit probe `scan` [rad/s] replaces the default grid.

        Each scan point is solved independently (stationary or the guarded
        per-row Maxwell mean), so a supplied grid evaluates the same model at
        those detunings. Joint Maxwell convergence is judged over the whole
        grid and is not available for supplied grids. ``isotope_model=
        "resolved"`` sums isotope responses (:meth:`_solve_resolved`); the
        private keywords are that sum's per-isotope medium, Rabi and coupling
        detuning shift.
        """
        if (_medium is None and _isotope_model(params) == ISOTOPE_MODEL_RESOLVED
                and params.get("species", "Rb (natural)") != LAMBDA_GENERIC):
            return self._solve_resolved(params, scan)
        medium = _medium_from_params(params) if _medium is None else _medium
        gamma = medium["gamma"]
        gamma_mhz = medium["gamma_mhz"]
        mode = self._mode(params)
        Oc_mhz = (self._coupling_rabi_from_params(params, gamma_mhz, self._DEF[mode]["oc_mhz"])
                  if _oc_mhz is None else _oc_mhz)
        Dc_mhz = _mkey(params, "coupling_detuning_mhz", "coupling_detuning", gamma_mhz, 0.0)
        if _dc_shift_mhz:
            Dc_mhz = Dc_mhz + _dc_shift_mhz
        gg_khz = self._ground_relax_khz(params, medium, mode)
        angle_mrad = float(params.get("beam_angle_mrad", 0.0))
        doppler_on = params.get("doppler", "off") == "on"
        joint_selected = self._joint_selected(params)
        if joint_selected and doppler_on and not 0.0 <= angle_mrad <= LAMBDA_MAX_ANGLE_MRAD:
            raise ValueError(f"Joint Maxwell beam angle must be in [0, {LAMBDA_MAX_ANGLE_MRAD:g}] mrad.")
        two_photon_k_ratio = self._two_photon_k_ratio(params, medium)
        reference = _ne_reference_selected(params)
        effects = None
        if reference:
            components = species.SPECIES.get(medium["key"], [(species.RB85, 1.0)])
            isotope = max(components, key=lambda component: component[1])[0]
            line = "D1" if medium["key"] == LAMBDA_GENERIC else medium["line"]
            effects = _ne_optics(params, medium["T"], isotope.name, line)
        elastic_hwhm = effects.optical_dephasing_rad_s if effects is not None else 0.0
        shift = effects.shift_rad_s if effects is not None else 0.0
        atom = atoms.lambda3(
            gamma_gg=gg_khz * KHZ, gamma=gamma,
            two_photon_doppler_ratio=two_photon_k_ratio).with_optical_dephasing(elastic_hwhm)
        Oc = Oc_mhz * MHZ
        Dc = Dc_mhz * MHZ
        probe = PROBE_RABI * gamma

        def build_H0(s):
            H = np.zeros((3, 3), dtype=complex)
            H[1, 1] = Dc - s                      # common optical shift cancels in Raman detuning
            H[2, 2] = shift
            H[0, 2] = H[2, 0] = probe / 2
            H[1, 2] = H[2, 1] = Oc / 2
            return H

        if scan is None:
            scan = self._scan(
                params, medium=medium, mode=mode, Oc_mhz=Oc_mhz,
                Dc_mhz=Dc_mhz, gg_khz=gg_khz)
        elif joint_selected and doppler_on and angle_mrad != 0.0:
            raise ValueError("Joint Maxwell averaging is judged over the native scan only.")
        scan_shift = core.comm_super(np.diag([0.0, 0.0, 1.0]))
        fallback = []
        affine = affine_doppler.AffineScan(atom, build_H0, (2, 0), probe, scan_shift)
        if params.get("doppler", "off") == "on":
            temperature = params["temp_c"] + 273.15
            chi_bar = affine.maxwell_mean(
                scan, temperature, medium["mass"], medium["k_vec"], fallback_rows=fallback)
        else:
            chi_bar = affine.stationary(scan)
        raw = dict(scan=scan, chi_bar=chi_bar, N=medium["N"], T=medium["T"], Dc=Dc,
                    L=params.get("cell_mm", 10.0) * 1e-3, ls=1.0,
                    gamma=gamma, gamma_mhz=gamma_mhz, k_vec=medium["k_vec"],
                    omega0=medium["omega0"], dipole=medium["dipole"],
                    medium_label=medium["label"], line=medium["line"],
                    medium_disclosure=medium.get("disclosure"),
                    coupling_rabi_mhz=Oc_mhz, buffer_ground_relax_khz=gg_khz,
                    coupling_rabi_source=params.get("coupling_rabi_source", RABI_FROM_BEAM),
                    ground_relaxation_source=("Historical explicit rate"
                                              if self._uses_manual_ground_relaxation(params)
                                              else "Gaussian coupling-beam transit"),
                    coupling_power_mw=float(params.get(
                        "coupling_power_mw", LAMBDA_COUPLING_POWER_REF_MW)),
                    coupling_diameter_mm=float(params.get(
                        "coupling_diameter_mm", LAMBDA_COUPLING_DIAMETER_REF_MM)),
                    beam_angle_mrad=angle_mrad, two_photon_k_ratio=two_photon_k_ratio)
        if effects is not None:
            raw["optical_collisions"] = effects.readout()
        ne_isotope = max(species.SPECIES.get(medium["key"], [(species.RB85, 1.0)]),
                         key=lambda c: c[1])[0]
        raw["ne_coefficients"] = _ne_record(
            params, medium["T"], ne_isotope.name,
            "D1" if medium["key"] == LAMBDA_GENERIC else medium["line"], legacy_applied=False)
        if joint_selected:
            if not doppler_on:
                raw["joint_doppler"] = dict(status="doppler_off")
            elif angle_mrad == 0.0:
                raw["joint_doppler"] = dict(status="collinear_limit")
            else:
                raw["scalar_chi_bar"] = chi_bar
                raw["chi_bar"], raw["joint_doppler"] = self._joint_doppler(
                    scan, medium, angle_mrad, build_H0,
                    gg_khz * KHZ, probe, scan_shift, elastic_hwhm=elastic_hwhm)
        if fallback:
            if "scalar_chi_bar" in raw:
                raw["joint_doppler"]["scalar_reference_fallback"] = fallback
            else:
                raw["doppler_fallback"] = fallback
        return raw

    def _solve_resolved(self, params, scan=None):
        """Isotope-resolved Λ sum (DAG I1): each isotope with its own line and density.

        Every isotope is solved as its own scalar Λ (Γ, dipole, mass, ground
        splitting, Ne coefficients, transit) at the detunings that the
        reference isotope's probe and coupling lasers have for it. Physical
        susceptibilities add, χ = Σ N_j d_j² χ̄_j/(ε0 ħ), and are read with the
        single probe wavenumber of the reference isotope. A single-isotope
        species reduces to the effective model. Angled joint Maxwell averaging
        is not offered here.
        """
        key = params.get("species", "Rb (natural)")
        reference = _medium_from_params(params)
        density_mode = _isotope_density_mode(params)
        if (self._joint_selected(params) and params.get("doppler", "off") == "on"
                and float(params.get("beam_angle_mrad", 0.0)) != 0.0):
            raise ValueError("Isotope-resolved sum supports collinear beams or the scalar angle "
                             "model only; joint Maxwell averaging is not offered.")
        comps = species.isotope_densities(key, reference["T"], density=density_mode)
        iso_ref = max(species.SPECIES[key], key=lambda item: item[1])[0]
        line = reference["line"]
        mode = self._mode(params)
        if scan is None:
            scan = self._scan(params, medium=reference, mode=mode)
        manual = params.get("coupling_rabi_source", RABI_FROM_BEAM) == RABI_MANUAL or (
            "coupling_rabi" in params and "coupling_rabi_mhz" not in params)
        total = sum(density for _, density in comps)
        chi = np.zeros(len(scan), complex)
        template, components, fallback = None, [], []
        for iso, density in comps:
            medium = _isotope_medium(iso, density, line, reference["T"])
            probe_offset, coupling_offset = species.lambda_isotope_offsets_rad_s(iso, iso_ref, line)
            if manual:
                oc_mhz = self._coupling_rabi_from_params(params, medium["gamma_mhz"],
                                                         self._DEF[mode]["oc_mhz"])
            else:
                p = float(params.get("coupling_power_mw", LAMBDA_COUPLING_POWER_REF_MW))
                d = float(params.get("coupling_diameter_mm", LAMBDA_COUPLING_DIAMETER_REF_MM))
                oc_mhz = float(species.pump_rabi_from_power(
                    p, 0.5 * d, medium["gamma"], iso=iso, line=line)) / MHZ
            raw_j = self._solve(params, scan - probe_offset, _medium=medium, _oc_mhz=oc_mhz,
                                _dc_shift_mhz=-coupling_offset / MHZ)
            weight = (density * medium["dipole"] ** 2) / (total * reference["dipole"] ** 2)
            chi = chi + weight * raw_j["chi_bar"]
            if iso is iso_ref:
                template = raw_j
            for row in raw_j.get("doppler_fallback", []):
                fallback.append(dict(row, isotope=iso.label))
            components.append(dict(
                isotope=iso.label, density_m3=float(density), mass_u=float(
                    iso.mass / constants.ATOMIC_MASS_UNIT),
                probe_offset_mhz=float(probe_offset / MHZ),
                coupling_detuning_mhz=float(raw_j["Dc"] / MHZ),
                coupling_rabi_mhz=float(raw_j["coupling_rabi_mhz"]),
                ground_relax_khz=float(raw_j["buffer_ground_relax_khz"]),
                chi_weight=float(weight)))
        raw = dict(template, scan=scan, chi_bar=chi, N=float(total), dipole=reference["dipole"],
                   k_vec=reference["k_vec"], omega0=reference["omega0"],
                   gamma=reference["gamma"], gamma_mhz=reference["gamma_mhz"],
                   Dc=template["Dc"], medium_label=key)
        raw.pop("doppler_fallback", None)
        if fallback:
            raw["doppler_fallback"] = fallback
        disclosure = dict(reference["disclosure"], density_m3=float(total),
                          isotope_density_m3={c["isotope"]: c["density_m3"] for c in components})
        if len(comps) > 1:
            disclosure.update(
                density_basis=("isotope-resolved sum: each isotope at its own density, line, "
                               "mass and ground splitting; susceptibilities added"),
                mass_basis="per-isotope masses", transition_target=(
                    f"each isotope's {line} constants; detunings referenced to "
                    f"{iso_ref.label}"))
        disclosure["density_over_natural_rb85"] = (
            float(total / disclosure["natural_rb85_density_m3"])
            if disclosure["natural_rb85_density_m3"] > 0 else float("nan"))
        raw["medium_disclosure"] = disclosure
        raw["isotope_resolved"] = dict(
            model=ISOTOPE_MODEL_RESOLVED, density=density_mode, reference_isotope=iso_ref.label,
            components=components,
            composite=("chi_bar = sum_j N_j d_j^2 chi_bar_j / (N d_ref^2), read with the "
                       "reference probe wavenumber"))
        return raw

    @classmethod
    def _joint_doppler(cls, scan, medium, angle_mrad, build_H0, ground_relaxation,
                       probe, scan_shift, *, elastic_hwhm=0.0):
        k_probe, k_coupling = cls._wave_numbers(medium)
        theta = angle_mrad * 1e-3
        longitudinal = float(doppler.noncollinear_raman_shift_rad_s(
            0.0, 1.0, k_probe, k_coupling, theta))
        transverse = float(doppler.noncollinear_raman_shift_rad_s(
            1.0, 0.0, k_probe, k_coupling, theta))
        atom = atoms.lambda3(gamma_gg=ground_relaxation, gamma=medium["gamma"],
                             two_photon_doppler_ratio=longitudinal / k_probe)
        atom = atom.with_optical_dephasing(elastic_hwhm)

        def conditional_scan(vx):
            def shifted_hamiltonian(detuning):
                hamiltonian = build_H0(detuning)
                hamiltonian[1, 1] += transverse * vx
                return hamiltonian

            return affine_doppler.AffineScan(
                atom, shifted_hamiltonian, (2, 0), probe, scan_shift)

        mean, evidence = affine_doppler.joint_maxwell_mean(
            scan, medium["T"], medium["mass"], k_probe, conditional_scan)
        evidence.update(raman_rms=doppler.noncollinear_raman_rms_budget(
            medium["T"], k_probe, k_coupling, theta, medium["mass"]),
            probe_k_rad_m=k_probe, coupling_k_rad_m=k_coupling,
            longitudinal_raman_k_rad_m=longitudinal, transverse_raman_k_rad_m=transverse)
        return mean, evidence

    def map_quantities(self, params, varied_key):
        from .lambda_comparison import map_quantities
        return map_quantities(self, params, varied_key)

    def map_plane(self, params, *, varied_key, observable, x, y, current_raw=None):
        from .lambda_comparison import map_plane
        return map_plane(self, params, varied_key=varied_key, observable=observable,
                         x=x, y=y, current_raw=current_raw)

    def model_comparison(self, params, *, resolve_raw, current_raw=None, current_view=None):
        from .lambda_comparison import coupling_comparison
        return coupling_comparison(self, params, resolve_raw=resolve_raw,
                                   current_raw=current_raw, current_view=current_view)

    def observables(self, raw, params, include_figures=True):
        m = self._mode(params)
        x = raw["scan"] / (2 * np.pi) / 1e6                      # MHz
        alpha, xphys = observables.absorption_coefficient(
            raw["chi_bar"], raw.get("k_vec", K_VEC), raw["N"],
            dipole=raw.get("dipole"),
            line_strength=float(params.get("line_strength", 1.0)))
        L = params["cell_mm"] * 1e-3           # navigate-only knob: read live
        T_trans = observables.transmission(alpha, L)
        center = raw["Dc"] / (2 * np.pi) / 1e6                   # two-photon resonance, MHz

        fig = None
        if include_figures:
            import matplotlib.pyplot as plt

            fig, (axT, axD) = plt.subplots(2, 1, figsize=(8.5, 6.4), sharex=True)
            axT.plot(x, T_trans, color="#1f77b4", lw=1.8)
            axT.set_ylabel("Transmission")
            axT.set_ylim(-0.02, 1.02)
            axD.plot(x, np.real(xphys), color="#9467bd", lw=1.6)
            axD.set_ylabel("Re chi  (dispersion)")
            axD.set_xlabel("Probe detuning  [MHz]")
            for a in (axT, axD):
                a.axvline(center, color="gray", ls=":", lw=0.8)
            fig.tight_layout()

        ic = int(np.argmin(np.abs(x - center)))
        window = _lambda_window_readout(x, T_trans, xphys, ic, raw, L) if m != "at" else None
        joint = raw.get("joint_doppler")
        joint_failed = joint is not None and joint["status"] == "not_converged"
        static_fallback = raw.get("doppler_fallback", [])
        longitudinal = (joint or {}).get("longitudinal_fallback", [])
        scalar_reference = (joint or {}).get("scalar_reference_fallback", [])
        integration_issue = None
        if joint_failed:
            integration_issue = "Joint Maxwell refinement exceeded its bound."
        if any(r["status"] == "unresolved" for r in (*static_fallback, *longitudinal)):
            integration_issue = "Longitudinal Doppler refinement reached its class cap."
        if integration_issue and window is not None:
            window.update(status="velocity_not_converged", width_mhz=None,
                          group_index=None, group_delay_s=None,
                          reason=f"Withheld: {integration_issue}")
        metrics = self._metrics(m, x, alpha, T_trans, ic, center, raw, params, window,
                                integration_issue=integration_issue, joint_failed=joint_failed)
        details = [
            ("Medium", "Generic (⁸⁵Rb D1 constants)" if raw.get("medium_label") == LAMBDA_GENERIC
             else f"{raw.get('medium_label', '85Rb')} {raw.get('line', 'D1')}"),
            ("Γ / 2π", f"{raw.get('gamma_mhz', GAMMA_MHZ):.4f} MHz"),
            ("Ω_c / 2π", f"{raw['coupling_rabi_mhz']:.4f} MHz"),
            ("Coupling Rabi source", raw.get("coupling_rabi_source", RABI_FROM_BEAM)),
            ("Coupling power", f"{raw['coupling_power_mw']:.3f} mW"),
            ("Coupling beam diameter", f"{raw['coupling_diameter_mm']:.3f} mm"),
            ("Beam angle mismatch", f"{raw.get('beam_angle_mrad', 0.0):.3f} mrad"),
            ("Scalar residual k / k" if "scalar_chi_bar" in raw else "Residual two-photon k / k",
             f"{raw.get('two_photon_k_ratio', 0.0):.3e}"),
            ("Ground relaxation / 2π", f"{raw['buffer_ground_relax_khz']:.3f} kHz"),
            ("Ground relaxation model", raw.get("ground_relaxation_source", "Unrecorded")),
            ("N", f"{raw['N']:.3e} /m³"),
            *medium_disclosure_rows(raw.get("medium_disclosure")),
        ]
        readout = dict(
            x_mhz=x, transmission=T_trans, absorption_per_m=alpha,
            dispersion=np.real(xphys), center_mhz=float(center),
            coupling_rabi_mhz=float(raw["coupling_rabi_mhz"]),
            coupling_rabi_source=raw.get("coupling_rabi_source", RABI_FROM_BEAM),
            coupling_power_mw=float(raw["coupling_power_mw"]),
            ground_relaxation_source=raw.get("ground_relaxation_source", "Unrecorded"),
            ground_relaxation_khz=float(raw["buffer_ground_relax_khz"]),
            regime=m, experimental_visibility="not assessed",
            window=window,
        )
        if raw.get("medium_disclosure"):
            readout["medium"] = raw["medium_disclosure"]
        if static_fallback:
            readout["doppler_fallback"] = static_fallback
        for label, rows in (("Doppler fallback", static_fallback),
                            ("Joint longitudinal fallback", longitudinal),
                            ("Scalar reference fallback", scalar_reference)):
            if rows:
                capped = sum(r["status"] == "unresolved" for r in rows)
                details.append((label, f"{len(rows)} row evaluations, {capped} unresolved, "
                                       f"largest grid {max(r['classes'] for r in rows)} classes"))
        if "optical_collisions" in raw:
            readout["optical_collisions"] = raw["optical_collisions"]
            details.extend(_collision_rows(raw))
        else:
            details.extend(_ne_record_rows(raw))
        if "ne_coefficients" in raw:
            readout["ne_coefficients"] = raw["ne_coefficients"]
        if joint is not None:
            status = joint["status"]
            readout["joint_doppler"] = joint
            details.append(("Joint Maxwell reference", status.replace("_", " ")))
            if "scalar_chi_bar" in raw:
                scalar_alpha, _ = observables.absorption_coefficient(
                    raw["scalar_chi_bar"], raw["k_vec"], raw["N"], dipole=raw["dipole"],
                    line_strength=float(params.get("line_strength", 1.0)))
                scalar_transmission = observables.transmission(scalar_alpha, L)
                scalar_scale = max(float(np.max(np.abs(raw["scalar_chi_bar"]))),
                                   np.finfo(float).tiny)
                delta = dict(
                    complex_chi_relative_max=float(np.max(np.abs(
                        raw["chi_bar"] - raw["scalar_chi_bar"]))) / scalar_scale,
                    transmission_at_resonance=float(T_trans[ic] - scalar_transmission[ic]),
                    transmission_absolute_max=float(np.max(np.abs(T_trans - scalar_transmission))),
                )
                # A missing longitudinal row invalidates a full-curve maximum.
                delta = {k: v if np.isfinite(v) else None for k, v in delta.items()}
                readout["joint_doppler"] = dict(joint, difference_from_scalar=delta)
                center_delta = delta["transmission_at_resonance"]
                details.extend([
                    ("Joint minus scalar, T at resonance",
                     f"{center_delta:+.4f}" if center_delta is not None else "unresolved"),
                    ("Raman Doppler RMS", f"{joint['raman_rms']['total_rms_hz'] / 1e3:.2f} kHz"),
                ])
        return dict(metrics=metrics, figure=fig, tables=[derived_table(details)],
                    lambda_readout=readout)

    def _metrics(self, mode, x, alpha, T_trans, ic, center, raw, params, window,
                 *, integration_issue=None, joint_failed=False):
        center_transmission = (float(T_trans[ic]) if np.isfinite(T_trans[ic]) and not joint_failed
                               else None)
        center_display = "—" if center_transmission is None else f"{center_transmission:.3f}"
        if mode == "at":
            # A real AT doublet needs two *resolved local maxima*. Taking the
            # largest sample on either side of centre always returns a nonzero
            # grid spacing, even in the weak-coupling single-peak limit.
            local = np.flatnonzero(
                (alpha[1:-1] > alpha[:-2]) & (alpha[1:-1] >= alpha[2:])) + 1
            left = local[x[local] < center]
            right = local[x[local] > center]
            resolved = False
            split = np.nan
            if not integration_issue and left.size and right.size:
                il = int(left[np.nanargmax(alpha[left])])
                ir = int(right[np.nanargmax(alpha[right])])
                valley = float(np.nanmin(alpha[il:ir + 1]))
                peak_l, peak_r = float(alpha[il]), float(alpha[ir])
                contrast_scale = max(
                    abs(peak_l), abs(peak_r), abs(valley), 1e-30)
                resolved = (
                    np.isfinite([peak_l, peak_r, valley]).all()
                    and min(peak_l - valley, peak_r - valley)
                    > 0.01 * contrast_scale
                )
                if resolved:
                    split = abs(float(x[ir] - x[il]))
            expected = raw.get("coupling_rabi_mhz",
                               params.get("coupling_rabi", 0.0) * GAMMA_MHZ)
            if not resolved:
                return [
                    dict(label="AT status", kind="status", tier="hero", tone="warn",
                         value=("velocity integration not converged" if integration_issue
                                else "doublet unresolved"),
                         help=(integration_issue or "No pair of absorption maxima with "
                               "resolvable central contrast exists in the displayed spectrum.")),
                    dict(label="AT splitting", value="—",
                         numeric_value=None, unit="MHz",
                         help=(integration_issue or "Withheld because the spectrum "
                               "does not contain a resolved Autler-Townes doublet.")),
                    dict(label="Expected ≈ Ω_c", value=f"{expected:.1f} MHz",
                         numeric_value=float(expected), unit="MHz",
                         help="Coupling Rabi frequency Ω_c/2π."),
                    dict(label="Transmission at center", value=center_display,
                         numeric_value=center_transmission, unit="1",
                         tier="hero"),
                ]
            return [
                dict(label="AT splitting", value=f"{split:.1f} MHz",
                     numeric_value=float(split), unit="MHz",
                     sample_positions=[float(x[il]), float(x[ir])],
                     help="Separation of the two absorption maxima.", tier="hero"),
                dict(label="Expected ≈ Ω_c", value=f"{expected:.1f} MHz",
                     numeric_value=float(expected), unit="MHz",
                     help="Coupling Rabi frequency Ω_c/2π."),
                dict(label="Transmission at center", value=center_display,
                     numeric_value=center_transmission, unit="1",
                     tier="hero"),
            ]
        # EIT / CPT: transparency at two-photon resonance + dark-resonance width.
        win_fwhm = window["width_mhz"]
        ng = window["group_index"]
        delay = window["group_delay_s"]
        unit = "kHz" if mode == "cpt" else "MHz"
        scale = 1e3 if mode == "cpt" else 1.0
        width_valid = window["status"] == "resolved"
        metrics = [
            dict(label="Transmission at resonance", value=center_display,
                 numeric_value=center_transmission, unit="1",
                 help="Probe transmission at two-photon resonance (transparency).",
                 tier="hero"),
            dict(label="Window FWHM",
                 value=(f"{win_fwhm*scale:.2f} {unit}" if width_valid else "—"),
                 numeric_value=float(win_fwhm*scale) if width_valid else None, unit=unit,
                 help=("Width of the transparency feature." if width_valid else
                       "Withheld until the numerical resolution checks pass."),
                 **({"tier": "hero"} if width_valid else {})),
            dict(label="Group index n_g", value=f"{ng:.3e}" if ng is not None else "—",
                 numeric_value=ng, tier="key", help="Group index at two-photon resonance."),
            dict(label="Group delay", value=f"{delay * 1e9:.3g} ns" if delay is not None else "—",
                 numeric_value=delay, unit="s", tier="key", help="Excess transit time relative to vacuum."),
            dict(label="Experimental visibility", value="Not assessed", kind="status", tone="warn",
                 evidence="detector_noise_threshold",
                 help="A calibrated detector-noise threshold was not supplied."),
        ]
        if not width_valid:
            metrics.append(dict(
                label="Window status", value=window["status"].replace("_", " "), kind="status", tone="warn",
                attach_to="Window FWHM", evidence="lambda_window_resolution",
                help=(integration_issue or "The current opacity/coupling settings do not produce a "
                      "measurable transparency-window FWHM in this scan."),
                tier="hero"))
        return metrics



def _lambda_window_readout(x, transmission, chi, center_index, raw, length):
    """Numerical support for the transparency-window and dispersion readouts."""
    out = dict(status="unresolved", width_mhz=None, half_height_mhz=None,
               max_spacing_mhz=None, samples_per_fwhm=None, edge_clearance_fwhm=None,
               group_index=None, group_delay_s=None,
               reason="Withheld: no resolved transparency-window half-height crossings in this scan.")
    peak = float(transmission[center_index])
    floor = float(np.min(transmission))
    if not np.isfinite(peak - floor) or peak - floor <= np.finfo(float).eps:
        return out
    half = (peak + floor) * 0.5
    left, _ = level_crossing(x, transmission, center_index, -1, half)
    right, _ = level_crossing(x, transmission, center_index, 1, half)
    width = right - left
    if not np.isfinite(width) or width <= 0.0:
        return out
    steps = np.diff(x)
    spans = (x[1:] > left) & (x[:-1] < right)
    max_spacing = float(np.max(steps[spans]))
    samples = width / max_spacing
    edge = min(left - x[0], x[-1] - right) / width
    out.update(width_mhz=float(width), half_height_mhz=[left, right],
               max_spacing_mhz=max_spacing,
               samples_per_fwhm=float(samples), edge_clearance_fwhm=float(edge))
    if edge < MIN_SUBDOPPLER_EDGE_CLEARANCE_FWHM:
        out["status"] = "scan_edge_limited"
        out["reason"] = (f"Withheld: {edge:.2f} FWHM clearance to nearest scan edge "
                         f"(<{MIN_SUBDOPPLER_EDGE_CLEARANCE_FWHM:g} FWHM required).")
    elif samples < 8.0:
        out["status"] = "under_resolved"
        out["reason"] = (f"Withheld: {samples:.2f} grid spacings per FWHM across half-height "
                         "crossings (<8 required).")
    else:
        ng = float(observables.group_index(
            chi, raw["scan"], raw.get("omega0", OMEGA_D1))[center_index])
        if np.isfinite(ng):
            out.update(status="resolved", group_index=ng,
                       group_delay_s=(ng - 1.0) * length / constants.C_LIGHT,
                       reason=("Linearly interpolated half-height width with >=8 grid spacings "
                               "per FWHM and >=1 FWHM clearance from both scan edges."))
        else:
            out["reason"] = "Withheld: group index at two-photon resonance is not finite."
    return out
