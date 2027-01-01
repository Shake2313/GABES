"""Classical polarization self-rotation from the existing atomic response.

The returned slope can parameterize an explicitly conditional Gaussian shear.
It is not a field-noise covariance or a microscopic squeezing prediction.
Optical excitation is eliminated in the weak-excitation approximation; ground
optical pumping is retained. The local pump is uniform along the cell. No
finite-RF atomic response, optical saturation, or Langevin diffusion is added.
"""
from __future__ import annotations

import math

import numpy as np

from . import beam, constants, core, magneto_multilevel, species
from .magneto_optical import assemble_optical_generator
from .psr_conventions import circular_to_jones, jones_from_angles, jones_to_circular, stokes_rates
from .preview import checkpoint


DEFAULT_INTENSITY_MW_CM2 = 0.1
DEFAULT_TEMP_C = 70.0
DEFAULT_CELL_LENGTH_M = 0.075
DEFAULT_GROUND_RELAXATION_HZ = 1e3
WEAK_EXCITATION_LIMIT = 0.05
UNIFORM_PUMP_OD_LIMIT = 0.3
ELLIPTICITY_DRIFT_LIMIT = 0.1
TANGENT_RESIDUAL_LIMIT = 1e-10
TANGENT_TRACE_LIMIT = 1e-10

MODEL_SCOPE = (
    "Weak-excitation multihyperfine atomic PSR; zero magnetic field, independent "
    "velocity classes and isotropic transit reset; uniform local pump. "
    "Full optical saturation, longitudinal pump evolution, finite-RF response "
    "and atomic Langevin diffusion are omitted. A Gaussian shear based on this "
    "classical DC slope is a separate conditional model."
)


def _stokes_rates(qwp_deg, chi_plus, chi_minus, wave_number_per_m):
    """Local azimuth/ellipticity rates from dE_q/dz = i k chi_q E_q / 2.

    E_+ = (E_x-i E_y)/sqrt(2), S3 = 2 Im(E_x* E_y),
    psi = atan2(S2,S1)/2 and epsilon = asin(S3/S0)/2.
    With the shared QWP convention epsilon is -qwp_deg near linear input.
    All rates have units 1/m; angles are radians.
    """
    polarization = magneto_multilevel._polarization(qwp_deg)
    ep, em = polarization[1], polarization[-1]
    dep = 0.5j * wave_number_per_m * chi_plus * ep
    dem = 0.5j * wave_number_per_m * chi_minus * em
    return stokes_rates(circular_to_jones(ep, em), circular_to_jones(dep, dem))


def _optical_generator_tangent(atom, resolvents, p0, dp, omega_scale_sq):
    """Exact dL/deps of assemble_optical_generator by sesquilinear polarization.

    For F(p) = |p_+|^2 M_++ + |p_-|^2 M_-- + p_+ p_-* M_+- + p_- p_+* M_-+:
      d(|p_+-|^2)/deps = 2 Re(p_+-* dp_+-)
      z = dp_+ p_-* + p_+ dp_-*
      dF/deps = d_pp L(1,0) + d_mm L(0,1)
                + Re(z) * 0.5*(L(1,1) - L(1,-1))
                + Im(z) * 0.5*(L(1,-i) - L(1,i)).
    At linear input along pure ellipticity (eps=0), z == 0 so the cross terms
    drop out without extra generator assemblies.
    """
    def eval_L(pp, pm):
        return assemble_optical_generator(atom, resolvents, {1: pp, -1: pm}, omega_scale_sq)

    d_pp = 2.0 * (p0[1].conjugate() * dp[1]).real
    d_mm = 2.0 * (p0[-1].conjugate() * dp[-1]).real
    z_pm = dp[1] * p0[-1].conjugate() + p0[1] * dp[-1].conjugate()
    result = d_pp * eval_L(1.0, 0.0) + d_mm * eval_L(0.0, 1.0)
    if z_pm.real != 0.0:
        result = result + z_pm.real * 0.5 * (eval_L(1.0, 1.0) - eval_L(1.0, -1.0))
    if z_pm.imag != 0.0:
        result = result + z_pm.imag * 0.5 * (eval_L(1.0, -1j) - eval_L(1.0, 1j))
    return result


def _polarization_and_tangent(azimuth_rad, ellipticity_rad):
    """Unit Jones carrier and exact circular coefficients and d/deps."""
    jones = jones_from_angles(azimuth_rad, ellipticity_rad)
    p0 = jones_to_circular(jones)
    c_e, s_e = math.cos(ellipticity_rad), math.sin(ellipticity_rad)
    root2 = math.sqrt(2.0)
    dp = {
        1: ((c_e - s_e) / root2) * complex(math.cos(-azimuth_rad), math.sin(-azimuth_rad)),
        -1: ((-s_e - c_e) / root2) * complex(math.cos(azimuth_rad), math.sin(azimuth_rad)),
    }
    return jones, p0, dp


def _solve_psr_tangent(atom, detuning_mhz, *, intensity_mw_cm2, temp_k, density_m3,
                       ground_relaxation_hz, doppler, velocity_order, wave_number,
                       azimuth_rad=0.0, ellipticity_rad=0.0):
    """Solve stationary state and exact ellipticity tangent reusing one LU factor."""
    centroid = magneto_multilevel.component_centroid_mhz(atom)
    laser = centroid + float(detuning_mhz)
    shifts, weights, _ = magneto_multilevel.velocity_quadrature(
        atom, laser, temp_k, order=int(velocity_order), doppler=bool(doppler))
    field = float(beam.field_amplitude(intensity_mw_cm2 * 10.0))
    omega_scale = math.sqrt(atom.dipole_sq) * field / constants.HBAR
    omega_scale_sq = omega_scale ** 2
    excitation_scale = 1.0  # elastic_hwhm = 0.0; eliminated Y is already dimensionless
    prefactor = density_m3 * atom.dipole_sq / (constants.EPS_0 * constants.HBAR)

    jones, p0, dp = _polarization_and_tangent(azimuth_rad, ellipticity_rad)
    optical, eliminated, resolvents, exc0 = magneto_multilevel._optical_terms(
        atom, laser - shifts, intensity_mw_cm2, p0)
    dexc = sum(dp[q] * atom.dipoles[q].T for q in (-1, 1))
    ground = magneto_multilevel._ground_generator(atom, 0.0, ground_relaxation_hz, 0.0)
    light = optical + ground
    dlight = _optical_generator_tangent(atom, resolvents, p0, dp, omega_scale_sq)

    states, factors = core.stationary_factored(light, atom.trace)
    forcing = np.einsum("vij,vj->vi", dlight, states)
    dstates = core.stationary_response(factors, forcing)

    components, probe, diag = magneto_multilevel._readout(
        atom, states, resolvents, exc0, eliminated, weights, p0, density_m3)
    residual = np.einsum("vij,vj->vi", light, states)
    diag["steady_state_relative_residual"] = float(
        np.max(np.abs(residual)) / max(1.0, float(np.max(np.abs(light)))))
    diag["excited_fraction_mean"] *= excitation_scale
    diag["excited_fraction_max"] *= excitation_scale
    diag["virtual_excitation_bound"] = excitation_scale * max(
        float(np.max(np.linalg.eigvalsh(np.einsum("vei,vej->vij", Y.conj(), Y))))
        for Y in eliminated)
    atomic_ok = (diag["min_ground_eigenvalue"] >= -1e-9
                 and max(diag[key] for key in ("trace_error", "hermiticity_error",
                                               "steady_state_relative_residual")) <= 1e-8)

    tan_res_vec = np.einsum("vij,vj->vi", light, dstates) + forcing
    tan_res = float(np.max(np.abs(tan_res_vec)) / max(1.0, float(np.max(np.abs(forcing)))))
    tan_tr = float(np.max(np.abs(dstates @ atom.trace)) / max(1.0, float(np.max(np.abs(dstates)))))

    pol0 = {q: np.zeros(states.shape[0], complex) for q in (-1, 1)}
    dpol = {q: np.zeros(states.shape[0], complex) for q in (-1, 1)}
    for gs, rs, R in zip(atom.ground_slices, atom.reduced_slices, resolvents):
        n = gs.stop - gs.start
        rho = states[:, rs].reshape(-1, n, n)
        drho = dstates[:, rs].reshape(-1, n, n)
        opt0 = np.einsum("ve,ei,vij->vej", R, exc0[:, gs], rho)
        dopt = (np.einsum("ve,ei,vij->vej", R, dexc[:, gs], rho)
                + np.einsum("ve,ei,vij->vej", R, exc0[:, gs], drho))
        for q in (-1, 1):
            pol0[q] += np.einsum("ie,vei->v", atom.dipoles[q][gs], opt0)
            dpol[q] += np.einsum("ie,vei->v", atom.dipoles[q][gs], dopt)
    avg0 = {q: prefactor * np.dot(weights, pol0[q]) for q in (-1, 1)}
    davg = {q: prefactor * np.dot(weights, dpol[q]) for q in (-1, 1)}

    # Evaluate local field propagation directly from avg0 to avoid 0/0 at circular poles.
    dep = circular_to_jones(0.5j * wave_number * avg0[1], 0.5j * wave_number * avg0[-1])
    _, az_rate, el_rate, alpha = stokes_rates(jones, dep)

    if min(abs(p0[1]), abs(p0[-1])) > 1e-12:
        chi0 = {q: avg0[q] / p0[q] for q in (-1, 1)}
        dchi = {q: (davg[q] - chi0[q] * dp[q]) / p0[q] for q in (-1, 1)}
        # Stokes-chart derivatives for |eps| < pi/4:
        #   psi_z = (k/4) Re(chi_- - chi_+)
        #   eps_z = (k/4) cos(2 eps) Im(chi_- - chi_+)
        # The extra -(k/2) sin(2 eps) Im(chi_- - chi_+) term is nonzero for eps != 0.
        g = float(0.25 * wave_number * (dchi[-1] - dchi[1]).real)
        drift = float(
            0.25 * wave_number * math.cos(2.0 * ellipticity_rad) * (dchi[-1] - dchi[1]).imag
            - 0.5 * wave_number * math.sin(2.0 * ellipticity_rad) * (chi0[-1] - chi0[1]).imag
        )
    else:
        dchi = {1: complex(math.nan, math.nan), -1: complex(math.nan, math.nan)}
        g = math.nan
        drift = math.nan

    return dict(
        chi_plus=complex(components[1]),
        chi_minus=complex(components[-1]),
        chi_probe=complex(probe),
        dchi_plus_deps=complex(dchi[1]),
        dchi_minus_deps=complex(dchi[-1]),
        g_per_m=g,
        ellipticity_drift_per_m=drift,
        azimuth_rate_per_m=float(az_rate),
        ellipticity_rate_per_m=float(el_rate),
        alpha_per_m=float(alpha),
        tangent_relative_residual=tan_res,
        tangent_trace_error=tan_tr,
        health=diag,
        atomic_ok=bool(atomic_ok),
        class_count=int(shifts.size),
    )


def compute_psr_response(
        detunings_mhz, *, isotope="Rb87", line="D1",
        intensity_mw_cm2=DEFAULT_INTENSITY_MW_CM2, temp_c=DEFAULT_TEMP_C,
        cell_length_m=DEFAULT_CELL_LENGTH_M,
        ground_relaxation_hz=DEFAULT_GROUND_RELAXATION_HZ,
        doppler=True, velocity_order=4, density_m3=None,
        azimuth_rad=0.0, ellipticity_rad=0.0):
    """Return classical local PSR slopes from the exact ellipticity tangent.

    The detuning zero is the upper ground-F optical line-strength centroid.
    Density is per isotope in m^-3; None uses the elemental vapor-pressure
    density as a pure-isotope cell. Intensity is mW/cm^2, temperature Celsius,
    length meters and the reset rate s^-1 (no 2*pi conversion).

    At each detuning, the stationary state and exact derivative with respect to
    the ellipticity angle (at fixed azimuth_rad, ellipticity_rad) share one LU
    factorization. At nonzero ellipticity the drift derivative includes the
    Stokes-chart term -(k/2) sin(2 eps) Im(chi_minus - chi_plus). Estimates
    outside applicability screens remain unchanged. Screening thresholds are
    engineering choices, not experimental validation.
    """
    delta = np.atleast_1d(np.asarray(detunings_mhz, dtype=float))
    scalars = np.asarray([intensity_mw_cm2, temp_c, cell_length_m,
                          ground_relaxation_hz, azimuth_rad, ellipticity_rad], dtype=float)
    if (delta.ndim != 1 or not delta.size or not np.all(np.isfinite(delta))
            or not np.all(np.isfinite(scalars))):
        raise ValueError("finite one-dimensional detunings and finite settings required")
    if isotope not in ("Rb85", "Rb87") or line not in ("D1", "D2"):
        raise ValueError("PSR supports Rb85/Rb87 on D1/D2")
    if intensity_mw_cm2 < 0 or cell_length_m < 0 or temp_c <= -273.15 or ground_relaxation_hz <= 0:
        raise ValueError("nonnegative intensity/length, positive temperature/reset rate required")
    if not -math.pi / 4.0 <= float(ellipticity_rad) <= math.pi / 4.0:
        raise ValueError("ellipticity_rad must be in [-pi/4, pi/4]")
    if isinstance(velocity_order, bool) or int(velocity_order) != velocity_order or not 2 <= velocity_order <= 20:
        raise ValueError("velocity_order must be an integer from 2 to 20")
    if not isinstance(doppler, (bool, np.bool_)):
        raise ValueError("doppler must be boolean")
    density = (species.number_density(species.ISOTOPES[isotope], temp_c+273.15)
               if density_m3 is None else float(density_m3))
    if not np.isfinite(density) or density < 0:
        raise ValueError("density_m3 must be finite and nonnegative")

    atom = magneto_multilevel.build_multilevel_atom(isotope, line)
    wave_number = 2*np.pi*atom.frequency_hz/constants.C_LIGHT
    temp_k = float(temp_c) + 273.15
    az_angle = float(azimuth_rad)
    el_angle = float(ellipticity_rad)
    n_det = delta.size

    g = np.full(n_det, np.nan)
    drift = np.full(n_det, np.nan)
    alpha = np.full(n_det, np.nan)
    azimuth_rates = np.full(n_det, np.nan)
    ellipticity_rates = np.full(n_det, np.nan)
    chi_plus = np.full(n_det, complex(np.nan, np.nan))
    chi_minus = np.full(n_det, complex(np.nan, np.nan))
    chi_probe = np.full(n_det, complex(np.nan, np.nan))
    dchi_plus = np.full(n_det, complex(np.nan, np.nan))
    dchi_minus = np.full(n_det, complex(np.nan, np.nan))
    tan_residual = np.full(n_det, np.nan)
    tan_trace = np.full(n_det, np.nan)

    health_keys = ("virtual_excitation_bound", "excited_fraction_mean", "excited_fraction_max",
                   "trace_error", "hermiticity_error", "steady_state_relative_residual")
    health = {key: np.full(n_det, np.nan) for key in health_keys}
    health["min_ground_eigenvalue"] = np.full(n_det, np.nan)
    atomic_valid = np.zeros(n_det, bool)
    numerical_reasons = [[] for _ in delta]
    class_counts = np.zeros(n_det, int)

    for i, detuning in enumerate(delta):
        checkpoint()
        try:
            solved = _solve_psr_tangent(
                atom, detuning,
                intensity_mw_cm2=float(intensity_mw_cm2),
                temp_k=temp_k,
                density_m3=density,
                ground_relaxation_hz=float(ground_relaxation_hz),
                doppler=bool(doppler),
                velocity_order=int(velocity_order),
                wave_number=wave_number,
                azimuth_rad=az_angle,
                ellipticity_rad=el_angle,
            )
        except (np.linalg.LinAlgError, FloatingPointError) as error:
            numerical_reasons[i].append(f"atomic solve failed: {type(error).__name__}")
            continue
        chi_plus[i] = solved["chi_plus"]
        chi_minus[i] = solved["chi_minus"]
        chi_probe[i] = solved["chi_probe"]
        dchi_plus[i] = solved["dchi_plus_deps"]
        dchi_minus[i] = solved["dchi_minus_deps"]
        g[i] = solved["g_per_m"]
        drift[i] = solved["ellipticity_drift_per_m"]
        azimuth_rates[i] = solved["azimuth_rate_per_m"]
        ellipticity_rates[i] = solved["ellipticity_rate_per_m"]
        alpha[i] = solved["alpha_per_m"]
        tan_residual[i] = solved["tangent_relative_residual"]
        tan_trace[i] = solved["tangent_trace_error"]
        class_counts[i] = solved["class_count"]
        for key in health_keys:
            health[key][i] = solved["health"][key]
        health["min_ground_eigenvalue"][i] = solved["health"]["min_ground_eigenvalue"]
        atomic_valid[i] = solved["atomic_ok"]
        if not atomic_valid[i]:
            numerical_reasons[i].append("atomic steady-state consistency failed")

    tangent_valid = (np.isfinite(tan_residual) & np.isfinite(tan_trace)
                     & (tan_residual <= TANGENT_RESIDUAL_LIMIT)
                     & (tan_trace <= TANGENT_TRACE_LIMIT))
    finite = (np.isfinite(chi_plus) & np.isfinite(chi_minus)
              & np.isfinite(chi_probe) & np.isfinite(azimuth_rates)
              & np.isfinite(ellipticity_rates) & np.isfinite(alpha)
              & np.isfinite(g) & np.isfinite(drift)
              & np.all(np.isfinite(np.stack(list(health.values()))), axis=0))
    local = dict(
        detunings_mhz=delta,
        g_per_m=g, alpha_per_m=alpha,
        tangent_relative_residual=tan_residual,
        tangent_trace_error=tan_trace,
        tangent_valid=tangent_valid,
        ellipticity_drift=drift, ellipticity_drift_per_m=drift,
        linear_azimuth_rate_per_m=azimuth_rates,
        atomic_health=health,
        tangent=dict(
            azimuth_rad=np.full(n_det, az_angle),
            ellipticity_rad=np.full(n_det, el_angle),
            chi_plus=chi_plus, chi_minus=chi_minus, chi_probe=chi_probe,
            dchi_plus_deps=dchi_plus, dchi_minus_deps=dchi_minus,
            azimuth_rate_per_m=azimuth_rates,
            ellipticity_rate_per_m=ellipticity_rates,
            tangent_relative_residual=tan_residual,
            tangent_trace_error=tan_trace,
        ),
        conditions=dict(isotope=isotope, line=line, intensity_mw_cm2=float(intensity_mw_cm2),
                        temp_c=float(temp_c), cell_length_m=float(cell_length_m), density_m3=density,
                        density_source="pure-isotope vapor-pressure density" if density_m3 is None else "specified isotope density",
                        ground_relaxation_hz=float(ground_relaxation_hz), doppler=bool(doppler),
                        velocity_order=int(velocity_order),
                        azimuth_rad=az_angle, ellipticity_rad=el_angle,
                        b_ut=0., gamma_out_hz=0., gamma_in_hz=0.),
        frequency_hz=atom.frequency_hz, reference_centroid_mhz=magneto_multilevel.component_centroid_mhz(atom),
        detuning_reference="line-strength centroid of upper ground-F optical component",
        level_counts=dict(ground=len(atom.ground), excited=len(atom.excited)),
        velocity_quadrature=dict(method="resonance-centered composite Gauss-Legendre Maxwell" if doppler else "stationary atoms",
                                 interval_order=int(velocity_order), class_counts=class_counts,
                                 convergence_status="not assessed; compare interval orders"),
        approximation_thresholds=dict(weak_excitation_bound=WEAK_EXCITATION_LIMIT,
            uniform_pump_optical_depth=UNIFORM_PUMP_OD_LIMIT, ellipticity_drift_length=ELLIPTICITY_DRIFT_LIMIT,
            tangent_residual_limit=TANGENT_RESIDUAL_LIMIT, tangent_trace_limit=TANGENT_TRACE_LIMIT,
            interpretation="conservative engineering screens, not experimental validation"),
        derivative_method="exact analytic ellipticity tangent reusing stationary LU factorization",
        phase_convention="E+ = (Ex-i Ey)/sqrt(2); S3 = 2 Im(Ex* Ey); dE_q/dz = +i k chi_q E_q/2",
        rate_convention="ground_relaxation_hz is a reset rate in s^-1; no 2pi conversion",
        model_scope=MODEL_SCOPE,
    )
    return _project_cell(local, cell_length_m, atomic_valid, finite, numerical_reasons)


def at_cell_length(response, cell_length_m):
    """Reapply the uniform-pump length and all screens to cached local slopes.

    A failed atomic point stays unavailable. Reuse the original immutable
    arrays, but never change cached conditions, masks or reason lists.
    """
    length = float(cell_length_m)
    if not np.isfinite(length) or length < 0:
        raise ValueError("finite nonnegative cell length required")
    if length == response["conditions"]["cell_length_m"]:
        return response
    valid = response["numerical_valid"]
    return _project_cell(response, length, valid, np.ones_like(valid),
                         [list(row) for row in response["numerical_reasons"]])


def _project_cell(local, cell_length_m, atomic_valid, finite, numerical_reasons):
    alpha, g = local["alpha_per_m"], local["g_per_m"]
    drift, health = local["ellipticity_drift_per_m"], local["atomic_health"]
    tangent_valid = local["tangent_valid"]
    optical_depth = alpha*cell_length_m
    with np.errstate(over="ignore", invalid="ignore"):
        transmission = np.exp(-optical_depth)
    shear, drift_length = g*cell_length_m, drift*cell_length_m
    finite = finite & np.isfinite(shear) & np.isfinite(transmission)
    numerical_valid = atomic_valid & finite
    weak_excitation = health["virtual_excitation_bound"] <= WEAK_EXCITATION_LIMIT
    uniform_pump = np.abs(optical_depth) <= UNIFORM_PUMP_OD_LIMIT
    small_drift = np.abs(drift_length) <= ELLIPTICITY_DRIFT_LIMIT
    passive_noise_valid = numerical_valid & (alpha >= -1e-10*np.maximum(1., np.abs(alpha)))
    approximation_valid = numerical_valid & tangent_valid & weak_excitation & uniform_pump & small_drift
    approximation_reasons, passive_reasons, statuses = [], [], []
    for i in range(g.size):
        if not finite[i]:
            reason = "nonfinite atomic response or propagation estimate"
            if reason not in numerical_reasons[i]:
                numerical_reasons[i].append(reason)
        reasons = []
        if numerical_valid[i] and not weak_excitation[i]:
            reasons.append("weak-excitation bound exceeds 0.05")
        if numerical_valid[i] and not uniform_pump[i]:
            reasons.append("uniform-pump screen |optical depth| <= 0.3 exceeded")
        if numerical_valid[i] and not small_drift[i]:
            reasons.append("neglected ellipticity drift screen |rate L| <= 0.1 exceeded")
        if numerical_valid[i] and not tangent_valid[i]:
            reasons.append("ellipticity tangent residual or trace check failed")
        approximation_reasons.append(reasons)
        passive_reasons.append([] if passive_noise_valid[i] else [
            "numerical response unavailable" if not numerical_valid[i]
            else "negative absorption unsupported by passive-loss noise model"])
        statuses.append("numerical failure" if not numerical_valid[i] else
                        "outside declared approximation screens" if reasons else
                        "within declared approximation screens")

    return dict(
        local, conditions=dict(local["conditions"], cell_length_m=float(cell_length_m)),
        shear=shear, optical_depth=optical_depth, transmission=transmission,
        ellipticity_drift_length=drift_length,
        numerical_valid=numerical_valid, approximation_valid=approximation_valid,
        passive_noise_valid=passive_noise_valid,
        conditional_model_applicable=approximation_valid & passive_noise_valid,
        numerical_reasons=numerical_reasons, approximation_reasons=approximation_reasons,
        passive_noise_reasons=passive_reasons, approximation_status=statuses,
    )
