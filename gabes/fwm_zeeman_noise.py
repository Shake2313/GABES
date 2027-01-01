"""Langevin noise and detected squeezing of the resolved-Zeeman FWM response.

The 24-state steady state and weak response of :mod:`gabes.fwm_zeeman_response`
already give the gain. Here the same generator, state and polarization
operators give the ordered noise as well, through one adjoint solve per optical
port (:mod:`gabes.quantum.adjoint_noise`). No reservoir is added by hand and no
noise coefficient is fitted. The practical line-strength residual multiplies
the drift, both noise orderings and the pump index together, as a density does.

Opt-in calculation: no product readout calls it. Included: transit reset,
collisional dephasing, spontaneous emission, longitudinal Doppler, transverse
Raman Doppler at the pump-seed angle and the pump refractive phase. Not
included: Gaussian pump profile and overlap, pump depletion, finite-seed
saturation, pump noise and scattered pump light.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import constants, core, fwm_zeeman_gain as gain, fwm_zeeman_response as atom, hyperfine
from .quantum.adjoint_noise import PortKernels, adjoint_port_solutions, field_generator, port_kernels
from .quantum.contracts import AnalysisFrequencyAxis, GeneratorFrequencyAxis
from .quantum.readout import DetectorResponse, bright_seed_cell
from .quantum.traveling import with_axial_mismatch

MODEL_ID = "fwm-zeeman24-langevin-v1"
SIGNS = (1, -1)
MODES = ("probe", "conjugate")
# Shares of the axial mismatch in the atomic Raman Doppler shift. "both" is the
# frequency map of the gain model (beat times 1-v/c); the other two put the
# whole mismatch on one weak wavevector and bound the error of the split.
AXIAL_SHARES = {"both": 0., "conjugate": .5, "probe": -.5}
VELOCITY_STEP_M_S = 20.
VELOCITY_CUTOFF_SIGMA = 4.
TRANSVERSE_ORDER = 8
SCOPE = ("uniform pi pump at its declared Rabi frequency, prescribed and undepleted; infinitesimal "
         "weak fields; zero magnetic field; plane-wave pair in one uniform area")
AVAILABLE = "AVAILABLE"
NOT_CONVERGED = "NOT_CONVERGED"


@dataclass(frozen=True)
class ZeemanPortKernels:
    """Velocity-averaged atomic kernels at signed analysis frequencies, before density."""

    analysis_axis: AnalysisFrequencyAxis
    beat_rad_s: float                      # probe minus pump, laboratory frame
    kernels: PortKernels                   # (analysis, port, port), seconds
    mean_pump_state: np.ndarray
    maximum_residual: float
    velocity_classes: int

    @property
    def chi(self):
        """The response matrix of ``evaluate_prepared`` (probe, conjugate-star), seconds."""
        return -.5j*self.kernels.commutator


def _reflection_block(prepared):
    """The paired q=-1 block when signed m reflection maps every input to q=+1, else None.

    Requires the same signed mapping for the pump state, weak ports, sources,
    Doppler diagonals and response bases, and the gain solver's single mirror block.
    """
    m = prepared.model
    perm, sign = m.weak_mirror
    expected = atom._weak_sector_mirror(m.level_F, m.level_m, m.sectors)
    if not all(np.array_equal(x, y) for x, y in zip(expected, m.weak_mirror)):
        return None
    partner, parity = atom._magnetic_reflection(m.level_F, m.level_m)
    phase = parity[:, None]*parity
    if (not np.array_equal(m.weak_coupling, -phase*m.weak_coupling[np.ix_(partner, partner)])
            or not np.array_equal(prepared.pump_state, phase*prepared.pump_state[:, partner][:, :, partner])
            or not np.array_equal(prepared.sources[-1], -sign[:, None]*prepared.sources[1][:, perm])
            or not np.array_equal(prepared.velocity_diagonals[-1], prepared.velocity_diagonals[1][perm])):
        return None
    other = sign[:, None]*prepared.response_bases[1][np.ix_(perm, perm)]*sign
    if not np.allclose(other, prepared.response_bases[-1], rtol=4*np.finfo(float).eps, atol=0.):
        return None
    # The gain solver also checks both readout rows and a positive reset rate.
    blocks = atom._direct_blocks(prepared, use_mirror_symmetry=True)
    return blocks[0] if len(blocks) == 1 else None


def _port_residuals(base, rows, omega, x):
    """Relative defect of X(L + i omega I) + C for each port, and jointly."""
    matrix = np.broadcast_to(base, omega.shape+base.shape[-2:]).copy()
    i = np.arange(len(rows.T))
    matrix[..., i, i] += 1j*omega[..., None]
    defect = x @ matrix + rows
    norm = np.linalg.norm(matrix, axis=(-2, -1))
    size = norm[..., None]*np.linalg.norm(x, axis=-1)+np.linalg.norm(rows, axis=-1)
    ports = np.linalg.norm(defect, axis=-1)/np.maximum(size, np.finfo(float).tiny)
    size = norm*np.linalg.norm(x, axis=(-2, -1))+np.linalg.norm(rows)
    joint = np.linalg.norm(defect, axis=(-2, -1))/np.maximum(size, np.finfo(float).tiny)
    return np.max(ports.reshape(-1, len(rows)), axis=0), float(np.max(joint))


REFLECTION_PORT_TOLERANCE = 1e-12


def atomic_port_kernels(prepared, two_photon_rad_s, analysis_axis, *, temperature_K, branch=-1,
                        probe_angle_rad=0., transverse_order=TRANSVERSE_ORDER, axial_absorb="both", chunk_size=16,
                        mirror_reflection=True, reflection_log=None):
    """Gain and ordered-noise kernels from the prepared 24-state pump solution.

    A crossed probe adds the Raman Doppler shift ``-k_p sin(angle) v_x``;
    ``v_x`` is Maxwellian, independent of ``v_z``, and is integrated with
    Gauss-Hermite nodes. ``transverse_order=1`` is the collinear atomic Doppler
    model of the gain solver at any angle.

    When signed m reflection maps the q=-1 sector onto q=+1 (`_reflection_block`),
    one adjoint solve of the paired block serves both sectors. Each sector's
    solution must still meet its own equations port by port to 1e-12; otherwise,
    or on a singular pivot, the whole call is solved directly in both sectors.
    ``mirror_reflection=False`` forces the direct solve. ``reflection_log``, a list,
    receives one record per call (lab audits).
    """
    if not isinstance(analysis_axis, AnalysisFrequencyAxis):
        raise TypeError("signed laboratory RF axis required")
    if branch not in (-1, 1) or axial_absorb not in AXIAL_SHARES:
        raise ValueError(f"branch must be -1 or +1 and axial_absorb one of {tuple(AXIAL_SHARES)}")
    if isinstance(transverse_order, bool) or int(transverse_order) != transverse_order or transverse_order < 1:
        raise ValueError("positive integer transverse order required")
    model, angle = prepared.model, float(probe_angle_rad)
    if not np.isfinite(angle) or abs(angle) >= np.pi/2:
        raise ValueError("finite forward probe angle required")
    if model.provenance["transit_reset_rate_rad_s"] <= 0:
        raise ValueError("a positive transit reset is required for a unique stationary state")
    beat = branch*constants.OMEGA_HF+float(two_photon_rad_s)
    lab = beat+analysis_axis.omega_rad_s
    speed = constants.C_LIGHT*(1-prepared.frequency_doppler_scale)
    wavenumber = constants.OMEGA_D1/constants.C_LIGHT      # Doppler map only; 1e-5 relative
    nodes, node_weights = np.polynomial.hermite_e.hermegauss(int(transverse_order))
    node_weights = node_weights/node_weights.sum()
    transverse = -wavenumber*np.sin(angle)*nodes*constants.thermal_speed(
        float(temperature_K), constants.MASS_85RB)
    loop = 2*wavenumber*(1-np.cos(angle))*AXIAL_SHARES[axial_absorb]
    ports = np.stack([model.weak_coupling, model.weak_coupling.conj().T])
    block = _reflection_block(prepared) if mirror_reflection else None
    record = dict(replay=None if block is not None else ("structure" if mirror_reflection else "disabled"),
                  ports={})

    def accumulate(block):
        total, worst = None, 0.
        for start in range(0, len(speed), int(chunk_size)):
            part = slice(start, start+int(chunk_size))
            rho = prepared.pump_state[part]
            omega = (lab[None, :, None]*prepared.frequency_doppler_scale[part, None, None]
                     +loop*speed[part, None, None]+transverse[None, None, :])
            weights = prepared.velocity_weights[part, None, None]*node_weights
            left = np.swapaxes(rho[:, None]@ports, -1, -2).reshape(len(rho), 2, -1)
            right = np.swapaxes(ports@rho[:, None], -1, -2).reshape(len(rho), 2, -1)
            reflected = None
            if block is not None:
                mirror, doppler, _, readout, _ = block
                perm, sign = model.weak_mirror
                paired = np.broadcast_to(mirror, (len(rho), *mirror.shape)).copy()
                i = np.arange(len(mirror))
                paired[:, i, i] -= prepared.delta_eff_axis_rad_s[part, None]*doppler
                x = adjoint_port_solutions(paired[:, None, None], readout, omega)
                # Orthogonal polarization is odd under reflection. No conjugation.
                mapped = np.empty_like(x)
                mapped[..., perm] = -x*sign
                reflected = {-1: x, 1: mapped}
            for sector in (-1, 1):
                index = model.sectors[sector]
                base = np.broadcast_to(prepared.response_bases[sector],
                                       (len(rho), len(index), len(index))).copy()
                diagonal = np.arange(len(index))
                base[:, diagonal, diagonal] -= (prepared.delta_eff_axis_rad_s[part, None]
                                                *prepared.velocity_diagonals[sector])
                if reflected is None:
                    solutions, residual = adjoint_port_solutions(
                        base[:, None, None], prepared.readouts[sector], omega, return_residual=True)
                else:
                    solutions = reflected[sector]
                    checked, residual = _port_residuals(base[:, None, None], prepared.readouts[sector],
                                                        omega, solutions)
                    if not np.isfinite(checked).all() or max(checked) >= REFLECTION_PORT_TOLERANCE:
                        raise FloatingPointError("reflected adjoint solution misses its sector equations")
                    record["ports"][sector] = np.maximum(record["ports"].get(sector, 0.), checked).tolist()
                classes = port_kernels(left[:, None, None][..., index], right[:, None, None][..., index],
                                       solutions)
                value = PortKernels(*(np.einsum("vax,vaxij->aij", np.broadcast_to(weights, omega.shape), k)
                                      for k in (classes.commutator, classes.greater, classes.lesser)))
                total = value if total is None else total+value
                worst = max(worst, residual)
        return total, worst

    with core.blas_single_thread():
        try:
            total, worst = accumulate(block)
        except (np.linalg.LinAlgError, FloatingPointError) as exc:
            if block is None:
                raise
            record["replay"] = "pivot" if isinstance(exc, np.linalg.LinAlgError) else "residual"
            record["ports"] = {}
            total, worst = accumulate(None)
    if reflection_log is not None:
        reflection_log.append(record)
    mean = np.einsum("v,vij->ij", prepared.velocity_weights, prepared.pump_state)
    return ZeemanPortKernels(analysis_axis, beat, total, mean, worst, len(speed)*int(transverse_order))


def local_field(raw, delta_mhz, atomic, *, residual=None, include_mismatch=True):
    """Photon-flux drift and ordered noise per metre for one operating point.

    ``raw`` is the context of :func:`gabes.fwm_zeeman_gain.context_from_params`.
    ``residual`` replaces its practical line-strength residual. The probe and
    conjugate areas are equal and cancel, so a unit reference area is used.
    Returns ``(LocalNambuGenerator, record)``.
    """
    from .schemes import fwm

    context = dict(raw)
    if residual is not None:
        context["combined_line_strength_residual"] = float(residual)
    scale = gain._line_strength_residual(context)
    if not np.isfinite(scale) or scale < 0:
        raise ValueError("finite nonnegative residual required")
    center = context["raman_center_minus_GHz" if int(context["branch"]) == -1 else "raman_center_plus_GHz"]
    axis = np.array([float(center)+float(delta_mhz)*1e-3])
    _, kp, kc = fwm.seeded_option_a_wavenumbers(context["D_GHz"], axis)
    wavenumbers = np.array([kp[0], kc[0]])
    # g_i^2 N reproduces k_i chi_phys/2 with chi_phys = -2 N (d^2/3) chi/(eps0 hbar).
    coupling = np.sqrt(wavenumbers*constants.DIPOLE_D1**2/(6*constants.EPS_0*constants.HBAR))
    vacuum = float(fwm.seeded_phase_mismatch_z(
        context["D_GHz"], axis, angle_deg=context["pump_probe_angle_deg"])[0])
    index, pump = gain.pump_phase_mismatch(context, atomic.mean_pump_state)
    generator = GeneratorFrequencyAxis(
        atomic.beat_rad_s+atomic.analysis_axis.omega_rad_s, "pump-rotating 24-state frame; probe beat plus RF")
    local = field_generator(atomic.kernels, SIGNS, coupling, generator,
                            linear_density_m_inverse=hyperfine.number_density(context["temperature_K"])*scale,
                            mode_labels=MODES)
    if include_mismatch:
        local = with_axial_mismatch(local, vacuum+index)
    return local, dict(residual=scale, vacuum_mismatch_rad_m=vacuum, pump_index_mismatch_rad_m=index,
                       pump_phase=pump, wavenumbers_rad_m=wavenumbers.tolist())


def selected_point_noise(raw, delta_mhz, detector, *, residual=None, seed_fano=1.,
                         velocity_step=VELOCITY_STEP_M_S, velocity_cutoff=VELOCITY_CUTOFF_SIGMA,
                         transverse_order=TRANSVERSE_ORDER, axial_absorb="both",
                         gain_rtol=1e-3, db_atol=.01):
    """Microscopic gain and intensity-difference noise at one point, or a refusal.

    The point is solved on the declared velocity grid and on one with half the
    longitudinal step and 1.5 times the transverse nodes. It is refused
    (``NOT_CONVERGED``) if a photon gain or the quantum dB moves by more than
    the tolerances. Values are those of the refined grid.
    """
    if not isinstance(detector, DetectorResponse):
        raise TypeError("explicit detector response required")
    rf = detector.analysis_axis.omega_rad_s
    axis = AnalysisFrequencyAxis(np.unique(np.r_[-rf, 0., rf]))
    angle = np.deg2rad(float(raw["pump_probe_angle_deg"]))
    crossed = angle != 0 and transverse_order > 1
    grids = [(float(velocity_step), int(transverse_order) if crossed else 1),
             (float(velocity_step)/2, int(np.ceil(1.5*transverse_order)) if crossed else 1)]
    runs = []
    for step, nodes in grids:
        prepared = atom.prepare_response(**gain.atomic_inputs(raw, step, velocity_cutoff), mirror_pump=True)
        kernels = atomic_port_kernels(prepared, 2*np.pi*float(delta_mhz)*1e6, axis,
                                      temperature_K=raw["temperature_K"], branch=int(raw["branch"]),
                                      probe_angle_rad=angle,
                                      transverse_order=nodes, axial_absorb=axial_absorb)
        local, record = local_field(raw, delta_mhz, kernels, residual=residual)
        seed = np.sqrt(raw["input_seed_power_W"]
                       /(constants.HBAR*constants.C_LIGHT*record["wavenumbers_rad_m"][0]))
        result = bright_seed_cell(local, axis, raw["cell_length_m"], seed, detector, seed_fano=seed_fano)
        runs.append(dict(result, local=local, record=record, atomic=kernels))
    coarse, fine = runs
    gains = ("probe_photon_gain", "conjugate_photon_gain")
    gain_change = max(abs(coarse[k]-fine[k])/max(abs(fine[k]), np.finfo(float).tiny) for k in gains)
    db_change = float(np.max(np.abs(coarse["spectrum"].quantum_db-fine["spectrum"].quantum_db)))
    passed = bool(gain_change <= gain_rtol and db_change <= db_atol)
    base = dict(
        model_id=MODEL_ID, scope=SCOPE, delta_mhz=float(delta_mhz), seed_fano=float(seed_fano),
        axial_absorb=axial_absorb, **fine["record"],
        convergence=dict(grids=[dict(velocity_step_m_s=s, transverse_order=n) for s, n in grids],
                         max_gain_relative_change=gain_change, max_quantum_db_change=db_change,
                         gain_rtol=gain_rtol, db_atol=db_atol, passed=passed),
        maximum_adjoint_residual=fine["atomic"].maximum_residual, experimental_validation=False)
    if not passed:
        return dict(base, available=False, status=NOT_CONVERGED,
                    reasons=["velocity refinement changed gains or noise beyond tolerance"])
    return dict(base, available=True, status=AVAILABLE, reasons=[],
                **{k: fine[k] for k in gains}, detection=fine["spectrum"].detection_record(),
                local=fine["local"], transfer=fine["transfer"])
