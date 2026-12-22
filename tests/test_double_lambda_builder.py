"""FWM generalization G2: the parameterized double-Λ builder (gabes.atoms.double_lambda).

⟦AI⟧ Exit check of node G2: D1 2+2, D2 2+4 including the outer off-resonant F';
two-photon legs only on excited F that couple to both ground F; trace preserved.
The selection-rule table below is worked out from |ΔF| ≤ 1 alone, not from the
line strengths the builder uses.
"""
import numpy as np
import pytest

from gabes import atoms, constants, species
from gabes.core import build_liouvillian

CELLS = atoms.DOUBLE_LAMBDA_CELLS

# Expected (ground F, excited F, common excited F, off-resonant excited F) per cell,
# from I and J alone: F = |I-J| … I+J, and an F→F' leg needs |F-F'| ≤ 1.
EXPECTED = {
    ("Rb85", "D1"): ((2, 3), (2, 3), (2, 3), ()),
    ("Rb85", "D2"): ((2, 3), (1, 2, 3, 4), (2, 3), (1, 4)),
    ("Rb87", "D1"): ((1, 2), (1, 2), (1, 2), ()),
    ("Rb87", "D2"): ((1, 2), (0, 1, 2, 3), (1, 2), (0, 3)),
}


def _cell(isotope, line, **kw):
    kw.setdefault("gamma_gg", 2 * np.pi * 1e3)
    return atoms.double_lambda(isotope, line, **kw)


def _generator(cell, seed=0):
    """L = −i[H,·] + dissipator, H with hyperfine shifts and random drives on every leg."""
    rng = np.random.default_rng(seed)
    atom = cell.atom
    n = atom.n_levels
    H = np.zeros((n, n), dtype=complex)
    H[atom.ground, atom.ground] = cell.ground_energy_rad_s
    H[atom.excited, atom.excited] = cell.excited_energy_rad_s
    for g, e in cell.legs:
        H[g, e] = cell.gamma * (rng.normal() + 1j * rng.normal())
        H[e, g] = np.conj(H[g, e])
    return build_liouvillian(H, atom)


@pytest.mark.parametrize("isotope,line", CELLS)
def test_levels_follow_f_values_and_the_selection_rules(isotope, line):
    cell = _cell(isotope, line)
    fg, fe, common, off = EXPECTED[isotope, line]
    assert cell.ground_f == fg and cell.excited_f == fe
    ng = len(fg)
    assert cell.atom.n_levels == ng + len(fe) == (4 if line == "D1" else 6)
    assert cell.atom.ground == tuple(range(ng)) and cell.excited == tuple(range(ng, ng + len(fe)))
    legs = {(ig, ng + ie) for ig, g in enumerate(fg) for ie, e in enumerate(fe) if abs(g - e) <= 1}
    assert set(cell.legs) == legs
    assert [fe[e - ng] for e in cell.common_legs] == list(common)
    assert [fe[e - ng] for e in cell.off_resonant] == list(off)
    assert set(cell.common_legs) | set(cell.off_resonant) == set(cell.excited)


@pytest.mark.parametrize("isotope,line", CELLS)
def test_constants_come_from_the_isotope_record(isotope, line):
    cell = _cell(isotope, line)
    iso = species.ISOTOPES[isotope]
    Je, nu, width, A, B = iso.line(line)
    assert cell.gamma == width * species.MHZ and cell.frequency_hz == nu
    split = cell.ground_energy_rad_s[1] - cell.ground_energy_rad_s[0]
    assert split == pytest.approx(2 * np.pi * species.ground_splitting_hz(iso), rel=1e-14)
    structure = species.level_structure(isotope, line)
    per_f = {f: e for (f, _), e in zip(structure.excited, structure.excited_energy_mhz)}
    assert np.allclose(cell.excited_energy_rad_s / species.MHZ, [per_f[f] for f in cell.excited_f],
                       rtol=1e-14, atol=0.0)
    assert np.allclose(cell.line_strength.sum(axis=1), 1.0, rtol=0.0, atol=1e-14)


@pytest.mark.parametrize("isotope,line", CELLS)
def test_decay_sums_to_gamma_and_stays_in_the_model(isotope, line):
    cell = _cell(isotope, line)
    atom = cell.atom
    out = {e: 0.0 for e in atom.excited}
    for e, g, rate in atom.decay:
        assert e in atom.excited and g in atom.ground
        assert (g, e) in cell.legs                     # decays only along allowed legs
        out[e] += rate
    for e, total in out.items():
        assert total == pytest.approx(cell.gamma, rel=1e-12)
    for e in cell.off_resonant:                         # outer F' decay to their one ground F
        assert len([1 for e2, _, _ in atom.decay if e2 == e]) == 1


@pytest.mark.parametrize("isotope,line", CELLS)
def test_generator_preserves_trace_and_hermiticity(isotope, line):
    cell = _cell(isotope, line, gamma_opt=2 * np.pi * 5e6)
    n = cell.atom.n_levels
    L = _generator(cell)
    trace = np.eye(n).reshape(-1)
    scale = np.abs(L).max()
    assert np.abs(trace @ L).max() <= 1e-12 * scale       # d/dt Tr ρ = 0 for every ρ
    rng = np.random.default_rng(1)
    a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    rho = a @ a.conj().T
    rho /= np.trace(rho)
    drho = (L @ rho.reshape(-1)).reshape(n, n)
    assert np.abs(drho - drho.conj().T).max() <= 1e-12 * np.abs(drho).max()
    # Evolving a ground-state population keeps unit trace and a valid state.
    from scipy.linalg import expm
    rho0 = np.zeros((n, n), dtype=complex)
    rho0[0, 0] = 1.0
    rho_t = (expm(L * (5.0 / cell.gamma)) @ rho0.reshape(-1)).reshape(n, n)
    assert abs(np.trace(rho_t) - 1.0) <= 1e-12
    assert np.abs(rho_t - rho_t.conj().T).max() <= 1e-12
    assert np.linalg.eigvalsh(0.5 * (rho_t + rho_t.conj().T)).min() >= -1e-12


def test_ground_and_optical_dephasing_are_supplied():
    cell = _cell("Rb87", "D2", gamma_gg=7.0, gamma_opt=11.0)
    deph = {(i, j): r for i, j, r in cell.atom.dephasing}
    assert deph[0, 1] == deph[1, 0] == 7.0
    assert all(deph[g, e] == deph[e, g] == 11.0 for g in cell.ground for e in cell.excited)
    assert len(_cell("Rb87", "D2").atom.dephasing) == 2   # gamma_opt=0: ground pair only
    with pytest.raises(ValueError, match="gamma_gg"):
        atoms.double_lambda("Rb87", "D1", gamma_gg=None)


@pytest.mark.parametrize("isotope,line", [("Cs133", "D1"), ("Rb85", "D3"), ("Na23", "D1")])
def test_unsupported_cells_are_refused(isotope, line):
    with pytest.raises(ValueError, match="double-Λ builder supports"):
        atoms.double_lambda(isotope, line, gamma_gg=1.0)


def test_isotope_record_is_accepted():
    a = atoms.double_lambda(species.RB87, "D1", gamma_gg=1.0)
    b = atoms.double_lambda("Rb87", "D1", gamma_gg=1.0)
    assert a.atom.lindblad.tobytes() == b.atom.lindblad.tobytes()


@pytest.mark.parametrize("kw", [{}, dict(gamma_gg=0), dict(gamma_gg=0.0),
                                dict(gamma_gg=123.4, gamma_opt=5.6e6)])
def test_rb85_entry_is_the_rb85_d1_cell(kw):
    old = atoms.double_lambda_rb85(**kw)
    cell = atoms.double_lambda("Rb85", "D1", gamma_gg=kw.get("gamma_gg", constants.GAMMA_GG),
                               gamma_opt=kw.get("gamma_opt", 0.0))
    assert old.name == "double_lambda_rb85"
    assert old.labels == ("F=2", "F=3", "F'=2", "F'=3")
    assert (old.ground, old.excited) == ((0, 1), (2, 3))
    assert old.decay == cell.atom.decay and old.dephasing == cell.atom.dephasing
    assert old.lindblad.tobytes() == cell.atom.lindblad.tobytes()
    assert old.S_v.tobytes() == cell.atom.S_v.tobytes()
    assert atoms.get("double_lambda_rb85").lindblad.tobytes() == atoms.double_lambda_rb85().lindblad.tobytes()


def test_registry_is_unchanged():
    assert set(atoms.REGISTRY) == {"double_lambda_rb85"}   # gate L refuses double_lambda_rb87
