import math

import pytest

from normalmode.thermochemistry import (
    CM1_TO_K,
    RGAS_AU,
    electronic_contributions,
    eval_thermo,
    parse_electronic_levels,
)


def test_one_electronic_level_gives_the_degeneracy_factor():
    # q = g0, F = -RT ln g0, U = H = Cv = 0, S = R ln g0: the former multiplicity model.
    t = 298.15
    e = electronic_contributions([(0.0, 3.0)], t)
    assert e.partition_function == 3.0
    assert abs(e.free_energy + RGAS_AU * t * math.log(3.0)) < 1e-18
    assert (e.internal_energy, e.heat_capacity) == (0.0, 0.0)
    assert abs(e.entropy - RGAS_AU * math.log(3.0)) < 1e-18


def test_two_electronic_levels_follow_the_level_sums():
    # OH X 2Pi: 2Pi_3/2 (g = 2) and 2Pi_1/2 at 139.7 cm-1 (g = 2), at 300 K; x = CM1_TO_K eps / T
    t, eps = 300.0, 139.7
    x = CM1_TO_K * eps / t
    q = 2.0 + 2.0 * math.exp(-x)
    mean = 2.0 * x * math.exp(-x) / q
    mean_sq = 2.0 * x * x * math.exp(-x) / q
    rt = RGAS_AU * t
    e = electronic_contributions([(0.0, 2.0), (eps, 2.0)], t)
    assert abs(e.partition_function - q) < 1e-14
    assert abs(e.internal_energy - rt * mean) < 1e-18
    assert abs(e.free_energy + rt * math.log(q)) < 1e-18
    assert abs(e.entropy - (rt * mean + rt * math.log(q)) / t) < 1e-18
    assert abs(e.heat_capacity - RGAS_AU * (mean_sq - mean * mean)) < 1e-18
    hot = electronic_contributions([(0.0, 2.0), (eps, 2.0)], 1.0e7)
    assert abs(hot.partition_function - 4.0) < 1e-4
    cold = electronic_contributions([(0.0, 2.0), (eps, 2.0)], 2.0)
    assert abs(cold.partition_function - 2.0) < 1e-20 and abs(cold.internal_energy) < 1e-25


def test_thermochemistry_with_electronic_levels_sums_them_and_one_level_is_the_multiplicity():
    levels = [(0.0, 2.0), (139.7, 2.0)]
    with_levels = eval_thermo([3737.8], [18.91], 17.0027, 2.0, 300.0, 101325.0, 0.0, electronic_levels=levels)
    e = electronic_contributions(levels, 300.0)
    assert (with_levels.pfelec, with_levels.uelec, with_levels.helec, with_levels.selec) == (
        e.partition_function, e.internal_energy, e.internal_energy, e.entropy)
    assert (with_levels.cvelec, with_levels.cpelec) == (e.heat_capacity, e.heat_capacity)
    one = eval_thermo([3737.8], [18.91], 17.0027, 1.0, 300.0, 101325.0, 0.0, electronic_levels=[(0.0, 2.0)])
    plain = eval_thermo([3737.8], [18.91], 17.0027, 2.0, 300.0, 101325.0, 0.0)
    assert (one.pfelec, one.gtot, one.stot) == (plain.pfelec, plain.gtot, plain.stot)


def test_electronic_levels_are_energy_degeneracy_pairs_with_the_lowest_at_zero():
    assert parse_electronic_levels([[139.7, 2], [0, 2]]) == [(0.0, 2.0), (139.7, 2.0)]
    assert parse_electronic_levels(None) == []
    for bad in ([[50, 2], [139.7, 2]], [[0, 0]], [[0, 2, 1]], [["x", 2]]):
        with pytest.raises(ValueError):
            parse_electronic_levels(bad)


def test_thermochemistry_analysis_takes_the_electronic_levels():
    from normalmode.thermochemistry import thermochemistry_analysis
    from utils.constants import ATOMIC_MASS_GMOL_TO_AU

    mass = [15.9949 * ATOMIC_MASS_GMOL_TO_AU, 1.00783 * ATOMIC_MASS_GMOL_TO_AU]
    q_bohr = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.8335]]
    levels = [(0.0, 2.0), (139.7, 2.0)]
    result = thermochemistry_analysis(
        ["O", "H"], q_bohr, mass, freqs_cm1=[3737.8], temp=300.0,
        multiplicity=2, electronic_levels=levels, print_report=False)
    assert result["thermo"].pfelec == electronic_contributions(levels, 300.0).partition_function


def test_electronic_levels_are_a_known_qchem_input_key_that_leaves_the_energy_cache_unchanged():
    from qchem_interfaces.energy_cache import _NON_MODEL_KEYS
    from qchem_interfaces.qchem_validation import validate_qchem_input

    checked = validate_qchem_input(
        {"qchem": "xtb", "multiplicity": 2, "electronic_levels": [(0.0, 2.0), (139.7, 2.0)]},
        require_path=False, strict=True)
    assert checked["electronic_levels"] == [(0.0, 2.0), (139.7, 2.0)]
    assert "electronic_levels" in _NON_MODEL_KEYS
