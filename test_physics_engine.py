import numpy as np
import pytest
from physics_engine import (
    parse_chemical_formula,
    parse_custom_energies,
    convert_composition_to_elemental_weights,
    calculate_shielding_parameters,
    get_element_cross_sections_nist
)


def test_formula_parser_valid():
    assert parse_chemical_formula("TeO2") == {"Te": 1.0, "O": 2.0}
    assert parse_chemical_formula("Li2O") == {"Li": 2.0, "O": 1.0}
    assert parse_chemical_formula("Bi2O3") == {"Bi": 2.0, "O": 3.0}


def test_formula_parser_invalid_raises():
    with pytest.raises(ValueError):
        parse_chemical_formula("Xx2O3")
    with pytest.raises(ValueError):
        parse_chemical_formula("")


def test_mol_to_wt_conversion_sample_s1():
    # Default S1: 48.51 TeO2, 20.79 B2O3, 29.70 ZnO, 1.00 SrO (mol%)
    wt_pct, el_w = convert_composition_to_elemental_weights(
        ["TeO2", "B2O3", "ZnO", "SrO"],
        [48.51, 20.79, 29.70, 1.00],
        input_mode="mol%"
    )
    assert np.isclose(el_w["Te"], 0.529, atol=0.005)
    assert np.isclose(sum(wt_pct.values()), 100.0, atol=0.01)


def test_water_mac_against_nist():
    # Pure water (H2O, density = 1.0 g/cm3) at 0.1 MeV and 1.0 MeV
    res = calculate_shielding_parameters(
        density_g_cm3=1.0,
        formulas=["H2O"],
        percentages=[100.0],
        input_mode="wt%",
        energies_MeV=np.array([0.1, 1.0])
    )
    assert np.isclose(res["MAC"][0], 0.1707, rtol=0.01)
    assert np.isclose(res["MAC"][1], 0.07072, rtol=0.01)


def test_representative_3_and_custom_energies():
    custom_e = parse_custom_energies("0.100, 0.662, 1.250")
    assert custom_e == [0.1, 0.662, 1.25]

    res = calculate_shielding_parameters(
        density_g_cm3=5.25,
        formulas=["TeO2", "B2O3", "ZnO", "SrO"],
        percentages=[48.51, 20.79, 29.70, 1.00],
        input_mode="mol%",
        energies_MeV=np.array(custom_e)
    )
    assert len(res["MAC"]) == 3
    assert np.allclose(res["HVL"], np.log(2.0) / res["LAC"], rtol=1e-6)


def test_invalid_total_and_density_fail_loudly():
    with pytest.raises(ValueError):
        calculate_shielding_parameters(5.0, ["TeO2", "ZnO"], [50.0, 40.0], input_mode="mol%")
    with pytest.raises(ValueError):
        calculate_shielding_parameters(0.0, ["TeO2", "ZnO"], [50.0, 50.0], input_mode="mol%")
    assert parse_chemical_formula("Li2O") == {"Li": 2.0, "O": 1.0}
    assert parse_chemical_formula("Bi2O3") == {"Bi": 2.0, "O": 3.0}


def test_formula_parser_invalid_raises():
    with pytest.raises(ValueError):
        parse_chemical_formula("Xx2O3")
    with pytest.raises(ValueError):
        parse_chemical_formula("")


def test_mol_to_wt_conversion_sample_s1():
    # Default S1: 48.51 TeO2, 20.79 B2O3, 29.70 ZnO, 1.00 SrO (mol%)
    wt_pct, el_w = convert_composition_to_elemental_weights(
        ["TeO2", "B2O3", "ZnO", "SrO"],
        [48.51, 20.79, 29.70, 1.00],
        input_mode="mol%"
    )
    assert np.isclose(el_w["Te"], 0.529, atol=0.005)
    assert np.isclose(sum(wt_pct.values()), 100.0, atol=0.01)


def test_water_mac_against_nist():
    # Pure water (H2O, density = 1.0 g/cm3) at 0.1 MeV and 1.0 MeV
    res = calculate_shielding_parameters(
        density_g_cm3=1.0,
        formulas=["H2O"],
        percentages=[100.0],
        input_mode="wt%",
        energies_MeV=np.array([0.1, 1.0])
    )
    assert np.isclose(res["MAC"][0], 0.1707, rtol=0.01)
    assert np.isclose(res["MAC"][1], 0.07072, rtol=0.01)


def test_representative_3_and_custom_energies():
    custom_e = parse_custom_energies("0.100, 0.662, 1.250")
    assert custom_e == [0.1, 0.662, 1.25]

    res = calculate_shielding_parameters(
        density_g_cm3=5.25,
        formulas=["TeO2", "B2O3", "ZnO", "SrO"],
        percentages=[48.51, 20.79, 29.70, 1.00],
        input_mode="mol%",
        energies_MeV=np.array(custom_e)
    )
    assert len(res["MAC"]) == 3
    assert np.allclose(res["HVL"], np.log(2.0) / res["LAC"], rtol=1e-6)


def test_invalid_total_and_density_fail_loudly():
    with pytest.raises(ValueError):
        calculate_shielding_parameters(5.0, ["TeO2", "ZnO"], [50.0, 40.0], input_mode="mol%")
    with pytest.raises(ValueError):
        calculate_shielding_parameters(0.0, ["TeO2", "ZnO"], [50.0, 50.0], input_mode="mol%")

@pytest.mark.parametrize("z, energy, nist", [
    (8, 0.015, 1.836), (52, 0.1, 1.801), (52, 0.6, 0.08022), (52, 10.0, 0.0386),
    (82, 0.1, 5.549), (82, 1.0, 0.07102), (82, 10.0, 0.04972), (82, 15.0, 0.05658),
])
def test_elements_against_nist(z, energy, nist):
    total, _ = get_element_cross_sections_nist(z, np.array([energy]))
    assert np.isclose(total[0], nist, rtol=0.01)

def test_k_edge_stays_sharp():
    total, _ = get_element_cross_sections_nist(82, np.array([0.0879, 0.0881]))
    assert total[1] > 3.5 * total[0]

@pytest.mark.parametrize("bad", ["nan", "inf", "0", "-1", "0.0005", "25"])
def test_bad_energies_rejected(bad):
    with pytest.raises(ValueError):
        parse_custom_energies(bad)

def test_bad_composition_and_density_rejected():
    with pytest.raises(ValueError):
        calculate_shielding_parameters(5.0, ["TeO2", "ZnO"], [150.0, -50.0])
    with pytest.raises(ValueError):
        calculate_shielding_parameters(float("nan"), ["H2O"], [100.0])

def test_duplicate_compounds_are_summed():
    wt, _ = convert_composition_to_elemental_weights(["ZnO", "ZnO"], [50.0, 50.0])
    assert wt == {"ZnO": 100.0}
