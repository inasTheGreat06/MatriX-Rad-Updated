import numpy as np
import pytest
from physics_engine import (
    PHYX_ENERGIES,
    parse_chemical_formula,
    parse_custom_energies,
    convert_composition_to_elemental_weights,
    calculate_shielding_parameters,
)


def test_parse_chemical_formula_valid_and_invalid():
    parsed = parse_chemical_formula("Bi2O3")
    assert parsed == {"Bi": 2.0, "O": 3.0}

    with pytest.raises(ValueError, match="Unknown or unsupported element"):
        parse_chemical_formula("XxO2")

    with pytest.raises(ValueError, match="Invalid chemical formula syntax"):
        parse_chemical_formula("123Bad")


def test_mol_to_wt_conversion_accuracy():
    wt_pct, el_w = convert_composition_to_elemental_weights(
        ["TeO2", "B2O3"], [80.0, 20.0], input_mode="mol%"
    )
    assert np.isclose(sum(wt_pct.values()), 100.0, atol=1e-3)
    assert np.isclose(sum(el_w.values()), 1.0, atol=1e-6)
    assert wt_pct["TeO2"] > 85.0


def test_validation_sum_and_density_fail_loudly():
    with pytest.raises(ValueError, match="Total must equal 100.00%"):
        calculate_shielding_parameters(
            density_g_cm3=5.25,
            formulas=["TeO2", "ZnO"],
            percentages=[50.0, 30.0],
            input_mode="mol%"
        )

    with pytest.raises(ValueError, match="Sample density must be > 0"):
        calculate_shielding_parameters(
            density_g_cm3=0.0,
            formulas=["TeO2", "ZnO"],
            percentages=[70.0, 30.0],
            input_mode="mol%"
        )


def test_pure_lead_nist_mac_and_zeff_consistency():
    res = calculate_shielding_parameters(
        density_g_cm3=11.34,
        formulas=["Pb"],
        percentages=[100.0],
        input_mode="wt%",
        energies_MeV=PHYX_ENERGIES
    )
    idx_100kev = int(np.where(np.isclose(PHYX_ENERGIES, 0.1))[0][0])
    idx_1mev = int(np.where(np.isclose(PHYX_ENERGIES, 1.0))[0][0])

    assert np.isclose(res["MAC"][idx_100kev], 5.550, rtol=0.02)
    assert np.isclose(res["MAC"][idx_1mev], 0.07080, rtol=0.02)
    assert np.allclose(res["Zeff"], 82.0, atol=1e-4)
    assert np.allclose(res["Zeq"], 82.0, atol=1.0)
    assert np.all(res["R"] <= 1.0) and np.all(res["R"] > 0.0)


def test_custom_and_representative_energies():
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
    assert np.allclose(res["TVL"], np.log(10.0) / res["LAC"], rtol=1e-6)
    assert np.allclose(res["MFP"], 1.0 / res["LAC"], rtol=1e-6)
