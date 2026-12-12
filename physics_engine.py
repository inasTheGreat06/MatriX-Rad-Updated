import re
from pathlib import Path

import numpy as np

# Complete Periodic Table (Z = 1 to 92): Atomic Number Z, Standard Atomic Weight A (g/mol),
# K-edge and L1-edge energies (MeV), for reference.
ELEMENTS_DB = {
    'H':  (1,  1.008,   0.0000136, 0.0),      'He': (2,  4.0026,  0.0000246, 0.0),
    'Li': (3,  6.94,    0.0000547, 0.0),      'Be': (4,  9.0122,  0.0001115, 0.0),
    'B':  (5,  10.81,   0.000188,  0.0),      'C':  (6,  12.011,  0.0002842, 0.0),
    'N':  (7,  14.007,  0.0004099, 0.0),      'O':  (8,  15.999,  0.0005431, 0.0),
    'F':  (9,  18.998,  0.0006967, 0.0),      'Ne': (10, 20.180,  0.0008702, 0.0000485),
    'Na': (11, 22.990,  0.0010708, 0.0000635), 'Mg': (12, 24.305,  0.0013030, 0.0000887),
    'Al': (13, 26.982,  0.0015596, 0.0001178), 'Si': (14, 28.085,  0.0018389, 0.0001497),
    'P':  (15, 30.974,  0.0021455, 0.000189),  'S':  (16, 32.06,   0.002472,  0.0002309),
    'Cl': (17, 35.45,   0.0028224, 0.000270),  'Ar': (18, 39.948,  0.0032059, 0.0003263),
    'K':  (19, 39.098,  0.0036084, 0.0003786), 'Ca': (20, 40.078,  0.0040385, 0.0004384),
    'Sc': (21, 44.956,  0.0044928, 0.0004980), 'Ti': (22, 47.867,  0.0049664, 0.0005609),
    'V':  (23, 50.942,  0.0054651, 0.0006267), 'Cr': (24, 51.996,  0.0059892, 0.0006960),
    'Mn': (25, 54.938,  0.0065390, 0.0007691), 'Fe': (26, 55.845,  0.0071120, 0.0008446),
    'Co': (27, 58.933,  0.0077089, 0.0009251), 'Ni': (28, 58.693,  0.0083328, 0.0010086),
    'Cu': (29, 63.546,  0.0089789, 0.0010967), 'Zn': (30, 65.38,   0.0096586, 0.0011962),
    'Ga': (31, 69.723,  0.0103671, 0.0012990), 'Ge': (32, 72.630,  0.0111031, 0.0014146),
    'As': (33, 74.922,  0.0118667, 0.0015270), 'Se': (34, 78.971,  0.0126578, 0.0016520),
    'Br': (35, 79.904,  0.0134737, 0.0017820), 'Kr': (36, 83.798,  0.0143256, 0.0019210),
    'Rb': (37, 85.468,  0.0151997, 0.0020651), 'Sr': (38, 87.62,   0.0161046, 0.0022163),
    'Y':  (39, 88.906,  0.0170384, 0.0023725), 'Zr': (40, 91.224,  0.0179976, 0.0025316),
    'Nb': (41, 92.906,  0.0189856, 0.0026977), 'Mo': (42, 95.95,   0.0199995, 0.0028655),
    'Tc': (43, 98.0,    0.0210440, 0.0030425), 'Ru': (44, 101.07,  0.0221172, 0.0032240),
    'Rh': (45, 102.91,  0.0232199, 0.0034119), 'Pd': (46, 106.42,  0.0243503, 0.0036043),
    'Ag': (47, 107.87,  0.0255140, 0.0038058), 'Cd': (48, 112.41,  0.0267112, 0.0040180),
    'In': (49, 114.82,  0.0279399, 0.0042375), 'Sn': (50, 118.71,  0.0292001, 0.0044647),
    'Sb': (51, 121.76,  0.0304912, 0.0046983), 'Te': (52, 127.60,  0.0318138, 0.0049392),
    'I':  (53, 126.90,  0.0331694, 0.0051881), 'Xe': (54, 131.29,  0.0345614, 0.0054528),
    'Cs': (55, 132.91,  0.0359846, 0.0057143), 'Ba': (56, 137.33,  0.0374406, 0.0059888),
    'La': (57, 138.91,  0.0389246, 0.0062663), 'Ce': (58, 140.12,  0.0404430, 0.0065488),
    'Pr': (59, 140.91,  0.0419906, 0.0068348), 'Nd': (60, 144.24,  0.0435689, 0.0071260),
    'Pm': (61, 145.0,   0.0451840, 0.0074279), 'Sm': (62, 150.36,  0.0468342, 0.0077368),
    'Eu': (63, 151.96,  0.0485190, 0.0080520), 'Gd': (64, 157.25,  0.0502391, 0.0083756),
    'Tb': (65, 158.93,  0.0519957, 0.0087080), 'Dy': (66, 162.50,  0.0537885, 0.0090458),
    'Ho': (67, 164.93,  0.0556177, 0.0093942), 'Er': (68, 167.26,  0.0574855, 0.0097513),
    'Tm': (69, 168.93,  0.0593896, 0.0101157), 'Yb': (70, 173.05,  0.0613323, 0.0104864),
    'Lu': (71, 174.97,  0.0633138, 0.0108704), 'Hf': (72, 178.49,  0.0653508, 0.0112707),
    'Ta': (73, 180.95,  0.0674164, 0.0116815), 'W':  (74, 183.84,  0.0695250, 0.0120998),
    'Re': (75, 186.21,  0.0716764, 0.0125267), 'Os': (76, 190.23,  0.0738708, 0.0129680),
    'Ir': (77, 192.22,  0.0761110, 0.0134185), 'Pt': (78, 195.08,  0.0783948, 0.0138799),
    'Au': (79, 196.97,  0.0807249, 0.0143528), 'Hg': (80, 200.59,  0.0831023, 0.0148393),
    'Tl': (81, 204.38,  0.0855304, 0.0153467), 'Pb': (82, 207.2,   0.0880045, 0.0158608),
    'Bi': (83, 208.98,  0.0905259, 0.0163875), 'Po': (84, 209.0,   0.0931050, 0.0169393),
    'At': (85, 210.0,   0.0957299, 0.0174930), 'Rn': (86, 222.0,   0.0984040, 0.0180490),
    'Fr': (87, 223.0,   0.1011370, 0.0186390), 'Ra': (88, 226.0,   0.1039219, 0.0192367),
    'Ac': (89, 227.0,   0.1067553, 0.0198400), 'Th': (90, 232.04,  0.1096509, 0.0204721),
    'Pa': (91, 231.04,  0.1126015, 0.0211046), 'U':  (92, 238.03,  0.1156061, 0.0217574)
}

Z_TO_ELEM = {v[0]: k for k, v in ELEMENTS_DB.items()}

N_A = 6.02214076e23
E_CHARGE = 1.60217663e-19
M_E = 9.1093837e-31
TAU_RELAX = 1.0e-14  # Relaxation time (s) for Phy-X Ceff (S/m)

# Standard 26 NIST XCOM / Phy-X Selected Photon Energies (MeV)
PHYX_ENERGIES = np.array([
    0.015, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1,
    0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0,
    1.25, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0
], dtype=float)

# 3 Representative Photon Energies (MeV) for Validation Comparison
REPRESENTATIVE_3_ENERGIES = {
    "0.100 MeV (Lower-energy)": 0.100,
    "0.662 MeV (Cs-137 gamma-ray)": 0.662,
    "1.250 MeV (Higher-energy)": 1.250
}

# Characteristic X-Rays (MeV) matching Phy-X/PSD Energy Range dialog
CHARACTERISTIC_XRAYS_MEV = {
    "Cu Kα (0.00805 MeV)": 0.00805,
    "Cu Kβ (0.00891 MeV)": 0.00891,
    "Rb Kα (0.01340 MeV)": 0.01340,
    "Rb Kβ (0.01496 MeV)": 0.01496,
    "Mo Kα (0.01748 MeV)": 0.01748,
    "Mo Kβ (0.01961 MeV)": 0.01961,
    "Ag Kα (0.02216 MeV)": 0.02216,
    "Ag Kβ (0.02494 MeV)": 0.02494,
    "Ba Kα (0.03219 MeV)": 0.03219,
    "Ba Kβ (0.03638 MeV)": 0.03638,
    "Tb Kα (0.04448 MeV)": 0.04448,
    "Tb Kβ (0.05038 MeV)": 0.05038
}

# Radioactive Isotopes (MeV) matching Phy-X/PSD Energy Range dialog
RADIOACTIVE_ISOTOPES_MEV = {
    "Am-241 (0.0595 MeV)": [0.0595],
    "Ba-133 (0.081, 0.303, 0.356 MeV)": [0.0810, 0.3029, 0.3560],
    "Cd-109 (0.0880 MeV)": [0.0880],
    "Cs-137 (0.662 MeV)": [0.6620],
    "Co-60 (1.173, 1.332 MeV)": [1.1732, 1.3325],
    "Eu-152 (0.122, 0.344, 0.779, 0.964, 1.112, 1.408 MeV)": [0.1218, 0.3443, 0.7789, 0.9641, 1.1121, 1.4080],
    "Fe-55 (0.0059 MeV)": [0.0059],
    "Na-22 (0.511, 1.275 MeV)": [0.5110, 1.2745],
    "I-131 (0.3645 MeV)": [0.3645]
}

# Reference data (see README): total mass attenuation coefficients from NIST SRD 126 up to
# 1 MeV and PENELOPE above 1 MeV, both as packaged in SpekPy (MIT licence); incoherent
# coefficients are Klein-Nishina x S(q, Z) with S from xraylib, precomputed.
with np.load(Path(__file__).with_name("xcom_data.npz")) as _npz:
    _DATA = {k: _npz[k] for k in _npz.files}

E_MIN_MEV, E_MAX_MEV = 0.001, 20.0

_TOKEN_RE = re.compile(r'([A-Z][a-z]?)([0-9]*\.?[0-9]*)')
_SUB_MAP = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")


def parse_chemical_formula(formula: str) -> dict:
    """
    Strictly parse a chemical formula into {element_symbol: stoichiometry}.
    Raises ValueError if syntax is invalid or contains unsupported elements.
    """
    if not formula or not isinstance(formula, str):
        raise ValueError("Chemical formula cannot be empty.")

    cleaned = formula.translate(_SUB_MAP).strip()
    if not cleaned:
        raise ValueError("Chemical formula cannot be empty.")

    tokens = _TOKEN_RE.findall(cleaned)
    reconstructed = "".join(f"{el}{cnt}" for el, cnt in tokens)
    if reconstructed != cleaned:
        raise ValueError(f"Invalid chemical formula syntax: '{formula}'.")

    parsed = {}
    for elem, count_str in tokens:
        if elem not in ELEMENTS_DB:
            raise ValueError(f"Unknown or unsupported element '{elem}' in formula '{formula}'.")
        count = float(count_str) if count_str != "" else 1.0
        if count <= 0:
            raise ValueError(f"Invalid stoichiometric count in '{formula}'.")
        parsed[elem] = parsed.get(elem, 0.0) + count

    return parsed


def is_valid_chemical_formula(token: str) -> bool:
    """Boolean check used by file importer to identify chemical formula headers."""
    try:
        parsed = parse_chemical_formula(token)
        return len(parsed) > 0
    except ValueError:
        return False


def _check_energies(energies_MeV):
    e = np.asarray(energies_MeV, dtype=float)
    if not np.all(np.isfinite(e) & (e >= E_MIN_MEV) & (e <= E_MAX_MEV)):
        raise ValueError(
            f"Photon energies must be between {E_MIN_MEV} and {E_MAX_MEV} MeV (got {energies_MeV})."
        )

def parse_custom_energies(raw_text: str) -> list:
    """Parse comma, semicolon, or whitespace separated photon energies in MeV (> 0)."""
    if not raw_text or not raw_text.strip():
        return []
    tokens = [t.strip() for t in re.split(r'[,;\s]+', raw_text.strip()) if t.strip()]
    parsed = []
    for tok in tokens:
        try:
            val = float(tok)
        except ValueError:
            raise ValueError(
                f"Invalid custom photon energy '{tok}'. Enter numeric values in MeV (e.g., 0.100, 0.662, 1.250)."
            )
        _check_energies(val)
        parsed.append(val)
    return parsed


def get_compound_molar_mass_and_fractions(formula: str):
    """Return (molar_mass_g_per_mol, elemental_weight_fractions_dict)."""
    parsed = parse_chemical_formula(formula)
    mw = sum(cnt * ELEMENTS_DB[el][1] for el, cnt in parsed.items())
    fracs = {el: (cnt * ELEMENTS_DB[el][1]) / mw for el, cnt in parsed.items()}
    return mw, fracs


def convert_composition_to_elemental_weights(
    formulas: list,
    percentages: list,
    input_mode: str = "mol%"
):
    """
    Convert compound percentages ('mol%' or 'wt%') into:
      1. compound_wt_pct: dict of {formula: wt%}
      2. elemental_w: dict of {element: elemental weight fraction w_i}
    Raises ValueError if total percentage deviates from 100% by more than 0.5%.
    """
    if len(formulas) != len(percentages):
        raise ValueError("Number of formulas and percentages must match.")

    pcts = np.asarray(percentages, dtype=float)
    if not np.all(np.isfinite(pcts) & (pcts >= 0)):
        raise ValueError("Percentages must be finite and not negative.")
    total_pct = float(np.sum(pcts))
    if not np.isclose(total_pct, 100.0, atol=0.5):
        raise ValueError(
            f"Composition total is {total_pct:.2f}%. Total must equal 100.00% (±0.5%)."
        )

    norm_pcts = [float(p) * (100.0 / total_pct) for p in percentages]

    if input_mode == "mol%":
        molar_masses = []
        for f in formulas:
            mw, _ = get_compound_molar_mass_and_fractions(f)
            molar_masses.append(mw)
        mass_contributions = [
            (mol_pct / 100.0) * mw for mol_pct, mw in zip(norm_pcts, molar_masses)
        ]
        total_mass = sum(mass_contributions)
        if total_mass <= 0:
            raise ValueError("Total sample mass must be greater than zero.")
        compound_wt_fracs = [m / total_mass for m in mass_contributions]
    elif input_mode == "wt%":
        compound_wt_fracs = [wt_pct / 100.0 for wt_pct in norm_pcts]
    else:
        raise ValueError(f"Unsupported input mode '{input_mode}'. Use 'mol%' or 'wt%'.")

    compound_wt_pct = {}
    for f, wf in zip(formulas, compound_wt_fracs):
        compound_wt_pct[f] = compound_wt_pct.get(f, 0.0) + wf * 100.0
    compound_wt_pct = {f: round(v, 4) for f, v in compound_wt_pct.items()}

    elemental_w = {}
    for formula, c_wf in zip(formulas, compound_wt_fracs):
        if c_wf > 0:
            _, el_fracs = get_compound_molar_mass_and_fractions(formula)
            for el, ew in el_fracs.items():
                elemental_w[el] = elemental_w.get(el, 0.0) + (c_wf * ew)

    return compound_wt_pct, elemental_w


def get_element_cross_sections_nist(Z: int, energies_MeV: np.ndarray):
    """
    Return (total MAC, incoherent MAC) in cm2/g for element Z (1..92), by log-log
    interpolation. Absorption edges are separate table points, so they stay sharp.
    """
    _check_energies(energies_MeV)
    log_e = np.log(np.asarray(energies_MeV, dtype=float))
    total = np.exp(np.interp(log_e, np.log(_DATA[f"E{Z}"]), np.log(_DATA[f"mu{Z}"])))
    incoherent = np.exp(np.interp(log_e, np.log(_DATA["E_inc"]), np.log(_DATA[f"inc{Z}"])))
    return total, np.minimum(incoherent, total)

def compute_zeq_phyx(r_sample: np.ndarray, energies_MeV: np.ndarray) -> np.ndarray:
    """
    Calculate Equivalent Atomic Number (Zeq) following the Phy-X/PSD logarithmic
    interpolation method using the Compton-to-total ratio R = MAC_Compton / MAC_Total
    between bracketing elements Z1 and Z2 (Z2 = Z1 + 1).
    """
    n_e = len(energies_MeV)
    r_table = np.zeros((92, n_e), dtype=float)

    for z_idx in range(1, 93):
        tot_z, compt_z = get_element_cross_sections_nist(z_idx, energies_MeV)
        r_table[z_idx - 1, :] = compt_z / np.maximum(tot_z, 1e-30)

    zeq = np.zeros(n_e, dtype=float)
    for e_i in range(n_e):
        r_val = r_sample[e_i]
        r_col = r_table[:, e_i]

        if r_val >= r_col[0]:
            zeq[e_i] = 1.0
            continue
        if r_val <= r_col[-1]:
            zeq[e_i] = 92.0
            continue

        found = False
        for z1 in range(1, 92):
            r1 = r_col[z1 - 1]
            r2 = r_col[z1]
            if (r1 >= r_val >= r2) or (r1 <= r_val <= r2):
                if np.isclose(r1, r2):
                    zeq[e_i] = float(z1)
                else:
                    z2 = z1 + 1
                    num = z1 * (np.log10(r2) - np.log10(r_val)) + \
                          z2 * (np.log10(r_val) - np.log10(r1))
                    zeq[e_i] = num / (np.log10(r2) - np.log10(r1))
                found = True
                break

        if not found:
            nearest_idx = int(np.argmin(np.abs(r_col - r_val)))
            zeq[e_i] = float(nearest_idx + 1)

    return zeq


def calculate_shielding_parameters(
    density_g_cm3: float,
    formulas: list,
    percentages: list,
    input_mode: str = "mol%",
    energies_MeV: np.ndarray = PHYX_ENERGIES
) -> dict:
    """
    Compute all 12 radiation shielding parameters matching Phy-X/PSD definitions:
      MAC, LAC, ECS, ACS, Zeff, Zeq, Ceff (S/m), Neff, R (Compton/Total), MFP, HVL, TVL
    """
    if density_g_cm3 is None or not (0 < float(density_g_cm3) < np.inf):
        raise ValueError(f"Sample density must be > 0 g/cm³ (got {density_g_cm3}).")

    energies_arr = np.sort(np.unique(np.asarray(energies_MeV, dtype=float)))
    if len(energies_arr) == 0:
        raise ValueError("At least one photon energy (MeV) must be provided.")

    density = float(density_g_cm3)
    compound_wt_pct, elemental_w = convert_composition_to_elemental_weights(
        formulas, percentages, input_mode=input_mode
    )

    denom_f = sum(w / ELEMENTS_DB[el][1] for el, w in elemental_w.items())
    elemental_f = {
        el: (w / ELEMENTS_DB[el][1]) / denom_f for el, w in elemental_w.items()
    }

    mac_total_sample = np.zeros_like(energies_arr, dtype=float)
    mac_compton_sample = np.zeros_like(energies_arr, dtype=float)
    z_eff_num = np.zeros_like(energies_arr, dtype=float)
    z_eff_den = np.zeros_like(energies_arr, dtype=float)

    for el, w in elemental_w.items():
        Z, A, _, _ = ELEMENTS_DB[el]
        f = elemental_f[el]
        mac_i, compt_i = get_element_cross_sections_nist(Z, energies_arr)

        mac_total_sample += w * mac_i
        mac_compton_sample += w * compt_i

        z_eff_num += f * A * mac_i
        z_eff_den += f * (A / Z) * mac_i

    lac = mac_total_sample * density
    mfp = 1.0 / lac
    hvl = np.log(2.0) / lac
    tvl = np.log(10.0) / lac

    zeff = z_eff_num / z_eff_den
    acs = (mac_total_sample / N_A) / denom_f
    ecs = acs / zeff
    neff = mac_total_sample / ecs  # electrons / g

    # Phy-X/PSD Effective Conductivity Ceff (S/m)
    n_e_vol = neff * density * 1.0e6
    ceff = (n_e_vol * (E_CHARGE ** 2) * TAU_RELAX) / M_E

    # Compton-to-Total Ratio R (dimensionless)
    r_ratio = mac_compton_sample / mac_total_sample

    # Equivalent Atomic Number Zeq via logarithmic interpolation of R
    zeq = compute_zeq_phyx(r_ratio, energies_arr)

    return {
        "energies_MeV": energies_arr,
        "compound_wt_pct": compound_wt_pct,
        "elemental_w": elemental_w,
        "MAC": mac_total_sample,
        "LAC": lac,
        "ECS": ecs,
        "ACS": acs,
        "Zeff": zeff,
        "Zeq": zeq,
        "Ceff": ceff,
        "Neff": neff,
        "R": r_ratio,
        "MFP": mfp,
        "HVL": hvl,
        "TVL": tvl
    }
