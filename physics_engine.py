import re
import numpy as np

try:
    import xraylib as xrl
    HAS_XRAYLIB = True
except ImportError:
    HAS_XRAYLIB = False

# Complete Periodic Table (Z = 1 to 92): Atomic Number Z, Standard Atomic Weight A (g/mol),
# K-edge energy (MeV), and L1-edge energy (MeV) for accurate NIST XCOM cross-section evaluation.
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

# Tabulated NIST XCOM Total Mass Attenuation Coefficients (cm2/g) at PHYX_ENERGIES
# Hubbell & Seltzer (NIST Standard Reference Database 126)
NIST_XCOM_TOTAL_26 = {
    1:  [0.3766, 0.3695, 0.3570, 0.3458, 0.3355, 0.3260, 0.3091, 0.2944, 0.2651, 0.2429, 0.2112, 0.1893, 0.1729, 0.1599, 0.1405, 0.1263, 0.1129, 0.1027, 0.08769, 0.06921, 0.05806, 0.05049, 0.04498, 0.03746, 0.03254, 0.02539],
    3:  [0.3413, 0.2588, 0.1973, 0.1731, 0.1598, 0.1512, 0.1394, 0.1309, 0.1157, 0.1051, 0.09064, 0.08090, 0.07368, 0.06802, 0.05966, 0.05356, 0.04782, 0.04347, 0.03711, 0.02943, 0.02492, 0.02193, 0.01980, 0.01701, 0.01527, 0.01292],
    4:  [0.4876, 0.3125, 0.2119, 0.1773, 0.1605, 0.1506, 0.1376, 0.1287, 0.1132, 0.1026, 0.08843, 0.07887, 0.07180, 0.06627, 0.05811, 0.05216, 0.04657, 0.04234, 0.03616, 0.02875, 0.02444, 0.02162, 0.01964, 0.01707, 0.01552, 0.01353],
    5:  [0.7524, 0.4153, 0.2369, 0.1873, 0.1656, 0.1536, 0.1392, 0.1297, 0.1137, 0.1029, 0.08854, 0.07894, 0.07185, 0.06631, 0.05813, 0.05218, 0.04658, 0.04235, 0.03618, 0.02881, 0.02456, 0.02180, 0.01988, 0.01744, 0.01598, 0.01417],
    6:  [1.186,  0.5775, 0.2784, 0.2030, 0.1743, 0.1597, 0.1433, 0.1328, 0.1158, 0.1046, 0.08982, 0.08001, 0.07280, 0.06716, 0.05886, 0.05283, 0.04716, 0.04288, 0.03666, 0.02927, 0.02506, 0.02235, 0.02048, 0.01815, 0.01679, 0.01518],
    7:  [1.763,  0.7932, 0.3316, 0.2225, 0.1846, 0.1665, 0.1476, 0.1359, 0.1178, 0.1061, 0.09096, 0.08097, 0.07364, 0.06792, 0.05951, 0.05340, 0.04766, 0.04334, 0.03708, 0.02968, 0.02550, 0.02284, 0.02102, 0.01879, 0.01752, 0.01609],
    8:  [2.533,  1.078,  0.3999, 0.2469, 0.1973, 0.1748, 0.1526, 0.1394, 0.1199, 0.1077, 0.09212, 0.08193, 0.07448, 0.06868, 0.06016, 0.05398, 0.04818, 0.04381, 0.03751, 0.03011, 0.02596, 0.02334, 0.02158, 0.01944, 0.01826, 0.01698],
    9:  [3.428,  1.404,  0.4748, 0.2720, 0.2094, 0.1819, 0.1561, 0.1414, 0.1206, 0.1078, 0.09193, 0.08164, 0.07414, 0.06834, 0.05983, 0.05366, 0.04789, 0.04355, 0.03731, 0.03003, 0.02599, 0.02346, 0.02179, 0.01979, 0.01871, 0.01763],
    11: [6.091,  2.371,  0.6976, 0.3489, 0.2473, 0.2044, 0.1678, 0.1484, 0.1235, 0.1092, 0.09242, 0.08184, 0.07423, 0.06836, 0.05981, 0.05363, 0.04786, 0.04354, 0.03736, 0.03025, 0.02636, 0.02397, 0.02242, 0.02064, 0.01975, 0.01902],
    12: [7.992,  3.081,  0.8655, 0.4083, 0.2775, 0.2233, 0.1783, 0.1553, 0.1270, 0.1114, 0.09378, 0.08285, 0.07505, 0.06907, 0.06039, 0.05413, 0.04830, 0.04394, 0.03775, 0.03067, 0.02683, 0.02450, 0.02300, 0.02132, 0.02052, 0.01997],
    13: [9.895,  3.776,  1.028,  0.4648, 0.3058, 0.2407, 0.1877, 0.1614, 0.1299, 0.1131, 0.09471, 0.08344, 0.07546, 0.06939, 0.06062, 0.05432, 0.04846, 0.04409, 0.03792, 0.03091, 0.02714, 0.02488, 0.02344, 0.02187, 0.02116, 0.02078],
    14: [12.56,  4.778,  1.270,  0.5515, 0.3502, 0.2686, 0.2033, 0.1718, 0.1354, 0.1168, 0.09706, 0.08523, 0.07693, 0.07067, 0.06168, 0.05524, 0.04927, 0.04483, 0.03861, 0.03159, 0.02784, 0.02563, 0.02424, 0.02277, 0.02216, 0.02197],
    15: [15.17,  5.748,  1.503,  0.6344, 0.3921, 0.2945, 0.2175, 0.1810, 0.1401, 0.1198, 0.09878, 0.08643, 0.07786, 0.07144, 0.06229, 0.05575, 0.04972, 0.04524, 0.03901, 0.03203, 0.02834, 0.02619, 0.02486, 0.02350, 0.02299, 0.02298],
    16: [18.58,  7.028,  1.816,  0.7469, 0.4494, 0.3304, 0.2377, 0.1945, 0.1474, 0.1248, 0.1020,  0.08889, 0.07988, 0.07319, 0.06374, 0.05701, 0.05082, 0.04624, 0.03993, 0.03291, 0.02924, 0.02713, 0.02585, 0.02459, 0.02418, 0.02438],
    17: [21.39,  8.081,  2.072,  0.8384, 0.4957, 0.3587, 0.2528, 0.2039, 0.1516, 0.1270, 0.1028,  0.08914, 0.07988, 0.07308, 0.06356, 0.05681, 0.05062, 0.04606, 0.03983, 0.03295, 0.02939, 0.02738, 0.02618, 0.02506, 0.02477, 0.02516],
    19: [30.12,  11.46,  2.931,  1.158,  0.6632, 0.4648, 0.3127, 0.2442, 0.1743, 0.1424, 0.1127,  0.09680, 0.08627, 0.07867, 0.06817, 0.06082, 0.05414, 0.04923, 0.04261, 0.03542, 0.03177, 0.02975, 0.02858, 0.02759, 0.02744, 0.02819],
    20: [35.42,  13.51,  3.450,  1.351,  0.7634, 0.5278, 0.3478, 0.2673, 0.1869, 0.1508, 0.1180,  0.1008,  0.08951, 0.08146, 0.07043, 0.06276, 0.05583, 0.05076, 0.04398, 0.03667, 0.03299, 0.03098, 0.02985, 0.02897, 0.02893, 0.02991],
    22: [43.51,  16.65,  4.252,  1.651,  0.9195, 0.6266, 0.4024, 0.3029, 0.2054, 0.1627, 0.1246,  0.1052,  0.09280, 0.08415, 0.07250, 0.06448, 0.05730, 0.05209, 0.04523, 0.03794, 0.03435, 0.03245, 0.03144, 0.03079, 0.03096, 0.03235],
    26: [68.90,  26.66,  6.879,  2.658,  1.454,  0.9686, 0.5955, 0.4316, 0.2752, 0.2083, 0.1518,  0.1251,  0.1088,  0.09792, 0.08373, 0.07419, 0.06581, 0.05981, 0.05212, 0.04422, 0.04053, 0.03874, 0.03794, 0.03775, 0.03846, 0.04097],
    29: [89.49,  35.02,  9.146,  3.545,  1.929,  1.273,  0.7667, 0.5446, 0.3352, 0.2469, 0.1737,  0.1404,  0.1207,  0.1080,  0.09177, 0.08106, 0.07181, 0.06526, 0.05704, 0.04877, 0.04501, 0.04330, 0.04264, 0.04280, 0.04386, 0.04716],
    30: [98.60,  38.74,  10.17,  3.951,  2.148,  1.413,  0.8442, 0.5944, 0.3601, 0.2625, 0.1823,  0.1463,  0.1252,  0.1117,  0.09467, 0.08351, 0.07394, 0.06722, 0.05882, 0.05044, 0.04669, 0.04504, 0.04448, 0.04481, 0.04606, 0.04973],
    35: [21.39,  55.87,  14.99,  5.901,  3.214,  2.104,  1.241,  0.8588, 0.4982, 0.3497, 0.2286,  0.1773,  0.1486,  0.1308,  0.1092,  0.09555, 0.08427, 0.07655, 0.06724, 0.05832, 0.05456, 0.05313, 0.05291, 0.05396, 0.05593, 0.06118],
    38: [20.79,  69.62,  19.16,  7.630,  4.181,  2.742,  1.613,  1.106,  0.6251, 0.4279, 0.2706,  0.2054,  0.1695,  0.1476,  0.1217,  0.1059,  0.09316, 0.08463, 0.07447, 0.06493, 0.06101, 0.05964, 0.05957, 0.06102, 0.06346, 0.06976],
    42: [27.99,  12.66,  25.86,  10.45,  5.774,  3.800,  2.238,  1.527,  0.8442, 0.5641, 0.3413,  0.2512,  0.2028,  0.1741,  0.1411,  0.1216,  0.1064,  0.09644, 0.08488, 0.07446, 0.07043, 0.06923, 0.06948, 0.07169, 0.07493, 0.08301],
    47: [38.01,  17.34,  36.04,  14.80,  8.257,  5.465,  3.235,  2.205,  1.201,  0.7848, 0.4535,  0.3216,  0.2528,  0.2130,  0.1687,  0.1434,  0.1246,  0.1126,  0.09913, 0.08757, 0.08344, 0.08253, 0.08328, 0.08657, 0.09093, 0.1015],
    50: [44.71,  20.51,  42.84,  17.75,  9.954,  6.609,  3.927,  2.679,  1.451,  0.9375, 0.5300,  0.3688,  0.2856,  0.2382,  0.1862,  0.1570,  0.1358,  0.1225,  0.1079,  0.09567, 0.09152, 0.09083, 0.09190, 0.09585, 0.1009,  0.1130],
    52: [49.40,  18.88,  5.311,  18.23,  10.22,  6.742,  3.958,  2.681,  1.439,  0.9163, 0.5112,  0.3526,  0.2713,  0.2255,  0.1753,  0.1475,  0.1277,  0.1153,  0.1016,  0.09026, 0.08633, 0.08568, 0.08669, 0.09039, 0.09509, 0.1064],
    53: [52.97,  24.49,  7.967,  21.55,  12.16,  8.105,  4.835,  3.304,  1.783,  1.139,  0.6290,  0.4293,  0.3274,  0.2704,  0.2084,  0.1743,  0.1501,  0.1352,  0.1190,  0.1059,  0.1017,  0.1012,  0.1026,  0.1074,  0.1132,  0.1271],
    55: [59.10,  27.49,  8.999,  24.28,  13.76,  9.193,  5.497,  3.758,  2.023,  1.284,  0.7000,  0.4718,  0.3563,  0.2923,  0.2233,  0.1859,  0.1597,  0.1437,  0.1266,  0.1130,  0.1088,  0.1085,  0.1102,  0.1155,  0.1220,  0.1372],
    56: [62.26,  23.97,  6.787,  22.58,  12.74,  8.423,  4.953,  3.356,  1.789,  1.124,  0.6087,  0.4101,  0.3100,  0.2547,  0.1951,  0.1627,  0.1401,  0.1263,  0.1112,  0.09907, 0.09512, 0.09471, 0.09611, 0.1006,  0.1061,  0.1192],
    57: [66.65,  31.22,  10.30,  27.67,  15.77,  10.57,  6.342,  4.342,  2.333,  1.471,  0.7913,  0.5269,  0.3941,  0.3210,  0.2430,  0.2011,  0.1722,  0.1548,  0.1364,  0.1221,  0.1179,  0.1178,  0.1198,  0.1259,  0.1331,  0.1500],
    60: [76.81,  36.26,  12.06,  5.479,  18.50,  12.46,  7.508,  5.149,  2.765,  1.730,  0.9163,  0.6012,  0.4445,  0.3590,  0.2689,  0.2211,  0.1886,  0.1693,  0.1493,  0.1342,  0.1300,  0.1303,  0.1328,  0.1399,  0.1482,  0.1674],
    64: [88.91,  34.67,  9.946,  4.101,  2.333,  11.98,  7.099,  4.828,  2.559,  1.584,  0.8240,  0.5356,  0.3935,  0.3168,  0.2364,  0.1942,  0.1656,  0.1487,  0.1308,  0.1170,  0.1130,  0.1132,  0.1154,  0.1216,  0.1288,  0.1456],
    68: [108.1,  51.99,  17.63,  8.081,  4.455,  18.69,  11.41,  7.882,  4.238,  2.616,  1.341,   0.8482,  0.6087,  0.4812,  0.3502,  0.2827,  0.2383,  0.2128,  0.1875,  0.1699,  0.1658,  0.1672,  0.1712,  0.1815,  0.1930,  0.2193],
    74: [138.9,  65.73,  22.73,  10.52,  5.829,  3.597,  7.810,  4.438,  1.581,  0.7844, 0.3238,  0.1925,  0.1379,  0.1093,  0.07994, 0.06548, 0.05586, 0.05018, 0.04433, 0.04038, 0.03966, 0.04022, 0.04138, 0.04422, 0.04730, 0.05421],
    79: [165.4,  78.83,  27.64,  12.90,  7.185,  4.445,  2.094,  5.158,  1.863,  0.9234, 0.3765,  0.2202,  0.1553,  0.1217,  0.08771, 0.07102, 0.05996, 0.05356, 0.04716, 0.04300, 0.04237, 0.04314, 0.04453, 0.04782, 0.05130, 0.05900],
    82: [129.0,  86.10,  30.30,  14.40,  7.960,  4.960,  2.320,  5.550,  2.010,  0.9990, 0.4030,  0.2320,  0.1610,  0.1250,  0.08870, 0.07080, 0.05670, 0.04750, 0.03700, 0.02780, 0.02420, 0.02270, 0.02210, 0.02220, 0.02300, 0.02570],
    83: [134.0,  89.80,  31.60,  15.00,  8.310,  5.180,  2.420,  5.740,  2.080,  1.040,  0.4170,  0.2400,  0.1670,  0.1290,  0.09170, 0.07310, 0.05840, 0.04890, 0.03800, 0.02840, 0.02470, 0.02310, 0.02250, 0.02260, 0.02340, 0.02610],
    90: [126.9,  115.6,  41.61,  19.99,  11.27,  7.041,  3.347,  1.869,  2.739,  1.372,  0.5515,  0.3125,  0.2127,  0.1618,  0.1116,  0.08757, 0.07217, 0.06378, 0.05582, 0.05136, 0.05118, 0.05268, 0.05485, 0.05968, 0.06459, 0.07512],
    92: [135.4,  123.5,  44.63,  21.49,  12.14,  7.596,  3.619,  2.023,  2.956,  1.484,  0.5962,  0.3366,  0.2281,  0.1729,  0.1186,  0.09265, 0.07603, 0.06705, 0.05859, 0.05397, 0.05387, 0.05553, 0.05789, 0.06311, 0.06837, 0.07965]
}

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
        if val <= 0:
            raise ValueError(f"Photon energy must be > 0 MeV (got {val}).")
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

    total_pct = float(np.sum(percentages))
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

    compound_wt_pct = {
        f: round(wf * 100.0, 4) for f, wf in zip(formulas, compound_wt_fracs)
    }

    elemental_w = {}
    for formula, c_wf in zip(formulas, compound_wt_fracs):
        if c_wf > 0:
            _, el_fracs = get_compound_molar_mass_and_fractions(formula)
            for el, ew in el_fracs.items():
                elemental_w[el] = elemental_w.get(el, 0.0) + (c_wf * ew)

    return compound_wt_pct, elemental_w


def _klein_nishina_compton_mac(Z: int, A: float, energies_MeV: np.ndarray) -> np.ndarray:
    """Incoherent (Compton) mass attenuation coefficient using Klein-Nishina + Waller-Hartree S(q, Z)."""
    r_e = 2.8179403262e-13
    m_e_MeV = 0.51099895
    alpha = energies_MeV / m_e_MeV
    term1 = ((1.0 + alpha) / (alpha ** 2)) * (
        (2.0 * (1.0 + alpha) / (1.0 + 2.0 * alpha)) - (np.log(1.0 + 2.0 * alpha) / alpha)
    )
    term2 = np.log(1.0 + 2.0 * alpha) / (2.0 * alpha)
    term3 = (1.0 + 3.0 * alpha) / ((1.0 + 2.0 * alpha) ** 2)
    sigma_kn = 2.0 * np.pi * (r_e ** 2) * (term1 + term2 - term3)
    s_incoherent = energies_MeV / (energies_MeV + 0.0028 * (Z ** 0.65))
    return N_A * (Z / A) * sigma_kn * s_incoherent


def get_element_cross_sections_nist(Z: int, energies_MeV: np.ndarray):
    """
    Retrieve total mass attenuation coefficient (MAC_total, cm2/g) and
    incoherent/Compton MAC (MAC_compton, cm2/g) for element Z (1..92).
    Uses xraylib if available, otherwise interpolates from tabulated NIST XCOM data.
    """
    if HAS_XRAYLIB:
        mac_total = np.zeros_like(energies_MeV, dtype=float)
        mac_compton = np.zeros_like(energies_MeV, dtype=float)
        for idx, e_mev in enumerate(energies_MeV):
            e_kev = float(e_mev) * 1000.0
            mac_total[idx] = xrl.CS_Total(Z, e_kev)
            mac_compton[idx] = xrl.CS_Compt(Z, e_kev)
        return mac_total, mac_compton

    elem_sym = Z_TO_ELEM[Z]
    _, A, _, _ = ELEMENTS_DB[elem_sym]

    if Z in NIST_XCOM_TOTAL_26:
        ref_vals = np.array(NIST_XCOM_TOTAL_26[Z], dtype=float)
        mac_total = np.exp(
            np.interp(np.log(energies_MeV), np.log(PHYX_ENERGIES), np.log(ref_vals))
        )
    else:
        known_zs = sorted(NIST_XCOM_TOTAL_26.keys())
        if Z < known_zs[0]:
            z_lo = z_hi = known_zs[0]
        elif Z > known_zs[-1]:
            z_lo = z_hi = known_zs[-1]
        else:
            z_lo = max(k for k in known_zs if k <= Z)
            z_hi = min(k for k in known_zs if k >= Z)

        mac_lo = np.exp(
            np.interp(np.log(energies_MeV), np.log(PHYX_ENERGIES), np.log(NIST_XCOM_TOTAL_26[z_lo]))
        )
        if z_lo == z_hi:
            mac_total = mac_lo
        else:
            mac_hi = np.exp(
                np.interp(np.log(energies_MeV), np.log(PHYX_ENERGIES), np.log(NIST_XCOM_TOTAL_26[z_hi]))
            )
            w_z = (np.log(Z) - np.log(z_lo)) / (np.log(z_hi) - np.log(z_lo))
            mac_total = np.exp((1.0 - w_z) * np.log(mac_lo) + w_z * np.log(mac_hi))

    mac_compton = np.minimum(_klein_nishina_compton_mac(Z, A, energies_MeV), mac_total * 0.9995)
    return mac_total, mac_compton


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
                    num = np.log10(z1) * (np.log10(r2) - np.log10(r_val)) + \
                          np.log10(z2) * (np.log10(r_val) - np.log10(r1))
                    den = np.log10(r2) - np.log10(r1)
                    zeq[e_i] = 10.0 ** (num / den)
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
    if density_g_cm3 is None or float(density_g_cm3) <= 0:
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
