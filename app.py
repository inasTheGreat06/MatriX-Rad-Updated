import streamlit as st
import streamlit.components.v1 as components
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import json
import re
import io
from physics_engine import (
    PHYX_ENERGIES,
    REPRESENTATIVE_3_ENERGIES,
    CHARACTERISTIC_XRAYS_MEV,
    RADIOACTIVE_ISOTOPES_MEV,
    is_valid_chemical_formula,
    parse_custom_energies,
    calculate_shielding_parameters,
    convert_composition_to_elemental_weights
)

# ---------------------------------------------------------
# PAGE CONFIGURATION & FULL DARK SCIENTIFIC WORKSTATION UI
# ---------------------------------------------------------
st.set_page_config(page_title="MatriX-Rad | RADIATION SHIELDING ANALYSIS", layout="wide")

st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    .stApp {
        background-color: #060B19;
        background-image:
            radial-gradient(at 15% 10%, rgba(2, 132, 199, 0.16) 0px, transparent 50%),
            radial-gradient(at 85% 90%, rgba(56, 189, 248, 0.12) 0px, transparent 50%),
            linear-gradient(to right, rgba(30, 41, 59, 0.45) 1px, transparent 1px),
            linear-gradient(to bottom, rgba(30, 41, 59, 0.45) 1px, transparent 1px);
        background-size: 100% 100%, 100% 100%, 28px 28px, 28px 28px;
        color: #F8FAFC;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1440px;
    }

    /* Hero Banner Premium MatriX-Rad */
    .hero-header {
        background: linear-gradient(135deg, #091124 0%, #0F1E3D 50%, #0369A1 100%);
        padding: 30px 38px;
        border-radius: 20px;
        margin-bottom: 20px;
        box-shadow: 0 20px 45px rgba(0, 0, 0, 0.55), inset 0 1px 0 rgba(255, 255, 255, 0.18);
        border: 1px solid rgba(56, 189, 248, 0.45);
        position: relative;
        overflow: hidden;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 20px;
    }
    .hero-glow-1 {
        position: absolute;
        top: -70px;
        left: 25%;
        width: 320px;
        height: 320px;
        background: radial-gradient(circle, rgba(56, 189, 248, 0.25) 0%, transparent 70%);
        pointer-events: none;
    }
    .brand-pill {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: rgba(56, 189, 248, 0.18);
        border: 1px solid rgba(56, 189, 248, 0.65);
        color: #38BDF8;
        padding: 6px 16px;
        border-radius: 999px;
        font-size: 14px;
        font-weight: 800;
        letter-spacing: 1.8px;
        margin-bottom: 10px;
        box-shadow: 0 0 20px rgba(56, 189, 248, 0.35);
    }
    .hero-header h1 {
        margin: 0;
        color: #FFFFFF;
        font-size: 32px;
        font-weight: 800;
        letter-spacing: 1.4px;
        text-shadow: 0 4px 16px rgba(0, 0, 0, 0.5);
    }
    .hero-graphics-group {
        display: flex;
        align-items: center;
        gap: 18px;
        flex-shrink: 0;
        z-index: 2;
    }
    .svg-glow {
        filter: drop-shadow(0 0 16px rgba(56, 189, 248, 0.55));
    }

    /* Spectrum Divider */
    .physics-divider {
        height: 5px;
        border-radius: 999px;
        background: linear-gradient(90deg, #0284C7 0%, #38BDF8 30%, #818CF8 60%, #F43F5E 85%, #FBBF24 100%);
        margin-bottom: 24px;
        box-shadow: 0 0 15px rgba(56, 189, 248, 0.45);
    }

    /* Dark Workstation Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #040812 0%, #0B132B 60%, #111C3A 100%);
        border-right: 1px solid rgba(56, 189, 248, 0.3);
    }
    [data-testid="stSidebar"] * {
        color: #F1F5F9 !important;
    }
    [data-testid="stSidebar"] textarea, [data-testid="stSidebar"] input {
        background-color: #060B19 !important;
        border: 1px solid #38BDF8 !important;
        border-radius: 10px !important;
        color: #38BDF8 !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 13px !important;
    }
    [data-testid="stSidebar"] h2 {
        color: #38BDF8 !important;
        font-weight: 800 !important;
        letter-spacing: 0.6px;
    }
    .sidebar-brand-box {
        background: linear-gradient(135deg, rgba(2, 132, 199, 0.28) 0%, rgba(15, 23, 42, 0.9) 100%);
        border: 1px solid rgba(56, 189, 248, 0.45);
        border-radius: 16px;
        padding: 14px 16px;
        margin-bottom: 18px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        box-shadow: 0 8px 22px rgba(0, 0, 0, 0.4);
    }
    .sidebar-brand-left {
        display: flex;
        align-items: center;
        gap: 12px;
    }
    .sidebar-brand-title {
        font-size: 20px;
        font-weight: 800;
        letter-spacing: 1px;
        color: #FFFFFF !important;
        margin: 0;
    }

    /* Dark Glass Panels */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: linear-gradient(180deg, rgba(15, 23, 42, 0.92) 0%, rgba(11, 18, 33, 0.96) 100%) !important;
        backdrop-filter: blur(12px);
        border: 1px solid rgba(56, 189, 248, 0.25) !important;
        border-top: 3px solid #38BDF8 !important;
        border-radius: 16px !important;
        padding: 20px 24px !important;
        box-shadow: 0 14px 34px rgba(0, 0, 0, 0.45) !important;
        transition: border-color 0.2s ease, box-shadow 0.2s ease;
    }
    [data-testid="stVerticalBlockBorderWrapper"]:hover {
        border-color: rgba(56, 189, 248, 0.55) !important;
        box-shadow: 0 18px 40px rgba(2, 132, 199, 0.2) !important;
    }

    h3, label, .stSelectbox label, .stMultiSelect label, .stTextInput label, .stNumberInput label {
        color: #F8FAFC !important;
        font-weight: 700 !important;
    }
    h3 {
        font-size: 20px !important;
        letter-spacing: 0.2px;
        padding-bottom: 10px;
        border-bottom: 1px solid rgba(56, 189, 248, 0.22);
        margin-bottom: 16px !important;
    }

    [data-baseweb="select"] > div, [data-baseweb="input"] > div {
        border-radius: 10px !important;
        border-color: rgba(56, 189, 248, 0.4) !important;
        background-color: #060B19 !important;
        color: #F8FAFC !important;
    }
    [data-baseweb="select"] span, [data-baseweb="input"] input {
        color: #F8FAFC !important;
    }
    [data-baseweb="tag"] {
        background-color: rgba(2, 132, 199, 0.3) !important;
        border: 1px solid #38BDF8 !important;
        color: #E0F2FE !important;
        border-radius: 6px !important;
        font-weight: 700 !important;
    }

    [data-testid="stFileUploader"] section {
        background-color: rgba(6, 11, 25, 0.75) !important;
        border: 1px dashed rgba(56, 189, 248, 0.5) !important;
        border-radius: 12px !important;
    }
    [data-testid="stFileUploader"] small, [data-testid="stFileUploader"] span {
        color: #CBD5E1 !important;
    }

    .stDownloadButton > button {
        width: 100%;
        background: linear-gradient(90deg, #0284C7 0%, #2563EB 100%);
        color: #FFFFFF !important;
        border: 1px solid rgba(125, 211, 252, 0.4);
        border-radius: 10px;
        font-weight: 700;
        letter-spacing: 0.4px;
        padding: 0.55rem 1.2rem;
        box-shadow: 0 4px 16px rgba(2, 132, 199, 0.35);
        transition: all 0.25s ease;
    }
    .stDownloadButton > button:hover {
        background: linear-gradient(90deg, #0EA5E9 0%, #3B82F6 100%);
        transform: translateY(-1px);
        box-shadow: 0 6px 22px rgba(56, 189, 248, 0.55);
    }

    /* Center-Screen Calculation Loading Overlay */
    .matrix-loader-overlay {
        position: fixed;
        top: 0;
        left: 0;
        width: 100vw;
        height: 100vh;
        background: rgba(6, 11, 25, 0.78);
        backdrop-filter: blur(8px);
        z-index: 999999;
        display: flex;
        align-items: center;
        justify-content: center;
    }
    .matrix-loader-card {
        background: linear-gradient(145deg, #091124 0%, #0F1E3D 100%);
        border: 1px solid rgba(56, 189, 248, 0.65);
        border-radius: 22px;
        padding: 32px 44px;
        text-align: center;
        box-shadow: 0 0 45px rgba(56, 189, 248, 0.35), 0 20px 50px rgba(0, 0, 0, 0.7);
    }
    .matrix-atom-spinner {
        position: relative;
        width: 74px;
        height: 74px;
        margin: 0 auto 18px auto;
    }
    .matrix-atom-ring {
        position: absolute;
        inset: 0;
        border-radius: 50%;
        border: 3px solid transparent;
    }
    .matrix-atom-ring.r1 {
        border-top-color: #38BDF8;
        border-right-color: #38BDF8;
        animation: matrixSpin 1.1s linear infinite;
    }
    .matrix-atom-ring.r2 {
        inset: 9px;
        border-bottom-color: #FBBF24;
        border-left-color: #FBBF24;
        animation: matrixSpinReverse 0.85s linear infinite;
    }
    .matrix-atom-ring.r3 {
        inset: 18px;
        border-top-color: #818CF8;
        animation: matrixSpin 0.65s linear infinite;
    }
    .matrix-atom-core {
        position: absolute;
        top: 50%;
        left: 50%;
        width: 14px;
        height: 14px;
        transform: translate(-50%, -50%);
        border-radius: 50%;
        background: #FBBF24;
        box-shadow: 0 0 16px #FBBF24, 0 0 28px #38BDF8;
    }
    .matrix-loader-title {
        color: #FFFFFF;
        font-size: 18px;
        font-weight: 800;
        letter-spacing: 1.1px;
        margin: 0 0 6px 0;
    }
    .matrix-loader-sub {
        color: #7DD3FC;
        font-family: 'JetBrains Mono', monospace;
        font-size: 13px;
        margin: 0;
    }
    @keyframes matrixSpin {
        0%   { transform: rotate(0deg); }
        100% { transform: rotate(360deg); }
    }
    @keyframes matrixSpinReverse {
        0%   { transform: rotate(360deg); }
        100% { transform: rotate(0deg); }
    }
    </style>
""", unsafe_allow_html=True)

# Hero Banner
st.markdown("""
    <div class="hero-header">
        <div class="hero-glow-1"></div>
        <div style="z-index: 2;">
            <div class="brand-pill">☢️ MatriX-Rad</div>
            <h1>RADIATION SHIELDING ANALYSIS</h1>
        </div>
        <div class="hero-graphics-group">
            <svg class="svg-glow" width="220" height="105" viewBox="0 0 220 105" fill="none" xmlns="http://www.w3.org/2000/svg">
                <path d="M8 52 Q 16 18, 24 52 T 40 52 T 56 52 T 72 52 T 88 52"
                      stroke="#FBBF24" stroke-width="2.8" stroke-linecap="round" fill="none"/>
                <polygon points="90,52 81,46 81,58" fill="#FBBF24"/>
                <rect x="96" y="12" width="28" height="81" rx="6" fill="rgba(56, 189, 248, 0.25)" stroke="#38BDF8" stroke-width="2.2"/>
                <line x1="96" y1="32" x2="124" y2="32" stroke="#7DD3FC" stroke-width="1" stroke-dasharray="3 2"/>
                <line x1="96" y1="52" x2="124" y2="52" stroke="#7DD3FC" stroke-width="1" stroke-dasharray="3 2"/>
                <line x1="96" y1="72" x2="124" y2="72" stroke="#7DD3FC" stroke-width="1" stroke-dasharray="3 2"/>
                <path d="M130 52 Q 138 40, 146 52 T 162 52 T 178 52 T 194 52"
                      stroke="#38BDF8" stroke-width="2.2" stroke-linecap="round" fill="none"/>
                <polygon points="202,52 193,47 193,57" fill="#38BDF8"/>
            </svg>
            <svg class="svg-glow" width="110" height="110" viewBox="0 0 120 120" fill="none" xmlns="http://www.w3.org/2000/svg">
                <path d="M60 6L104 24V58C104 85.5 85.2 110.2 60 116C34.8 110.2 16 85.5 16 58V24L60 6Z"
                      stroke="#38BDF8" stroke-width="2.5" fill="rgba(56, 189, 248, 0.12)"/>
                <ellipse cx="60" cy="60" rx="35" ry="13" transform="rotate(-30 60 60)" stroke="#7DD3FC" stroke-width="1.8"/>
                <ellipse cx="60" cy="60" rx="35" ry="13" transform="rotate(30 60 60)" stroke="#7DD3FC" stroke-width="1.8"/>
                <ellipse cx="60" cy="60" rx="35" ry="13" transform="rotate(90 60 60)" stroke="#38BDF8" stroke-width="1.8"/>
                <circle cx="60" cy="60" r="6.5" fill="#FBBF24"/>
                <circle cx="32" cy="44" r="3" fill="#38BDF8"/>
                <circle cx="88" cy="76" r="3" fill="#38BDF8"/>
                <circle cx="60" cy="25" r="3" fill="#7DD3FC"/>
            </svg>
        </div>
    </div>
    <div class="physics-divider"></div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# HELPER: FILE PARSER FOR COMPOSITION & SAMPLE IMPORT (CSV & TXT)
# ---------------------------------------------------------
_TOKEN_PATTERN = re.compile(r'\b(?:[A-Z][a-z]?[0-9₀-₉]*)+\b')

def normalize_extracted_dataframe(df_raw):
    """Clean column names and map valid chemical columns into MatriX-Rad DataFrame."""
    if df_raw is None or df_raw.empty:
        return None, None
    df_raw.columns = [str(c).strip().replace("\n", " ") for c in df_raw.columns]
    ignore_keywords = ["sampel", "sample", "density", "rho", "jumlah", "total", "no", "id", "x"]
    detected_chems = []
    rename_map = {}
    for col in df_raw.columns:
        col_clean = re.sub(r'\(.*?\)', '', col).replace("%", "").strip()
        col_lower = col_clean.lower()
        if col_lower in ["sampel", "sample", "sample id", "name", "code"]:
            rename_map[col] = "Sample"
        elif "density" in col_lower or col_lower in ["rho", "ρ"]:
            rename_map[col] = "Density (g/cm³)"
        elif col_lower == "x":
            rename_map[col] = "x"
        elif not any(k == col_lower for k in ignore_keywords):
            if is_valid_chemical_formula(col_clean):
                detected_chems.append(col_clean)
                rename_map[col] = f"{col_clean} (%)"
            else:
                raise ValueError(f"Unrecognized or invalid chemical column header: '{col}'.")
    if not detected_chems:
        raise ValueError("No valid chemical formula columns were detected in the uploaded file.")
    df_clean = df_raw.rename(columns=rename_map).copy()
    keep_cols = []
    if "Sample" in df_clean.columns:
        keep_cols.append("Sample")
    if "x" in df_clean.columns:
        keep_cols.append("x")
    if "Density (g/cm³)" in df_clean.columns:
        keep_cols.append("Density (g/cm³)")
    keep_cols.extend([f"{c} (%)" for c in detected_chems])
    df_clean = df_clean[keep_cols].dropna(how="all")
    if "Sample" not in df_clean.columns:
        df_clean["Sample"] = [f"S{i+1}" for i in range(len(df_clean))]
    if "Density (g/cm³)" not in df_clean.columns:
        raise ValueError("Missing required 'Density (g/cm³)' column in uploaded table.")
    if "x" not in df_clean.columns:
        df_clean["x"] = 0.00
    return ", ".join(detected_chems), df_clean

def parse_uploaded_composition_file(uploaded_file):
    """Extract chemical formulas list and/or full sample DataFrame from CSV or TXT."""
    fname = uploaded_file.name.lower()
    raw_bytes = uploaded_file.getvalue()
    extracted_text = ""
    df_loaded = None
    if fname.endswith(".csv"):
        df_loaded = pd.read_csv(io.BytesIO(raw_bytes))
    elif fname.endswith(".txt"):
        extracted_text = raw_bytes.decode("utf-8")
        lines = [ln.strip() for ln in extracted_text.splitlines() if ln.strip()]
        if len(lines) >= 2 and ("," in lines[0] or "\t" in lines[0] or ";" in lines[0]):
            sep = "\t" if "\t" in lines[0] else (";" if ";" in lines[0] else ",")
            df_loaded = pd.read_csv(io.StringIO(extracted_text), sep=sep)
    if df_loaded is not None and not df_loaded.empty:
        return normalize_extracted_dataframe(df_loaded)
    if extracted_text:
        tokens = _TOKEN_PATTERN.findall(extracted_text)
        valid_chems = []
        for tok in tokens:
            if is_valid_chemical_formula(tok) and tok not in valid_chems:
                valid_chems.append(tok)
        if valid_chems:
            return ", ".join(valid_chems), None
    raise ValueError(f"Could not parse chemical formulas or sample table from '{uploaded_file.name}'.")

def parse_multiple_uploaded_files(uploaded_files):
    """Combine chemical formulas and sample tables from one or more uploaded CSV/TXT files."""
    merged_chems = []
    merged_dfs = []
    for f in uploaded_files:
        chems_str, parsed_df = parse_uploaded_composition_file(f)
        if chems_str:
            for c in [x.strip() for x in chems_str.split(",") if x.strip()]:
                if c not in merged_chems:
                    merged_chems.append(c)
        if parsed_df is not None and not parsed_df.empty:
            merged_dfs.append(parsed_df)
    combined_chems_str = ", ".join(merged_chems) if merged_chems else None
    combined_df = None
    if merged_dfs:
        combined_df = pd.concat(merged_dfs, ignore_index=True).fillna(0.0)
    return combined_chems_str, combined_df

# ---------------------------------------------------------
# 2. SIDEBAR & INPUT DATA TABLE
# ---------------------------------------------------------
st.sidebar.markdown("""
    <div class="sidebar-brand-box">
        <div class="sidebar-brand-left">
            <svg width="38" height="38" viewBox="0 0 40 40" fill="none" xmlns="http://www.w3.org/2000/svg">
                <rect width="40" height="40" rx="10" fill="url(#gradSide)"/>
                <defs>
                    <linearGradient id="gradSide" x1="0" y1="0" x2="40" y2="40">
                        <stop offset="0%" stop-color="#0284C7"/>
                        <stop offset="100%" stop-color="#1E3A8A"/>
                    </linearGradient>
                </defs>
                <circle cx="20" cy="20" r="3.5" fill="#FBBF24"/>
                <ellipse cx="20" cy="20" rx="14" ry="5.2" transform="rotate(-35 20 20)" stroke="white" stroke-width="1.6"/>
                <ellipse cx="20" cy="20" rx="14" ry="5.2" transform="rotate(35 20 20)" stroke="white" stroke-width="1.6"/>
                <ellipse cx="20" cy="20" rx="14" ry="5.2" transform="rotate(90 20 20)" stroke="#7DD3FC" stroke-width="1.6"/>
            </svg>
            <p class="sidebar-brand-title">MatriX-Rad</p>
        </div>
        <span style="font-size:18px;">☢️</span>
    </div>
""", unsafe_allow_html=True)

st.sidebar.header("⚙️ Chemical Formulations")
if "chems_text_value" not in st.session_state:
    st.session_state.chems_text_value = "TeO2, B2O3, ZnO, SrO"
if "last_uploaded_sig" not in st.session_state:
    st.session_state.last_uploaded_sig = None

uploaded_comp_files = st.sidebar.file_uploader(
    "📂 Import Composition File (CSV, TXT):",
    type=["csv", "txt"],
    accept_multiple_files=True,
    key="sidebar_comp_uploader"
)
if uploaded_comp_files:
    file_sig = "|".join(f"{f.name}_{f.size}" for f in uploaded_comp_files)
    if st.session_state.last_uploaded_sig != file_sig:
        try:
            parsed_chems_str, parsed_df = parse_multiple_uploaded_files(uploaded_comp_files)
            if parsed_chems_str:
                st.session_state.chems_text_value = parsed_chems_str
                if parsed_df is not None:
                    st.session_state.phyx_table_df = parsed_df.reset_index(drop=True)
                st.session_state.last_uploaded_sig = file_sig
                st.session_state.last_action_status = "Calculating..."
                st.rerun()
        except Exception as exc:
            st.sidebar.error(f"Import Error: {exc}")

user_chems_input = st.sidebar.text_area(
    "Chemical Compositions (comma separated):",
    key="chems_text_value"
)
raw_chem_list = [c.strip() for c in user_chems_input.split(",") if c.strip() != ""]
invalid_formulas = [c for c in raw_chem_list if not is_valid_chemical_formula(c)]
if invalid_formulas:
    st.error(
        f"Invalid or unsupported chemical formula(s): {', '.join(invalid_formulas)}. "
        "Please enter valid chemical formulas (e.g., TeO2, B2O3, Li2O, Bi2O3)."
    )
    st.stop()
if not raw_chem_list:
    st.error("Please enter at least one valid chemical formula in the sidebar.")
    st.stop()

chem_list = list(dict.fromkeys(raw_chem_list))
if len(chem_list) < len(raw_chem_list):
    st.sidebar.warning("Repeated compounds are listed only once.")
chem_cols = [f"{chem} (%)" for chem in chem_list]

comp_input_mode = st.sidebar.radio(
    "⚖️ Composition Input Basis:",
    options=["mol%", "wt%"],
    index=0,
    horizontal=True,
    help="Select 'mol%' if table values are molar percentages (converted to weight fractions using molar masses), or 'wt%' if already weight percentages."
)
include_x = st.sidebar.checkbox("Include 'x' Column", value=True)

# ---------------------------------------------------------
# PHY-X/PSD ENERGY RANGE & 3 REPRESENTATIVE ENERGIES SELECTOR
# ---------------------------------------------------------
st.sidebar.markdown("---")
st.sidebar.header("⚡ Photon Energy Range (Phy-X)")

energy_mode = st.sidebar.radio(
    "Energy Grid Selection:",
    options=[
        "Selected Energies (0.015 – 15.0 MeV)",
        "3 Representative Energies (0.100, 0.662, 1.250 MeV)",
        "Custom / Phy-X Isotopes & X-Rays Only"
    ],
    index=0,
    help="Select the standard 26-point grid, 3 representative energies for validation, or custom/isotope/X-ray lines like Phy-X/PSD."
)

selected_rep_3 = []
if energy_mode == "3 Representative Energies (0.100, 0.662, 1.250 MeV)":
    selected_rep_3 = st.sidebar.multiselect(
        "Choose Representative Energies:",
        options=list(REPRESENTATIVE_3_ENERGIES.keys()),
        default=list(REPRESENTATIVE_3_ENERGIES.keys()),
        help="0.100 MeV (Lower-energy), 0.662 MeV (Cs-137 gamma-ray), 1.250 MeV (Higher-energy)."
    )
else:
    include_rep_3 = st.sidebar.checkbox(
        "Include 3 Representative Energies (0.100, 0.662 [Cs-137], 1.250 MeV)",
        value=True,
        help="Automatically includes 0.100, 0.662, and 1.250 MeV in the active energy list."
    )
    if include_rep_3:
        selected_rep_3 = list(REPRESENTATIVE_3_ENERGIES.keys())

with st.sidebar.expander("☢️ Characteristic X-Rays & Isotopes", expanded=False):
    selected_isotopes = st.multiselect(
        "Radioactive Isotopes (Phy-X):",
        options=list(RADIOACTIVE_ISOTOPES_MEV.keys()),
        default=[]
    )
    selected_xrays = st.multiselect(
        "Characteristic X-Rays (Phy-X):",
        options=list(CHARACTERISTIC_XRAYS_MEV.keys()),
        default=[]
    )

custom_energies_input = st.sidebar.text_input(
    "Custom Photon Energies (MeV):",
    value="",
    placeholder="e.g. 0.0595, 0.511, 0.662, 1.173, 1.332",
    help="Enter custom photon energies in MeV separated by commas or spaces (like Phy-X custom energy input)."
)

# Build Active Photon Energy Array
active_energies_list = []
if energy_mode == "Selected Energies (0.015 – 15.0 MeV)":
    active_energies_list.extend(PHYX_ENERGIES.tolist())

for rep_k in selected_rep_3:
    active_energies_list.append(REPRESENTATIVE_3_ENERGIES[rep_k])

for iso_k in selected_isotopes:
    active_energies_list.extend(RADIOACTIVE_ISOTOPES_MEV[iso_k])

for xr_k in selected_xrays:
    active_energies_list.append(CHARACTERISTIC_XRAYS_MEV[xr_k])

try:
    parsed_custom_energies = parse_custom_energies(custom_energies_input)
    active_energies_list.extend(parsed_custom_energies)
except ValueError as e:
    st.error(f"Custom Photon Energy Error: {e}")
    st.stop()

if len(active_energies_list) == 0:
    st.error("Please select at least one photon energy preset, isotope, X-ray, or enter custom photon energies (MeV).")
    st.stop()

ACTIVE_ENERGIES = np.sort(np.unique(np.round(np.array(active_energies_list, dtype=float), 6)))

# Fonts guaranteed available on Linux / Streamlit Cloud
FONT_STYLE_MAP = {
    "DejaVu Sans (Clean / Modern)": ("sans-serif", "DejaVu Sans", "dejavusans", "'DejaVu Sans', sans-serif"),
    "DejaVu Serif (Academic Thesis)": ("serif", "DejaVu Serif", "dejavuserif", "'DejaVu Serif', serif"),
    "DejaVu Sans Mono (Typewriter)": ("monospace", "DejaVu Sans Mono", "dejavusans", "'DejaVu Sans Mono', monospace"),
    "STIX General (Physics Journal)": ("serif", "STIXGeneral", "stix", "'STIXGeneral', Georgia, serif")
}
selected_font_label = st.sidebar.selectbox(
    "🔤 Graph Font Style:",
    options=list(FONT_STYLE_MAP.keys()),
    index=0
)
selected_font_family, selected_graph_font, selected_mathtext_set, selected_css_font = FONT_STYLE_MAP[selected_font_label]
selected_font_size = st.sidebar.slider(
    "🔠 Graph Font Size (pt):",
    min_value=8,
    max_value=24,
    value=11,
    step=1
)

st.sidebar.caption("Data: NIST up to 1 MeV, PENELOPE above 1 MeV.")

st.sidebar.markdown("---")
st.sidebar.header("📐 Axis Settings (X & Y)")
custom_xlabel = st.sidebar.text_input(
    "X-Axis Label:",
    value="Photon Energy (MeV)"
)
x_scale_type = st.sidebar.selectbox(
    "X-Axis Scale:",
    options=["log", "linear"],
    index=0
)
col_x1, col_x2 = st.sidebar.columns(2)
with col_x1:
    x_min_val = st.number_input("X Min:", value=0.01, format="%.5f")
with col_x2:
    x_max_val = st.number_input("X Max:", value=20.00, format="%.5f")

y_scale_type = st.sidebar.selectbox(
    "Y-Axis Scale:",
    options=["log", "linear"],
    index=0
)
y_range_mode = st.sidebar.selectbox(
    "Y-Axis Range:",
    options=["Auto", "Custom"],
    index=0
)
if y_range_mode == "Custom":
    col_y1, col_y2 = st.sidebar.columns(2)
    with col_y1:
        y_min_val = st.number_input("Y Min:", value=0.001, format="%.6f")
    with col_y2:
        y_max_val = st.number_input("Y Max:", value=100.0, format="%.6f")
else:
    y_min_val, y_max_val = None, None

with st.container(border=True):
    st.subheader(f"📋 Glass Sample Compositions ({comp_input_mode}) & Densities")
    if "phyx_table_df" not in st.session_state:
        st.session_state.phyx_table_df = pd.DataFrame([
            {"Sample": "S1", "x": 0.01, "Density (g/cm³)": 5.25, "TeO2 (%)": 48.51, "B2O3 (%)": 20.79, "ZnO (%)": 29.70, "SrO (%)": 1.00},
            {"Sample": "S2", "x": 0.02, "Density (g/cm³)": 5.30, "TeO2 (%)": 48.02, "B2O3 (%)": 20.58, "ZnO (%)": 29.40, "SrO (%)": 2.00},
            {"Sample": "S3", "x": 0.03, "Density (g/cm³)": 5.35, "TeO2 (%)": 47.53, "B2O3 (%)": 20.37, "ZnO (%)": 29.10, "SrO (%)": 3.00},
            {"Sample": "S4", "x": 0.04, "Density (g/cm³)": 5.40, "TeO2 (%)": 47.04, "B2O3 (%)": 20.16, "ZnO (%)": 28.80, "SrO (%)": 4.00},
            {"Sample": "S5", "x": 0.05, "Density (g/cm³)": 5.45, "TeO2 (%)": 46.55, "B2O3 (%)": 19.95, "ZnO (%)": 28.50, "SrO (%)": 5.00},
        ])
    base_df = st.session_state.phyx_table_df.copy()
    if "Sampel" in base_df.columns and "Sample" not in base_df.columns:
        base_df = base_df.rename(columns={"Sampel": "Sample"})
    if "x" not in base_df.columns:
        base_df["x"] = 0.00
    for c in chem_cols:
        if c not in base_df.columns:
            base_df[c] = 0.00

    ordered_cols = ["Sample"] + (["x"] if include_x else []) + ["Density (g/cm³)"] + chem_cols
    df_for_editor = base_df[ordered_cols].copy()
    for num_c in (["x"] if include_x else []) + ["Density (g/cm³)"] + chem_cols:
        df_for_editor[num_c] = pd.to_numeric(df_for_editor[num_c], errors="coerce").fillna(0.0)
    df_for_editor["Total (%)"] = df_for_editor[chem_cols].sum(axis=1).round(4)

    col_config = {
        "Sample": st.column_config.TextColumn("Sample", required=True),
        "Density (g/cm³)": st.column_config.NumberColumn("Density (g/cm³)", min_value=0.01, max_value=25.0, format="%.3f", default=5.00, required=True),
        "Total (%)": st.column_config.NumberColumn("Total (%)", format="%.2f", disabled=True)
    }
    if include_x:
        col_config["x"] = st.column_config.NumberColumn("x", format="%.3f", default=0.00)
    for c in chem_cols:
        col_config[c] = st.column_config.NumberColumn(c, min_value=0.0, max_value=100.0, format="%.2f", default=0.00)

    edited_comp_df = st.data_editor(
        df_for_editor,
        num_rows="dynamic",
        key=f"comp_editor_phyx_live_{include_x}_{'_'.join(chem_list)}",
        use_container_width=True,
        column_config=col_config
    )
    for num_c in (["x"] if include_x else []) + ["Density (g/cm³)"] + chem_cols:
        edited_comp_df[num_c] = pd.to_numeric(edited_comp_df[num_c], errors="coerce").fillna(0.0)
    edited_comp_df["Sample"] = edited_comp_df["Sample"].fillna("S_new")
    new_total = edited_comp_df[chem_cols].sum(axis=1).round(4)

    if not edited_comp_df["Total (%)"].equals(new_total) or len(edited_comp_df) != len(st.session_state.phyx_table_df):
        updated_store = st.session_state.phyx_table_df.reindex(edited_comp_df.index).copy()
        for col in ordered_cols:
            updated_store[col] = edited_comp_df[col]
        if "x" not in updated_store.columns:
            updated_store["x"] = 0.0
        st.session_state.phyx_table_df = updated_store.reset_index(drop=True)
        st.session_state.last_action_status = "Calculating..."
        st.rerun()
    else:
        for col in ordered_cols:
            st.session_state.phyx_table_df[col] = edited_comp_df[col]

    # Unique names, so samples do not overwrite each other in graphs and exports
    seen, names = set(), []
    for raw_name in edited_comp_df["Sample"].astype(str):
        name, k = raw_name, 2
        while name in seen:
            name, k = f"{raw_name} ({k})", k + 1
        seen.add(name)
        names.append(name)
    edited_comp_df["Sample"] = names

    # Strict validation checks (Fail Loudly on invalid totals or densities)
    invalid_rows = []
    for pos, (_, row) in enumerate(edited_comp_df.iterrows()):
        s_label = str(row["Sample"])
        row_sum = float(new_total.iloc[pos])
        row_dens = float(row["Density (g/cm³)"])
        if not np.isclose(row_sum, 100.0, atol=0.5):
            invalid_rows.append(f"{s_label}: total = {row_sum:.2f}% (must be 100.00%)")
        if row_dens <= 0:
            invalid_rows.append(f"{s_label}: density = {row_dens} g/cm³ (must be > 0)")
    if invalid_rows:
        st.error("Input Validation Error — please fix the following rows before computing:\n- " + "\n- ".join(invalid_rows))
        st.stop()

    # Active Photon Energy Preview Banner
    energy_preview_str = ", ".join(f"{e:g}" for e in ACTIVE_ENERGIES)
    st.info(f"⚡ **Active Photon Energies ({len(ACTIVE_ENERGIES)} points, MeV):** {energy_preview_str}")

    # Display converted Weight Percentages (wt%) transparency table when input is mol%
    if comp_input_mode == "mol%":
        with st.expander("🔍 View & Download Converted Weight Percentages (wt%)", expanded=False):
            wt_rows = []
            for idx, row in edited_comp_df.iterrows():
                pcts = [float(row[c]) for c in chem_cols]
                wt_map, _ = convert_composition_to_elemental_weights(chem_list, pcts, input_mode="mol%")
                wt_row = {"Sample": row["Sample"], "Density (g/cm³)": row["Density (g/cm³)"]}
                for chem in chem_list:
                    wt_row[f"{chem} (wt%)"] = wt_map[chem]
                wt_rows.append(wt_row)
            wt_df = pd.DataFrame(wt_rows)
            st.dataframe(wt_df, use_container_width=True, hide_index=True)
            st.download_button(
                label="📄 Download Converted wt% Table (CSV)",
                data=wt_df.to_csv(index=False).encode("utf-8"),
                file_name="converted_weight_percentages.csv",
                mime="text/csv",
                key="dl_wt_conversion_csv"
            )

# ---------------------------------------------------------
# 3. CACHED CALCULATION WRAPPER
# ---------------------------------------------------------
@st.cache_data(show_spinner=False)
def calculate_phyx_cached(density_val, chem_tuple, conc_tuple, input_mode, energies_tuple):
    return calculate_shielding_parameters(
        density_g_cm3=float(density_val),
        formulas=list(chem_tuple),
        percentages=list(conc_tuple),
        input_mode=input_mode,
        energies_MeV=np.array(energies_tuple, dtype=float)
    )

# ---------------------------------------------------------
# 4. RENDERING GRAPHS WITH INTERACTIVE ZOOM + JPEG/CSV/TXT EXPORT
# ---------------------------------------------------------
st.markdown("<br>", unsafe_allow_html=True)
with st.container(border=True):
    col_head1, col_head2 = st.columns([1.6, 1.4])
    with col_head2:
        graph_scale_preset = st.selectbox(
            "📈 Graph Scale Option:",
            options=[
                "Log-Log Scale",
                "Normal Scale (Linear)",
                "Custom (Use Sidebar Axis Settings)"
            ],
            index=0
        )
    if graph_scale_preset == "Log-Log Scale":
        effective_x_scale = "log"
        effective_y_scale = "log"
        header_scale_label = "Log-Log Scale"
    elif graph_scale_preset == "Normal Scale (Linear)":
        effective_x_scale = "linear"
        effective_y_scale = "linear"
        header_scale_label = "Normal Scale"
    else:
        effective_x_scale = x_scale_type
        effective_y_scale = y_scale_type
        header_scale_label = f"{x_scale_type.capitalize()}-{y_scale_type.capitalize()} Scale"

    with col_head1:
        st.subheader(f"📊 Output Graphs ({header_scale_label})")

    col_param, col_samp = st.columns([1.2, 1.8])
    with col_param:
        graph_option = st.selectbox(
            "Select Graph Parameter to Display:",
            [
                "All Graphs (12 Graphs)",
                "MAC (Mass Attenuation Coefficient)",
                "LAC (Linear Attenuation Coefficient)",
                "ECS (Electronic Cross Section)",
                "ACS (Atomic Cross Section)",
                "Zeff (Effective Atomic Number)",
                "Zeq (Equivalent Atomic Number)",
                "Ceff (Effective Conductivity)",
                "Neff (Effective Electron Density)",
                "R (Compton / Total Attenuation Ratio)",
                "MFP (Mean Free Path)",
                "HVL (Half Value Layer)",
                "TVL (Tenth Value Layer)"
            ]
        )
    with col_samp:
        available_samples = [
            str(row["Sample"]) if pd.notnull(row["Sample"]) else f"S{idx+1}"
            for idx, row in edited_comp_df.iterrows()
        ]
        selected_samples = st.multiselect(
            "Select Samples to Display on Graph:",
            options=available_samples,
            default=available_samples
        )

# Detect exact user action for dynamic loader subtitle
energies_tuple_sig = tuple(float(e) for e in ACTIVE_ENERGIES)
curr_calc_sig = (user_chems_input, comp_input_mode, edited_comp_df.to_json(), energies_tuple_sig)
curr_font_sig = (selected_font_label, selected_font_size)
curr_axis_sig = (
    graph_scale_preset, custom_xlabel, effective_x_scale, x_min_val, x_max_val,
    effective_y_scale, y_range_mode, y_min_val, y_max_val
)
curr_view_sig = (graph_option, tuple(selected_samples))

if "prev_sigs" not in st.session_state:
    dynamic_loader_text = st.session_state.pop("last_action_status", "Initializing...")
else:
    prev_calc, prev_font, prev_axis, prev_view = st.session_state.prev_sigs
    if st.session_state.get("last_action_status"):
        dynamic_loader_text = st.session_state.pop("last_action_status")
    elif curr_calc_sig != prev_calc:
        dynamic_loader_text = "Calculating..."
    elif curr_font_sig != prev_font:
        dynamic_loader_text = "Formatting font..."
    elif curr_axis_sig != prev_axis:
        dynamic_loader_text = "Updating axis..."
    elif curr_view_sig != prev_view:
        dynamic_loader_text = "Rendering graphs..."
    else:
        dynamic_loader_text = "Updating labels..."
st.session_state.prev_sigs = (curr_calc_sig, curr_font_sig, curr_axis_sig, curr_view_sig)

markers = ['o', 's', '^', 'D', 'v', 'p', '*', 'X']
svg_marker_types = ['circle', 'square', 'triangle', 'diamond', 'triangle-down', 'pentagon', 'star', 'cross']
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f']

graph_configs = {
    "MAC":  {"title": "MAC",  "ylabel": "MAC (cm²/g)",           "ylim": None},
    "LAC":  {"title": "LAC",  "ylabel": "LAC (cm⁻¹)",            "ylim": None},
    "ECS":  {"title": "ECS",  "ylabel": "ECS (cm²/electron)",    "ylim": None},
    "ACS":  {"title": "ACS",  "ylabel": "ACS (cm²/atom)",        "ylim": None},
    "Zeff": {"title": "Zeff", "ylabel": "Zeff",                  "ylim": None},
    "Zeq":  {"title": "Zeq",  "ylabel": "Zeq",                   "ylim": None},
    "Ceff": {"title": "Ceff", "ylabel": "Ceff (S/m)",            "ylim": None},
    "Neff": {"title": "Neff", "ylabel": "Neff (electrons/g)",    "ylim": None},
    "R":    {"title": "R",    "ylabel": "R (Compton / Total)",   "ylim": None},
    "MFP":  {"title": "MFP",  "ylabel": "MFP (cm)",              "ylim": None},
    "HVL":  {"title": "HVL",  "ylabel": "HVL (cm)",              "ylim": None},
    "TVL":  {"title": "TVL",  "ylabel": "TVL (cm)",              "ylim": None}
}

@st.cache_data(show_spinner=False, max_entries=64)
def build_graph_artifacts_cached(
    param_key, active_title, active_ylabel, xlabel_str,
    x_scale, y_scale, xlim_tuple, ylim_tuple,
    font_family, graph_font, mathtext_set, css_font, font_size,
    energies_tuple, series_tuple
):
    """Cached generator for high-DPI JPEG bytes, CSV/TXT bytes, and interactive SVG payload."""
    plt.rcParams['font.family'] = font_family
    plt.rcParams['font.sans-serif'] = [graph_font, 'DejaVu Sans']
    plt.rcParams['font.serif'] = [graph_font, 'DejaVu Serif']
    plt.rcParams['font.monospace'] = [graph_font, 'DejaVu Sans Mono']
    plt.rcParams['mathtext.fontset'] = mathtext_set

    energies_arr = np.array(energies_tuple, dtype=float)
    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=150)
    export_dict = {xlabel_str: energies_arr}
    series_payload = []

    for idx, s_name, y_tuple in series_tuple:
        y_vals = np.array(y_tuple, dtype=float)
        export_dict[f"{s_name} ({active_ylabel})"] = y_vals
        line_color = colors[idx % len(colors)]
        series_payload.append({
            "name": s_name,
            "x": [float(v) for v in energies_arr],
            "y": [float(v) for v in y_vals],
            "color": line_color,
            "marker": svg_marker_types[idx % len(svg_marker_types)]
        })
        ax.plot(
            energies_arr, y_vals,
            label=s_name,
            color=line_color,
            marker=markers[idx % len(markers)],
            markevery=1,
            markersize=6,
            markerfacecolor='none',
            markeredgewidth=1.2,
            linewidth=1.5
        )

    ax.set_xscale(x_scale)
    ax.set_yscale(y_scale)
    ax.set_xlim(xlim_tuple[0], xlim_tuple[1])
    ax.set_ylim(ylim_tuple[0], ylim_tuple[1])

    font_props = {'family': font_family, 'size': font_size}
    title_props = {'family': font_family, 'size': font_size + 2}
    ax.set_xlabel(xlabel_str, fontdict=font_props)
    ax.set_ylabel(active_ylabel, fontdict=font_props)
    ax.set_title(active_title, fontdict=title_props)
    ax.tick_params(axis='both', which='major', labelsize=max(7, font_size - 1))
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontfamily(font_family)
    ax.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.6, color="lightgray")
    if len(series_tuple) > 0:
        ax.legend(prop={'family': font_family, 'size': max(7, font_size - 1)}, loc='upper right')

    buf = io.BytesIO()
    fig.savefig(buf, format="jpeg", dpi=300, bbox_inches="tight", facecolor="white")
    jpeg_bytes = buf.getvalue()
    buf.close()
    plt.close(fig)

    export_df = pd.DataFrame(export_dict)
    csv_bytes = export_df.to_csv(index=False).encode("utf-8")
    txt_bytes = export_df.to_csv(index=False, sep="\t").encode("utf-8")

    chart_meta = {
        "title": active_title,
        "xlabel": xlabel_str,
        "ylabel": active_ylabel,
        "xScale": x_scale,
        "yScale": y_scale,
        "xlim": [xlim_tuple[0], xlim_tuple[1]],
        "ylim": [ylim_tuple[0], ylim_tuple[1]],
        "fontFamily": css_font,
        "fontSize": int(font_size),
        "series": series_payload
    }
    return jpeg_bytes, csv_bytes, txt_bytes, json.dumps(chart_meta)

def render_interactive_zoom_svg(payload_json, css_font, dom_id):
    """Smooth 60fps client-side SVG chart with drag-box zoom, wheel zoom, dynamic dense ticks, and exact hover values."""
    payload_json = payload_json.replace("<", "\\u003c")  # cannot close the script tag
    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8" />
    <style>
      * {{ box-sizing: border-box; user-select: none; }}
      body {{
        margin: 0;
        padding: 0;
        background: #ffffff;
        font-family: {css_font};
        overflow: hidden;
      }}
      .wrap {{
        position: relative;
        width: 100%;
        height: 430px;
        background: #ffffff;
        border-radius: 10px;
      }}
      svg {{
        width: 100%;
        height: 100%;
        display: block;
        cursor: crosshair;
      }}
      .toolbar {{
        position: absolute;
        top: 8px;
        left: 10px;
        display: flex;
        gap: 6px;
        z-index: 10;
      }}
      .btn {{
        background: rgba(15, 23, 42, 0.85);
        color: #f8fafc;
        border: 1px solid #38bdf8;
        border-radius: 6px;
        padding: 3px 9px;
        font-size: 11px;
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-weight: 700;
        cursor: pointer;
        transition: background 0.15s ease;
      }}
      .btn:hover {{
        background: #0284c7;
      }}
      .tooltip {{
        position: absolute;
        pointer-events: none;
        background: rgba(9, 17, 36, 0.94);
        color: #f8fafc;
        border: 1px solid #38bdf8;
        border-radius: 8px;
        padding: 6px 10px;
        font-size: 12px;
        line-height: 1.45;
        display: none;
        z-index: 20;
        box-shadow: 0 6px 18px rgba(0,0,0,0.35);
      }}
    </style>
    </head>
    <body>
      <div class="wrap" id="wrap_{dom_id}">
        <div class="toolbar">
          <button class="btn" id="reset_{dom_id}" title="Reset Zoom (or Double-Click graph)">↺ Reset Zoom</button>
          <button class="btn" id="zin_{dom_id}" title="Zoom In">＋</button>
          <button class="btn" id="zout_{dom_id}" title="Zoom Out">－</button>
        </div>
        <svg id="svg_{dom_id}" viewBox="0 0 760 430" preserveAspectRatio="none"></svg>
        <div class="tooltip" id="tip_{dom_id}"></div>
      </div>
      <script>
      (function() {{
        const cfg = {payload_json};
        const svg = document.getElementById("svg_{dom_id}");
        const tip = document.getElementById("tip_{dom_id}");
        const wrap = document.getElementById("wrap_{dom_id}");
        const W = 760, H = 430;
        const pad = {{ left: 82, right: 26, top: 48, bottom: 58 }};
        const plotW = W - pad.left - pad.right;
        const plotH = H - pad.top - pad.bottom;
        const initX = [...cfg.xlim];
        const initY = [...cfg.ylim];
        let curX = [...initX];
        let curY = [...initY];
        const esc = (t) => String(t).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
        let rafPending = false;
        function scheduleRender() {{
          if (!rafPending) {{
            rafPending = true;
            requestAnimationFrame(() => {{
              rafPending = false;
              render();
            }});
          }}
        }}
        function toSpaceX(v) {{
          return cfg.xScale === "log" ? Math.log10(Math.max(v, 1e-30)) : v;
        }}
        function fromSpaceX(s) {{
          return cfg.xScale === "log" ? Math.pow(10, s) : s;
        }}
        function toSpaceY(v) {{
          return cfg.yScale === "log" ? Math.log10(Math.max(v, 1e-30)) : v;
        }}
        function fromSpaceY(s) {{
          return cfg.yScale === "log" ? Math.pow(10, s) : s;
        }}
        function mapX(val) {{
          const s0 = toSpaceX(curX[0]), s1 = toSpaceX(curX[1]);
          const sv = toSpaceX(val);
          return pad.left + ((sv - s0) / (s1 - s0)) * plotW;
        }}
        function unmapX(px) {{
          const s0 = toSpaceX(curX[0]), s1 = toSpaceX(curX[1]);
          const sv = s0 + ((px - pad.left) / plotW) * (s1 - s0);
          return fromSpaceX(sv);
        }}
        function mapY(val) {{
          const s0 = toSpaceY(curY[0]), s1 = toSpaceY(curY[1]);
          const sv = toSpaceY(val);
          return pad.top + plotH - ((sv - s0) / (s1 - s0)) * plotH;
        }}
        function unmapY(py) {{
          const s0 = toSpaceY(curY[0]), s1 = toSpaceY(curY[1]);
          const sv = s0 + ((pad.top + plotH - py) / plotH) * (s1 - s0);
          return fromSpaceY(sv);
        }}
        function formatNum(v) {{
          if (!isFinite(v)) return "";
          const abs = Math.abs(v);
          if (abs === 0) return "0";
          if (abs >= 1e-3 && abs < 1e4) {{
            return Number(v.toPrecision(4)).toString();
          }}
          return v.toExponential(2);
        }}
        function generateTicks(minV, maxV, scaleType) {{
          const ticks = [];
          const gridLines = [];
          if (scaleType === "log" && minV > 0 && maxV > minV) {{
            const l0 = Math.log10(minV);
            const l1 = Math.log10(maxV);
            const span = l1 - l0;
            if (span <= 0.65) {{
              const step = Math.pow(10, Math.floor(Math.log10((maxV - minV) / 6)));
              const mag = (maxV - minV) / step;
              const niceStep = mag > 10 ? step * 2 : (mag < 4 ? step * 0.5 : step);
              const start = Math.ceil(minV / niceStep) * niceStep;
              for (let v = start; v <= maxV + niceStep * 1e-6; v += niceStep) {{
                if (v >= minV && v <= maxV) {{
                  ticks.push(v);
                  gridLines.push(v);
                }}
              }}
            }} else {{
              const dStart = Math.floor(l0);
              const dEnd = Math.ceil(l1);
              let subs;
              if (span <= 1.6) subs = [1, 1.5, 2, 3, 4, 5, 6, 7, 8, 9];
              else if (span <= 3.0) subs = [1, 2, 3, 5, 7];
              else subs = [1];
              for (let d = dStart; d <= dEnd; d++) {{
                const base = Math.pow(10, d);
                for (let m = 1; m <= 9; m++) {{
                  const gv = m * base;
                  if (gv >= minV && gv <= maxV) gridLines.push(gv);
                }}
                for (const s of subs) {{
                  const tv = s * base;
                  if (tv >= minV * 0.999 && tv <= maxV * 1.001) {{
                    ticks.push(tv);
                  }}
                }}
              }}
            }}
          }} else {{
            const rawStep = (maxV - minV) / 7;
            if (rawStep > 0 && isFinite(rawStep)) {{
              const pow10 = Math.pow(10, Math.floor(Math.log10(rawStep)));
              const norm = rawStep / pow10;
              const mult = norm <= 1 ? 1 : (norm <= 2 ? 2 : (norm <= 5 ? 5 : 10));
              const step = mult * pow10;
              const start = Math.ceil(minV / step) * step;
              for (let v = start; v <= maxV + step * 1e-6; v += step) {{
                ticks.push(v);
                gridLines.push(v);
              }}
            }}
          }}
          return {{ ticks, gridLines }};
        }}
        function drawMarker(type, cx, cy, color) {{
          const r = 4.2;
          if (type === "square") {{
            return `<rect x="${{cx - r}}" y="${{cy - r}}" width="${{r*2}}" height="${{r*2}}" fill="white" stroke="${{color}}" stroke-width="1.6"/>`;
          }} else if (type === "triangle") {{
            return `<polygon points="${{cx}},${{cy - r - 1}} ${{cx - r - 1}},${{cy + r}} ${{cx + r + 1}},${{cy + r}}" fill="white" stroke="${{color}}" stroke-width="1.6"/>`;
          }} else if (type === "triangle-down") {{
            return `<polygon points="${{cx}},${{cy + r + 1}} ${{cx - r - 1}},${{cy - r}} ${{cx + r + 1}},${{cy - r}}" fill="white" stroke="${{color}}" stroke-width="1.6"/>`;
          }} else if (type === "diamond") {{
            return `<polygon points="${{cx}},${{cy - r - 1}} ${{cx + r + 1}},${{cy}} ${{cx}},${{cy + r + 1}} ${{cx - r - 1}},${{cy}}" fill="white" stroke="${{color}}" stroke-width="1.6"/>`;
          }} else if (type === "cross") {{
            return `<path d="M${{cx-r}},${{cy-r}} L${{cx+r}},${{cy+r}} M${{cx+r}},${{cy-r}} L${{cx-r}},${{cy+r}}" stroke="${{color}}" stroke-width="1.8"/>`;
          }}
          return `<circle cx="${{cx}}" cy="${{cy}}" r="${{r}}" fill="white" stroke="${{color}}" stroke-width="1.6"/>`;
        }}
        let dragStart = null;
        let dragRect = null;
        function render() {{
          const fSize = cfg.fontSize;
          const tickSize = Math.max(10, fSize - 1);
          const xInfo = generateTicks(curX[0], curX[1], cfg.xScale);
          const yInfo = generateTicks(curY[0], curY[1], cfg.yScale);
          let out = `<defs><clipPath id="clip_{dom_id}"><rect x="${{pad.left}}" y="${{pad.top}}" width="${{plotW}}" height="${{plotH}}"/></clipPath></defs>`;
          out += `<rect x="0" y="0" width="${{W}}" height="${{H}}" fill="#ffffff"/>`;
          for (const gx of xInfo.gridLines) {{
            const px = mapX(gx);
            if (px >= pad.left && px <= pad.left + plotW) {{
              out += `<line x1="${{px}}" y1="${{pad.top}}" x2="${{px}}" y2="${{pad.top + plotH}}" stroke="#e2e8f0" stroke-width="0.9" stroke-dasharray="3,3"/>`;
            }}
          }}
          for (const gy of yInfo.gridLines) {{
            const py = mapY(gy);
            if (py >= pad.top && py <= pad.top + plotH) {{
              out += `<line x1="${{pad.left}}" y1="${{py}}" x2="${{pad.left + plotW}}" y2="${{py}}" stroke="#e2e8f0" stroke-width="0.9" stroke-dasharray="3,3"/>`;
            }}
          }}
          out += `<g clip-path="url(#clip_{dom_id})">`;
          for (const s of cfg.series) {{
            let pts = [];
            for (let i = 0; i < s.x.length; i++) {{
              const px = mapX(s.x[i]);
              const py = mapY(s.y[i]);
              if (isFinite(px) && isFinite(py)) pts.push(`${{px.toFixed(2)}},${{py.toFixed(2)}}`);
            }}
            if (pts.length > 1) {{
              out += `<polyline fill="none" stroke="${{s.color}}" stroke-width="1.8" points="${{pts.join(' ')}}"/>`;
            }}
            for (let i = 0; i < s.x.length; i++) {{
              const px = mapX(s.x[i]);
              const py = mapY(s.y[i]);
              if (isFinite(px) && isFinite(py)) {{
                out += drawMarker(s.marker, px, py, s.color);
              }}
            }}
          }}
          out += `</g>`;
          out += `<rect x="${{pad.left}}" y="${{pad.top}}" width="${{plotW}}" height="${{plotH}}" fill="none" stroke="#111827" stroke-width="1.3"/>`;
          let lastXLabelPx = -999;
          for (const tx of xInfo.ticks) {{
            const px = mapX(tx);
            if (px >= pad.left - 1 && px <= pad.left + plotW + 1) {{
              out += `<line x1="${{px}}" y1="${{pad.top + plotH}}" x2="${{px}}" y2="${{pad.top + plotH + 5}}" stroke="#111827" stroke-width="1.2"/>`;
              if (px - lastXLabelPx >= 42) {{
                out += `<text x="${{px}}" y="${{pad.top + plotH + 19}}" text-anchor="middle" font-size="${{tickSize}}" fill="#111827">${{formatNum(tx)}}</text>`;
                lastXLabelPx = px;
              }}
            }}
          }}
          let lastYLabelPy = 9999;
          for (const ty of yInfo.ticks) {{
            const py = mapY(ty);
            if (py >= pad.top - 1 && py <= pad.top + plotH + 1) {{
              out += `<line x1="${{pad.left - 5}}" y1="${{py}}" x2="${{pad.left}}" y2="${{py}}" stroke="#111827" stroke-width="1.2"/>`;
              if (lastYLabelPy - py >= 18) {{
                out += `<text x="${{pad.left - 8}}" y="${{py + 4}}" text-anchor="end" font-size="${{tickSize}}" fill="#111827">${{formatNum(ty)}}</text>`;
                lastYLabelPy = py;
              }}
            }}
          }}
          out += `<text x="${{pad.left + plotW / 2}}" y="28" text-anchor="middle" font-size="${{fSize + 3}}" font-weight="700" fill="#111827">${{esc(cfg.title)}}</text>`;
          out += `<text x="${{pad.left + plotW / 2}}" y="${{H - 12}}" text-anchor="middle" font-size="${{fSize + 1}}" font-weight="600" fill="#111827">${{esc(cfg.xlabel)}}</text>`;
          out += `<text x="20" y="${{pad.top + plotH / 2}}" text-anchor="middle" font-size="${{fSize + 1}}" font-weight="600" fill="#111827" transform="rotate(-90, 20, ${{pad.top + plotH / 2}})">${{esc(cfg.ylabel)}}</text>`;
          if (cfg.series.length > 0) {{
            const legW = 86;
            const legH = cfg.series.length * 19 + 10;
            const legX = pad.left + plotW - legW - 10;
            const legY = pad.top + 10;
            out += `<rect x="${{legX}}" y="${{legY}}" width="${{legW}}" height="${{legH}}" rx="5" fill="rgba(255,255,255,0.9)" stroke="#cbd5e1" stroke-width="1"/>`;
            cfg.series.forEach((s, idx) => {{
              const itemY = legY + 15 + idx * 19;
              out += `<line x1="${{legX + 8}}" y1="${{itemY - 4}}" x2="${{legX + 26}}" y2="${{itemY - 4}}" stroke="${{s.color}}" stroke-width="1.8"/>`;
              out += drawMarker(s.marker, legX + 17, itemY - 4, s.color);
              out += `<text x="${{legX + 32}}" y="${{itemY}}" font-size="${{Math.max(10, fSize - 1)}}" fill="#111827">${{esc(s.name)}}</text>`;
            }});
          }}
          if (dragRect) {{
            out += `<rect x="${{dragRect.x}}" y="${{dragRect.y}}" width="${{dragRect.w}}" height="${{dragRect.h}}" fill="rgba(2, 132, 199, 0.16)" stroke="#0284c7" stroke-width="1.5" stroke-dasharray="4,2"/>`;
          }}
          svg.innerHTML = out;
        }}
        function getSvgCoords(evt) {{
          const rect = svg.getBoundingClientRect();
          const scaleX = W / rect.width;
          const scaleY = H / rect.height;
          return {{
            x: (evt.clientX - rect.left) * scaleX,
            y: (evt.clientY - rect.top) * scaleY,
            clientX: evt.clientX - rect.left,
            clientY: evt.clientY - rect.top
          }};
        }}
        svg.addEventListener("mousedown", (e) => {{
          const pt = getSvgCoords(e);
          if (pt.x >= pad.left && pt.x <= pad.left + plotW && pt.y >= pad.top && pt.y <= pad.top + plotH) {{
            dragStart = pt;
            dragRect = {{ x: pt.x, y: pt.y, w: 0, h: 0 }};
          }}
        }});
        window.addEventListener("mousemove", (e) => {{
          const pt = getSvgCoords(e);
          if (dragStart) {{
            const cx = Math.max(pad.left, Math.min(pad.left + plotW, pt.x));
            const cy = Math.max(pad.top, Math.min(pad.top + plotH, pt.y));
            dragRect = {{
              x: Math.min(dragStart.x, cx),
              y: Math.min(dragStart.y, cy),
              w: Math.abs(cx - dragStart.x),
              h: Math.abs(cy - dragStart.y)
            }};
            scheduleRender();
            return;
          }}
          if (pt.x >= pad.left && pt.x <= pad.left + plotW && pt.y >= pad.top && pt.y <= pad.top + plotH) {{
            let bestDist = 18;
            let bestInfo = null;
            for (const s of cfg.series) {{
              for (let i = 0; i < s.x.length; i++) {{
                const px = mapX(s.x[i]);
                const py = mapY(s.y[i]);
                const d = Math.hypot(px - pt.x, py - pt.y);
                if (d < bestDist) {{
                  bestDist = d;
                  bestInfo = {{ name: s.name, x: s.x[i], y: s.y[i], color: s.color }};
                }}
              }}
            }}
            if (bestInfo) {{
              tip.style.display = "block";
              tip.style.left = Math.min(wrap.clientWidth - 190, pt.clientX + 12) + "px";
              tip.style.top = Math.max(10, pt.clientY - 52) + "px";
              tip.innerHTML = `<b style="color:#38bdf8;">${{esc(bestInfo.name)}}</b><br>${{esc(cfg.xlabel)}}: <b>${{bestInfo.x}}</b><br>${{esc(cfg.ylabel)}}: <b>${{bestInfo.y.toPrecision(6)}}</b>`;
            }} else {{
              tip.style.display = "none";
            }}
          }} else {{
            tip.style.display = "none";
          }}
        }});
        window.addEventListener("mouseup", () => {{
          if (dragStart && dragRect && dragRect.w > 10 && dragRect.h > 10) {{
            const nx0 = unmapX(dragRect.x);
            const nx1 = unmapX(dragRect.x + dragRect.w);
            const ny0 = unmapY(dragRect.y + dragRect.h);
            const ny1 = unmapY(dragRect.y);
            if (nx1 > nx0 && ny1 > ny0) {{
              curX = [nx0, nx1];
              curY = [ny0, ny1];
            }}
          }}
          dragStart = null;
          dragRect = null;
          scheduleRender();
        }});
        svg.addEventListener("dblclick", () => {{
          curX = [...initX];
          curY = [...initY];
          scheduleRender();
        }});
        svg.addEventListener("wheel", (e) => {{
          e.preventDefault();
          const pt = getSvgCoords(e);
          if (pt.x < pad.left || pt.x > pad.left + plotW || pt.y < pad.top || pt.y > pad.top + plotH) return;
          const factor = e.deltaY < 0 ? 0.78 : 1.28;
          const sx0 = toSpaceX(curX[0]), sx1 = toSpaceX(curX[1]);
          const sy0 = toSpaceY(curY[0]), sy1 = toSpaceY(curY[1]);
          const sxc = sx0 + ((pt.x - pad.left) / plotW) * (sx1 - sx0);
          const syc = sy0 + ((pad.top + plotH - pt.y) / plotH) * (sy1 - sy0);
          curX = [fromSpaceX(sxc - (sxc - sx0) * factor), fromSpaceX(sxc + (sx1 - sxc) * factor)];
          curY = [fromSpaceY(syc - (syc - sy0) * factor), fromSpaceY(syc + (sy1 - syc) * factor)];
          scheduleRender();
        }}, {{ passive: false }});
        function zoomCenter(factor) {{
          const sx0 = toSpaceX(curX[0]), sx1 = toSpaceX(curX[1]);
          const sy0 = toSpaceY(curY[0]), sy1 = toSpaceY(curY[1]);
          const sxc = (sx0 + sx1) / 2;
          const syc = (sy0 + sy1) / 2;
          curX = [fromSpaceX(sxc - (sx1 - sx0) * 0.5 * factor), fromSpaceX(sxc + (sx1 - sx0) * 0.5 * factor)];
          curY = [fromSpaceY(syc - (sy1 - sy0) * 0.5 * factor), fromSpaceY(syc + (sy1 - sy0) * 0.5 * factor)];
          scheduleRender();
        }}
        document.getElementById("reset_{dom_id}").addEventListener("click", () => {{
          curX = [...initX];
          curY = [...initY];
          scheduleRender();
        }});
        document.getElementById("zin_{dom_id}").addEventListener("click", () => zoomCenter(0.7));
        document.getElementById("zout_{dom_id}").addEventListener("click", () => zoomCenter(1.4));
        render();
      }})();
      </script>
    </body>
    </html>
    """
    components.html(html_code, height=436, scrolling=False)

# Pre-compute active samples once per render pass
computed_samples_data = []
try:
    for idx, row in edited_comp_df.iterrows():
        s_name = str(row["Sample"])
        if s_name in selected_samples:
            density_val = float(row["Density (g/cm³)"])
            conc_tuple = tuple(float(row[f"{chem} (%)"]) for chem in chem_list)
            res = calculate_phyx_cached(
                density_val,
                tuple(chem_list),
                conc_tuple,
                comp_input_mode,
                energies_tuple_sig
            )
            computed_samples_data.append((idx, s_name, res))
except Exception as calc_err:
    st.error(f"Calculation Engine Error: {calc_err}")
    st.stop()

def display_graph_with_downloads(param_key, unique_id):
    cfg = graph_configs[param_key]
    with st.container(border=True):
        ec1, ec2 = st.columns(2)
        with ec1:
            edited_title = st.text_input(
                "Graph Title:",
                value=cfg["title"],
                key=f"edit_title_{param_key}_{unique_id}"
            )
        with ec2:
            edited_ylabel = st.text_input(
                "Y-Axis Label:",
                value=cfg["ylabel"],
                key=f"edit_ylabel_{param_key}_{unique_id}"
            )
        all_y = []
        series_tuple_list = []
        for idx, s_name, res in computed_samples_data:
            y_vals = res[param_key]
            all_y.extend(y_vals)
            series_tuple_list.append((idx, s_name, tuple(float(v) for v in y_vals)))

        # Auto-adjust X range if custom/isotope energies exceed default sidebar X limits
        e_min_active = float(np.min(ACTIVE_ENERGIES))
        e_max_active = float(np.max(ACTIVE_ENERGIES))
        user_x = (x_min_val, x_max_val) != (0.01, 20.0)
        valid_x = x_min_val < x_max_val and not (effective_x_scale == "log" and x_min_val <= 0)
        if user_x and valid_x:
            xlim_tuple = (float(x_min_val), float(x_max_val))
        elif valid_x:
            x_lo = min(float(x_min_val), e_min_active * 0.85)
            x_hi = max(float(x_max_val), e_max_active * 1.15)
            if effective_x_scale == "log" and x_lo <= 0:
                x_lo = max(1e-4, e_min_active * 0.8)
            xlim_tuple = (x_lo, x_hi)
        else:
            xlim_tuple = (max(1e-4, e_min_active * 0.8) if effective_x_scale == "log" else 0.0, max(20.0, e_max_active * 1.15))

        if y_range_mode == "Custom" and y_min_val is not None and y_max_val is not None and y_min_val < y_max_val and not (effective_y_scale == "log" and y_min_val <= 0):
            ylim_tuple = (float(y_min_val), float(y_max_val))
        elif len(all_y) > 0:
            if effective_y_scale == "linear":
                y_lo = 0.0 if np.min(all_y) >= 0 else float(np.min(all_y) * 1.1)
                y_hi = float(np.max(all_y) * 1.1)
            else:
                y_lo = float(np.min(all_y) * 0.85)
                y_hi = float(np.max(all_y) * 1.15)
                if y_lo <= 0:
                    y_lo = 1e-30
            ylim_tuple = (y_lo, max(y_hi, y_lo * 1.05))
        else:
            ylim_tuple = (0.001 if effective_y_scale == "log" else 0.0, 100.0)

        jpeg_bytes, csv_bytes, txt_bytes, payload_json = build_graph_artifacts_cached(
            param_key=param_key,
            active_title=edited_title,
            active_ylabel=edited_ylabel,
            xlabel_str=custom_xlabel,
            x_scale=effective_x_scale,
            y_scale=effective_y_scale,
            xlim_tuple=xlim_tuple,
            ylim_tuple=ylim_tuple,
            font_family=selected_font_family,
            graph_font=selected_graph_font,
            mathtext_set=selected_mathtext_set,
            css_font=selected_css_font,
            font_size=int(selected_font_size),
            energies_tuple=energies_tuple_sig,
            series_tuple=tuple(series_tuple_list)
        )
        render_interactive_zoom_svg(payload_json, selected_css_font, f"{param_key}_{unique_id}")
        b1, b2, b3 = st.columns(3)
        with b1:
            st.download_button(
                label=f"📥 Save {param_key} (JPEG)",
                data=jpeg_bytes,
                file_name=f"{param_key}_vs_Energy.jpg",
                mime="image/jpeg",
                key=f"dl_jpeg_{param_key}_{unique_id}"
            )
        with b2:
            st.download_button(
                label=f"📄 Save {param_key} (CSV)",
                data=csv_bytes,
                file_name=f"{param_key}_vs_Energy.csv",
                mime="text/csv",
                key=f"dl_csv_{param_key}_{unique_id}"
            )
        with b3:
            st.download_button(
                label=f"📝 Save {param_key} (TXT)",
                data=txt_bytes,
                file_name=f"{param_key}_vs_Energy.txt",
                mime="text/plain",
                key=f"dl_txt_{param_key}_{unique_id}"
            )

if len(selected_samples) == 0:
    st.warning("Please select at least one sample under 'Select Samples to Display on Graph'.")
else:
    loader_slot = st.empty()
    loader_slot.markdown(f"""
        <div class="matrix-loader-overlay">
            <div class="matrix-loader-card">
                <div class="matrix-atom-spinner">
                    <div class="matrix-atom-ring r1"></div>
                    <div class="matrix-atom-ring r2"></div>
                    <div class="matrix-atom-ring r3"></div>
                    <div class="matrix-atom-core"></div>
                </div>
                <p class="matrix-loader-title">CALCULATING SHIELDING PARAMETERS...</p>
                <p class="matrix-loader-sub">{dynamic_loader_text}</p>
            </div>
        </div>
    """, unsafe_allow_html=True)
    try:
        if graph_option == "All Graphs (12 Graphs)":
            keys = list(graph_configs.keys())
            for i in range(0, len(keys), 2):
                c1, c2 = st.columns(2)
                with c1:
                    display_graph_with_downloads(keys[i], i)
                with c2:
                    if i + 1 < len(keys):
                        display_graph_with_downloads(keys[i+1], i+1)
        else:
            selected_key = graph_option.split(" ")[0]
            display_graph_with_downloads(selected_key, "single")

        # Full 12-parameter summary export for validation against Phy-X/PSD
        with st.container(border=True):
            st.subheader("📑 Export Full 12-Parameter Dataset (For Phy-X/PSD Validation)")
            full_rows = []
            for idx, s_name, res in computed_samples_data:
                for e_idx, e_val in enumerate(res["energies_MeV"]):
                    full_rows.append({
                        "Sample": s_name,
                        "Energy (MeV)": float(e_val),
                        "MAC (cm2/g)": float(res["MAC"][e_idx]),
                        "LAC (cm-1)": float(res["LAC"][e_idx]),
                        "ECS (cm2/electron)": float(res["ECS"][e_idx]),
                        "ACS (cm2/atom)": float(res["ACS"][e_idx]),
                        "Zeff": float(res["Zeff"][e_idx]),
                        "Zeq": float(res["Zeq"][e_idx]),
                        "Ceff (S/m)": float(res["Ceff"][e_idx]),
                        "Neff (electrons/g)": float(res["Neff"][e_idx]),
                        "R (Compton/Total)": float(res["R"][e_idx]),
                        "MFP (cm)": float(res["MFP"][e_idx]),
                        "HVL (cm)": float(res["HVL"][e_idx]),
                        "TVL (cm)": float(res["TVL"][e_idx])
                    })
            full_df = pd.DataFrame(full_rows)
            st.dataframe(full_df.head(15), use_container_width=True, hide_index=True)
            st.download_button(
                label="📥 Download Complete All-Parameters Dataset (CSV)",
                data=full_df.to_csv(index=False).encode("utf-8"),
                file_name="MatriX_Rad_All_Parameters_Validation.csv",
                mime="text/csv",
                key="dl_all_params_csv"
            )
    finally:
        plt.close("all")
        loader_slot.empty()
