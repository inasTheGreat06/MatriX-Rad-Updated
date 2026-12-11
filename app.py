import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from io import BytesIO
import base64
import time
import streamlit.components.v1 as components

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

# 1. Page Configuration
st.set_page_config(
    page_title="MatriX-Rad | Radiation Shielding Analysis",
    page_icon="⚛️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Global Matplotlib Font & Style (Linux-safe font stack)
mpl.rcParams['font.family'] = 'sans-serif'
mpl.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Liberation Sans', 'Arial', 'sans-serif']
mpl.rcParams['mathtext.fontset'] = 'stixsans'
mpl.rcParams['axes.unicode_minus'] = False

# 3. Custom CSS Styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; }

.stApp {
    background-color: #060913;
    background-image: 
        linear-gradient(rgba(14, 165, 233, 0.04) 1px, transparent 1px),
        linear-gradient(90deg, rgba(14, 165, 233, 0.04) 1px, transparent 1px);
    background-size: 32px 32px;
    color: #F8FAFC;
}

header[data-testid="stHeader"] {
    background: transparent !important;
}

section[data-testid="stSidebar"] {
    background: #0B1120 !important;
    border-right: 1px solid #1E293B !important;
}

section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
section[data-testid="stSidebar"] label {
    color: #E2E8F0 !important;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(15, 23, 42, 0.72) !important;
    border: 1px solid rgba(56, 189, 248, 0.22) !important;
    border-radius: 14px !important;
    padding: 1.25rem !important;
    backdrop-filter: blur(8px);
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
    margin-bottom: 1.25rem;
}

.hero-header-card {
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.92) 0%, rgba(12, 74, 110, 0.38) 100%);
    border: 1px solid rgba(56, 189, 248, 0.35);
    border-radius: 16px;
    padding: 1.5rem 2rem;
    margin-bottom: 1.5rem;
    display: flex;
    align-items: center;
    gap: 1.4rem;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.45);
}
.hero-title {
    font-size: 2.0rem;
    font-weight: 800;
    background: linear-gradient(90deg, #F8FAFC 0%, #38BDF8 65%, #34D399 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
    line-height: 1.15;
}
.hero-subtitle {
    color: #94A3B8;
    font-size: 0.92rem;
    margin-top: 0.35rem;
}

div.stButton > button {
    background: linear-gradient(135deg, #0284C7 0%, #0EA5E9 100%) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    padding: 0.5rem 1.25rem !important;
    transition: all 0.2s ease !important;
}
div.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 14px rgba(14, 165, 233, 0.45) !important;
}

div.stDownloadButton > button {
    background: #1E293B !important;
    color: #38BDF8 !important;
    border: 1px solid rgba(56, 189, 248, 0.4) !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
}
div.stDownloadButton > button:hover {
    background: #0F172A !important;
    border-color: #38BDF8 !important;
}

[data-testid="stDataFrame"], [data-testid="stDataEditor"] {
    border: 1px solid rgba(56, 189, 248, 0.22);
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

# 4. Header Card with Custom SVG Logo
SVG_LOGO = """
<svg width="56" height="56" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="shieldGrad" x1="8" y1="6" x2="56" y2="58" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#38BDF8"/>
      <stop offset="100%" stop-color="#10B981"/>
    </linearGradient>
  </defs>
  <path d="M32 4L10 13V30C10 44.5 19.4 57.6 32 61C44.6 57.6 54 44.5 54 30V13L32 4Z"
        fill="rgba(14, 165, 233, 0.14)" stroke="url(#shieldGrad)" stroke-width="2.5"/>
  <ellipse cx="32" cy="32" rx="15" ry="6" transform="rotate(30 32 32)" stroke="#38BDF8" stroke-width="1.6"/>
  <ellipse cx="32" cy="32" rx="15" ry="6" transform="rotate(-30 32 32)" stroke="#34D399" stroke-width="1.6"/>
  <ellipse cx="32" cy="32" rx="15" ry="6" transform="rotate(90 32 32)" stroke="#818CF8" stroke-width="1.6"/>
  <circle cx="32" cy="32" r="3.5" fill="#F8FAFC"/>
</svg>
"""

st.markdown(f"""
<div class="hero-header-card">
    <div>{SVG_LOGO}</div>
    <div>
        <h1 class="hero-title">MatriX-Rad: Radiation Shielding Analysis Workstation</h1>
        <div class="hero-subtitle">
            NIST XCOM / Phy-X/PSD Validated Engine (Z = 1–92) &bull; Interactive Composition Converter (mol% / wt%) &bull; Publication-Ready 12-Parameter Graphics
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# 5. Sidebar Controls
with st.sidebar:
    st.markdown("### ⚙️ Simulation Configuration")

    st.markdown("**1. Composition Input Unit**")
    comp_input_mode = st.radio(
        "Select Composition Unit:",
        options=["mol%", "wt%"],
        index=0,
        horizontal=True,
        help="Choose 'mol%' if your glass/alloy table is in molar percentages (automatically converted to weight fractions via molar masses), or 'wt%' for direct weight percentages."
    )

    st.markdown("---")
    st.markdown("**2. Photon Energy Selection (Phy-X Style)**")
    energy_preset = st.radio(
        "Energy Grid Mode:",
        options=[
            "Selected Energies (0.015 – 15.0 MeV)",
            "3 Representative Energies (0.100, 0.662, 1.250 MeV)",
            "Custom / Phy-X Isotopes & X-Rays Only"
        ],
        index=0,
        help="Choose the standard 26-point energy grid, the 3 representative validation energies, or build a custom energy list like Phy-X/PSD."
    )

    selected_rep_3 = []
    if energy_preset == "3 Representative Energies (0.100, 0.662, 1.250 MeV)":
        selected_rep_3 = st.multiselect(
            "Select Representative Energies:",
            options=list(REPRESENTATIVE_3_ENERGIES.keys()),
            default=list(REPRESENTATIVE_3_ENERGIES.keys()),
            help="0.100 MeV (Lower-energy), 0.662 MeV (Cs-137), 1.250 MeV (Higher-energy)."
        )
    else:
        include_rep_3_extra = st.checkbox(
            "Include 3 Representative Energies (0.100, 0.662 [Cs-137], 1.250 MeV)",
            value=True,
            help="Ensures 0.100, 0.662, and 1.250 MeV are always included in your tables and exports."
        )
        if include_rep_3_extra:
            selected_rep_3 = list(REPRESENTATIVE_3_ENERGIES.keys())

    with st.expander("☢️ Characteristic X-Rays & Isotopes (Phy-X)", expanded=False):
        selected_isotopes = st.multiselect(
            "Radioactive Isotopes:",
            options=list(RADIOACTIVE_ISOTOPES_MEV.keys()),
            default=[]
        )
        selected_xrays = st.multiselect(
            "Characteristic X-Rays:",
            options=list(CHARACTERISTIC_XRAYS_MEV.keys()),
            default=[]
        )

    custom_energy_str = st.text_input(
        "Custom Photon Energies (MeV):",
        value="",
        placeholder="e.g. 0.0595, 0.511, 0.662, 1.173, 1.332",
        help="Enter any custom photon energies in MeV separated by commas or spaces (like Phy-X custom energy input)."
    )

    st.markdown("---")
    st.markdown("**3. Parameter View**")
    selected_view = st.selectbox(
        "Select Parameter:",
        options=[
            "All Graphs (12 Graphs)",
            "Mass Attenuation Coefficient (MAC)",
            "Linear Attenuation Coefficient (LAC)",
            "Effective Conductivity (Ceff)",
            "Effective Atomic Number (Zeff)",
            "Equivalent Atomic Number (Zeq)",
            "Effective Electron Density (Neff)",
            "Compton-to-Total Ratio (R)",
            "Atomic Cross Section (ACS)",
            "Electronic Cross Section (ECS)",
            "Half Value Layer (HVL)",
            "Tenth Value Layer (TVL)",
            "Mean Free Path (MFP)"
        ],
        index=0
    )

    st.markdown("**4. Graph Styling**")
    plot_theme = st.radio(
        "Plot Theme:",
        options=["White (Journal Publication)", "Dark (Dashboard)"],
        index=0
    )
    x_scale_type = st.radio("Energy Axis Scale:", options=["Log", "Linear"], index=0, horizontal=True)
    y_scale_type = st.radio("Y-Axis Scale:", options=["Auto", "Log", "Linear"], index=0, horizontal=True)
    show_grid = st.checkbox("Show Grid Lines", value=True)
    show_markers = st.checkbox("Show Data Markers", value=True)
    line_width = st.slider("Line Width", min_value=1.0, max_value=3.5, value=1.8, step=0.1)
    marker_size = st.slider("Marker Size", min_value=2.0, max_value=8.0, value=4.2, step=0.2)

    st.markdown("---")
    st.markdown("**5. Upload Custom Sample Table (CSV / Excel)**")
    uploaded_file = st.file_uploader(
        "Upload File",
        type=["csv", "xlsx", "xls"],
        help="Columns: Sample, x, Density (g/cm³), and chemical compound columns (e.g., TeO2 (%), B2O3 (%))."
    )

    if st.button("🔄 Reset to Default Glass System"):
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.rerun()

# Assemble Active Photon Energy Grid
active_energy_list = []
if energy_preset == "Selected Energies (0.015 – 15.0 MeV)":
    active_energy_list.extend(PHYX_ENERGIES.tolist())

for rep_label in selected_rep_3:
    active_energy_list.append(REPRESENTATIVE_3_ENERGIES[rep_label])

for iso_label in selected_isotopes:
    active_energy_list.extend(RADIOACTIVE_ISOTOPES_MEV[iso_label])

for xr_label in selected_xrays:
    active_energy_list.append(CHARACTERISTIC_XRAYS_MEV[xr_label])

try:
    custom_vals = parse_custom_energies(custom_energy_str)
    active_energy_list.extend(custom_vals)
except ValueError as e:
    st.error(f"❌ Custom Energy Input Error: {e}")
    st.stop()

if len(active_energy_list) == 0:
    st.error("❌ No photon energies selected. Please select at least one energy preset, isotope, X-ray, or enter custom photon energies (MeV).")
    st.stop()

ACTIVE_ENERGIES = np.sort(np.unique(np.round(np.array(active_energy_list, dtype=float), 6)))

# 6. Default Dataset & Uploaded File Handler
def get_default_df() -> pd.DataFrame:
    return pd.DataFrame({
        "Sample": ["S1", "S2", "S3", "S4", "S5"],
        "x": [0.010, 0.020, 0.030, 0.040, 0.050],
        "Density (g/cm³)": [5.250, 5.300, 5.350, 5.400, 5.450],
        "TeO2 (%)": [48.51, 48.02, 47.53, 47.04, 46.55],
        "B2O3 (%)": [20.79, 20.58, 20.37, 20.16, 19.95],
        "ZnO (%)":  [29.70, 29.40, 29.10, 28.80, 28.50],
        "SrO (%)":  [1.00,  2.00,  3.00,  4.00,  5.00]
    })

if "base_df" not in st.session_state:
    st.session_state.base_df = get_default_df()
if "last_uploaded_name" not in st.session_state:
    st.session_state.last_uploaded_name = None

if uploaded_file is not None and uploaded_file.name != st.session_state.last_uploaded_name:
    try:
        if uploaded_file.name.lower().endswith(".csv"):
            df_in = pd.read_csv(uploaded_file)
        else:
            df_in = pd.read_excel(uploaded_file)

        df_in = df_in.dropna(how="all").reset_index(drop=True)
        if df_in.empty:
            st.error("❌ Uploaded file contains no valid data rows.")
            st.stop()

        if "Sample" not in df_in.columns:
            df_in.insert(0, "Sample", [f"S{i+1}" for i in range(len(df_in))])

        dens_candidates = [c for c in df_in.columns if "dens" in c.lower()]
        if not dens_candidates:
            st.error("❌ Uploaded file must include a 'Density (g/cm³)' column.")
            st.stop()
        if dens_candidates[0] != "Density (g/cm³)":
            df_in.rename(columns={dens_candidates[0]: "Density (g/cm³)"}, inplace=True)

        if "Total (%)" in df_in.columns:
            df_in.drop(columns=["Total (%)"], inplace=True)

        st.session_state.base_df = df_in
        st.session_state.last_uploaded_name = uploaded_file.name
        st.rerun()
    except Exception as exc:
        st.error(f"❌ Failed to read uploaded file: {exc}")
        st.stop()

# 7. Interactive Sample Composition & Density Editor
with st.container(border=True):
    st.subheader(f"🧪 Sample Composition & Density Matrix ({comp_input_mode})")

    col_add1, col_add2, col_spacer = st.columns([2, 1, 3])
    with col_add1:
        new_chem_input = st.text_input(
            "Add Chemical Component (e.g., Bi2O3, PbO, Li2O, MgO, Fe2O3):",
            placeholder="Enter valid chemical formula..."
        )
    with col_add2:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        if st.button("➕ Add Compound"):
            clean_token = new_chem_input.strip().replace("(%)", "").strip()
            if not is_valid_chemical_formula(clean_token):
                st.error(f"❌ Invalid chemical formula '{clean_token}'. Use standard element symbols (Z = 1–92), e.g., Bi2O3 or Li2O.")
            else:
                col_title = f"{clean_token} (%)"
                if col_title in st.session_state.base_df.columns:
                    st.warning(f"⚠️ '{col_title}' already exists in the table.")
                else:
                    st.session_state.base_df[col_title] = 0.0
                    st.rerun()

    meta_cols = {"Sample", "x", "Density (g/cm³)", "Total (%)"}
    chem_cols = [c for c in st.session_state.base_df.columns if c not in meta_cols]

    invalid_headers = []
    for c in chem_cols:
        formula_token = c.replace("(%)", "").strip()
        if not is_valid_chemical_formula(formula_token):
            invalid_headers.append(c)

    if invalid_headers:
        st.error(
            f"❌ Invalid chemical compound column(s) detected: {', '.join(invalid_headers)}. "
            "Please check formula spelling (elements Z = 1–92 supported)."
        )
        st.stop()

    display_df = st.session_state.base_df.copy()
    for c in ["Density (g/cm³)"] + chem_cols:
        display_df[c] = pd.to_numeric(display_df[c], errors="coerce").fillna(0.0)
    display_df["Total (%)"] = display_df[chem_cols].sum(axis=1).round(2)

    col_cfg = {
        "Sample": st.column_config.TextColumn("Sample", required=True),
        "Density (g/cm³)": st.column_config.NumberColumn("Density (g/cm³)", min_value=0.001, format="%.3f", required=True),
        "Total (%)": st.column_config.NumberColumn("Total (%)", format="%.2f", disabled=True)
    }
    if "x" in display_df.columns:
        col_cfg["x"] = st.column_config.NumberColumn("x", format="%.3f")
    for c in chem_cols:
        col_cfg[c] = st.column_config.NumberColumn(c, min_value=0.0, max_value=100.0, format="%.2f")

    edited_df = st.data_editor(
        display_df,
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        column_config=col_cfg,
        key="composition_data_editor"
    )

    edited_comp_df = edited_df.drop(columns=["Total (%)"], errors="ignore").copy()
    edited_comp_df = edited_comp_df.dropna(how="all").reset_index(drop=True)

    validation_errors = []
    if edited_comp_df.empty:
        validation_errors.append("At least one sample row is required.")
    if len(chem_cols) == 0:
        validation_errors.append("At least one chemical compound column is required.")

    for idx, row in edited_comp_df.iterrows():
        s_label = str(row.get("Sample", f"Row {idx+1}")).strip() or f"Row {idx+1}"
        dens_val = pd.to_numeric(row.get("Density (g/cm³)"), errors="coerce")
        if pd.isna(dens_val) or dens_val <= 0:
            validation_errors.append(f"Sample '{s_label}': Density must be > 0 g/cm³.")

        row_sum = 0.0
        for c in chem_cols:
            val = pd.to_numeric(row.get(c), errors="coerce")
            if pd.isna(val) or val < 0:
                validation_errors.append(f"Sample '{s_label}': Negative or invalid value in '{c}'.")
            else:
                row_sum += float(val)

        if not np.isclose(row_sum, 100.0, atol=0.5):
            validation_errors.append(
                f"Sample '{s_label}': Composition sum is {row_sum:.2f}% (must equal 100.00% ± 0.5%)."
            )

    if validation_errors:
        for err in validation_errors:
            st.error(f"❌ {err}")
        st.stop()

    chem_list = [c.replace("(%)", "").strip() for c in chem_cols]

    # Show active photon energy points summary
    energy_preview = ", ".join(f"{e:g}" for e in ACTIVE_ENERGIES)
    st.info(f"**Active Photon Energies ({len(ACTIVE_ENERGIES)} points, MeV):** {energy_preview}")

    # Show converted wt% table when mol% mode is selected
    if comp_input_mode == "mol%":
        with st.expander("⚖️ View Molar-to-Weight Fraction Conversion (mol% → wt%)", expanded=False):
            wt_rows = []
            for idx, row in edited_comp_df.iterrows():
                s_label = str(row["Sample"])
                pcts = [float(row[c]) for c in chem_cols]
                c_wt_pct, _ = convert_composition_to_elemental_weights(chem_list, pcts, input_mode="mol%")
                wt_row = {"Sample": s_label}
                for f_str in chem_list:
                    wt_row[f"{f_str} (wt%)"] = c_wt_pct[f_str]
                wt_row["Total (wt%)"] = round(sum(c_wt_pct.values()), 2)
                wt_rows.append(wt_row)
            wt_conv_df = pd.DataFrame(wt_rows)
            st.dataframe(wt_conv_df, use_container_width=True, hide_index=True)

# 8. Cached Physics Computation
@st.cache_data(show_spinner=False)
def run_cached_shielding(
    density: float,
    formulas_tuple: tuple,
    pcts_tuple: tuple,
    mode: str,
    energies_tuple: tuple
):
    return calculate_shielding_parameters(
        density_g_cm3=density,
        formulas=list(formulas_tuple),
        percentages=list(pcts_tuple),
        input_mode=mode,
        energies_MeV=np.array(energies_tuple, dtype=float)
    )

# 9. Plotting Engine & Helper
PARAM_META = {
    "Mass Attenuation Coefficient (MAC)": {
        "key": "MAC",
        "title": "Mass Attenuation Coefficient (MAC)",
        "ylabel": r"MAC ($\mathrm{cm^2/g}$)",
        "short": "MAC",
        "unit": "cm2/g"
    },
    "Linear Attenuation Coefficient (LAC)": {
        "key": "LAC",
        "title": "Linear Attenuation Coefficient (LAC)",
        "ylabel": r"LAC ($\mathrm{cm^{-1}}$)",
        "short": "LAC",
        "unit": "cm-1"
    },
    "Effective Conductivity (Ceff)": {
        "key": "Ceff",
        "title": r"Effective Conductivity ($C_{\mathrm{eff}}$)",
        "ylabel": r"$C_{\mathrm{eff}}$ ($\mathrm{S/m}$)",
        "short": "Ceff",
        "unit": "S/m"
    },
    "Effective Atomic Number (Zeff)": {
        "key": "Zeff",
        "title": r"Effective Atomic Number ($Z_{\mathrm{eff}}$)",
        "ylabel": r"$Z_{\mathrm{eff}}$",
        "short": "Zeff",
        "unit": "dimensionless"
    },
    "Equivalent Atomic Number (Zeq)": {
        "key": "Zeq",
        "title": r"Equivalent Atomic Number ($Z_{\mathrm{eq}}$)",
        "ylabel": r"$Z_{\mathrm{eq}}$",
        "short": "Zeq",
        "unit": "dimensionless"
    },
    "Effective Electron Density (Neff)": {
        "key": "Neff",
        "title": r"Effective Electron Density ($N_{\mathrm{eff}}$)",
        "ylabel": r"$N_{\mathrm{eff}}$ ($\mathrm{electrons/g}$)",
        "short": "Neff",
        "unit": "electrons/g"
    },
    "Compton-to-Total Ratio (R)": {
        "key": "R",
        "title": "Compton-to-Total Attenuation Ratio (R)",
        "ylabel": r"$R = (\mu/\rho)_{\mathrm{Compt}} / (\mu/\rho)_{\mathrm{Total}}$",
        "short": "R_ratio",
        "unit": "dimensionless"
    },
    "Atomic Cross Section (ACS)": {
        "key": "ACS",
        "title": "Atomic Cross Section (ACS)",
        "ylabel": r"ACS ($\mathrm{cm^2/atom}$)",
        "short": "ACS",
        "unit": "cm2/atom"
    },
    "Electronic Cross Section (ECS)": {
        "key": "ECS",
        "title": "Electronic Cross Section (ECS)",
        "ylabel": r"ECS ($\mathrm{cm^2/electron}$)",
        "short": "ECS",
        "unit": "cm2/electron"
    },
    "Half Value Layer (HVL)": {
        "key": "HVL",
        "title": "Half Value Layer (HVL)",
        "ylabel": "HVL (cm)",
        "short": "HVL",
        "unit": "cm"
    },
    "Tenth Value Layer (TVL)": {
        "key": "TVL",
        "title": "Tenth Value Layer (TVL)",
        "ylabel": "TVL (cm)",
        "short": "TVL",
        "unit": "cm"
    },
    "Mean Free Path (MFP)": {
        "key": "MFP",
        "title": "Mean Free Path (MFP)",
        "ylabel": "MFP (cm)",
        "short": "MFP",
        "unit": "cm"
    }
}

SERIES_COLORS = [
    "#0284C7", "#E11D48", "#059669", "#D97706", "#7C3AED",
    "#0891B2", "#DB2777", "#4F46E5", "#65A30D", "#EA580C"
]
SERIES_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">"]

def build_parameter_figure(
    param_label: str,
    samples_results: list,
    is_dark: bool,
    x_scale: str,
    y_scale: str,
    grid_on: bool,
    markers_on: bool,
    lw: float,
    ms: float,
    figsize=(6.8, 4.4)
):
    meta = PARAM_META[param_label]
    p_key = meta["key"]

    bg_color = "#0F172A" if is_dark else "#FFFFFF"
    fg_color = "#F8FAFC" if is_dark else "#111827"
    grid_color = "#334155" if is_dark else "#D1D5DB"

    fig, ax = plt.subplots(figsize=figsize, dpi=300)
    fig.patch.set_facecolor(bg_color)
    ax.set_facecolor(bg_color)

    for idx, s_name, res in samples_results:
        color = SERIES_COLORS[idx % len(SERIES_COLORS)]
        marker = SERIES_MARKERS[idx % len(SERIES_MARKERS)] if markers_on else None
        ax.plot(
            res["energies_MeV"],
            res[p_key],
            label=s_name,
            color=color,
            marker=marker,
            linewidth=lw,
            markersize=ms,
            markeredgewidth=0.6
        )

    ax.set_title(meta["title"], fontsize=11.5, fontweight="bold", color=fg_color, pad=10)
    ax.set_xlabel("Photon Energy (MeV)", fontsize=10, fontweight="semibold", color=fg_color)
    ax.set_ylabel(meta["ylabel"], fontsize=10, fontweight="semibold", color=fg_color)

    if len(ACTIVE_ENERGIES) > 1 and x_scale == "Log":
        ax.set_xscale("log")

    if y_scale == "Log":
        ax.set_yscale("log")
    elif y_scale == "Auto":
        if p_key in {"MAC", "LAC", "ACS", "ECS", "Ceff", "Neff"}:
            ax.set_yscale("log")

    ax.tick_params(colors=fg_color, labelsize=9, which="both", direction="in")
    for spine in ax.spines.values():
        spine.set_color(fg_color)
        spine.set_linewidth(0.9)

    if grid_on:
        ax.grid(True, which="major", linestyle="--", linewidth=0.6, color=grid_color, alpha=0.75)
        ax.grid(True, which="minor", linestyle=":", linewidth=0.4, color=grid_color, alpha=0.45)

    leg = ax.legend(
        frameon=True,
        facecolor=bg_color,
        edgecolor=grid_color,
        fontsize=8.5,
        loc="best"
    )
    for text in leg.get_texts():
        text.set_color(fg_color)

    fig.tight_layout()
    return fig

def fig_to_png_bytes(fig) -> bytes:
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    buf.seek(0)
    return buf.getvalue()

def build_parameter_export_df(p_key: str, samples_results: list) -> pd.DataFrame:
    out = pd.DataFrame({"Photon Energy (MeV)": ACTIVE_ENERGIES})
    for _, s_name, res in samples_results:
        out[s_name] = res[p_key]
    return out

def render_copy_button(text_payload: str, button_id: str):
    b64 = base64.b64encode(text_payload.encode("utf-8")).decode("utf-8")
    html_code = f"""
    <button id="{button_id}" onclick="
        const raw = atob('{b64}');
        navigator.clipboard.writeText(raw).then(() => {{
            const btn = document.getElementById('{button_id}');
            btn.innerText = '✅ Copied!';
            setTimeout(() => btn.innerText = '📋 Copy Table', 1800);
        }});
    " style="
        background:#1E293B; color:#38BDF8; border:1px solid rgba(56,189,248,0.45);
        border-radius:8px; padding:7px 14px; font-family:Inter,sans-serif;
        font-size:13px; font-weight:600; cursor:pointer; width:100%;
    ">📋 Copy Table</button>
    """
    components.html(html_code, height=42)

# 10. Execute Simulation & Render Results
if st.button("🚀 Run Radiation Shielding Calculation", type="primary"):
    st.session_state.run_active = True

if st.session_state.get("run_active", True):
    loader_slot = st.empty()
    loader_slot.info("⏳ Computing NIST XCOM photon cross-sections and shielding parameters...")
    t_start = time.perf_counter()

    try:
        computed_samples_data = []
        energies_tuple = tuple(float(e) for e in ACTIVE_ENERGIES)

        for idx, row in edited_comp_df.iterrows():
            s_name = str(row["Sample"]).strip()
            dens = float(row["Density (g/cm³)"])
            pcts = tuple(float(row[c]) for c in chem_cols)
            res = run_cached_shielding(
                density=dens,
                formulas_tuple=tuple(chem_list),
                pcts_tuple=pcts,
                mode=comp_input_mode,
                energies_tuple=energies_tuple
            )
            computed_samples_data.append((idx, s_name, res))

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        is_dark_theme = plot_theme.startswith("Dark")

        if selected_view == "All Graphs (12 Graphs)":
            st.success(f"✅ Completed all 12 radiation shielding parameters across {len(ACTIVE_ENERGIES)} photon energies in {elapsed_ms:.0f} ms.")
            param_names = list(PARAM_META.keys())
            for row_start in range(0, len(param_names), 2):
                cols = st.columns(2)
                for col_offset in range(2):
                    if row_start + col_offset < len(param_names):
                        p_name = param_names[row_start + col_offset]
                        with cols[col_offset]:
                            with st.container(border=True):
                                fig = build_parameter_figure(
                                    param_label=p_name,
                                    samples_results=computed_samples_data,
                                    is_dark=is_dark_theme,
                                    x_scale=x_scale_type,
                                    y_scale=y_scale_type,
                                    grid_on=show_grid,
                                    markers_on=show_markers,
                                    lw=line_width,
                                    ms=marker_size,
                                    figsize=(6.4, 4.2)
                                )
                                png_data = fig_to_png_bytes(fig)
                                plt.close(fig)
                                st.image(png_data, use_container_width=True)
                                st.download_button(
                                    label=f"⬇️ Download {PARAM_META[p_name]['short']} PNG (300 DPI)",
                                    data=png_data,
                                    file_name=f"MatriX_Rad_{PARAM_META[p_name]['short']}.png",
                                    mime="image/png",
                                    key=f"dl_grid_{PARAM_META[p_name]['key']}"
                                )
        else:
            meta = PARAM_META[selected_view]
            with st.container(border=True):
                st.subheader(f"📈 {meta['title']}")
                fig = build_parameter_figure(
                    param_label=selected_view,
                    samples_results=computed_samples_data,
                    is_dark=is_dark_theme,
                    x_scale=x_scale_type,
                    y_scale=y_scale_type,
                    grid_on=show_grid,
                    markers_on=show_markers,
                    lw=line_width,
                    ms=marker_size,
                    figsize=(9.5, 5.2)
                )
                png_data = fig_to_png_bytes(fig)
                plt.close(fig)
                st.image(png_data, use_container_width=True)

                export_df = build_parameter_export_df(meta["key"], computed_samples_data)
                tsv_str = export_df.to_csv(sep="\t", index=False)
                csv_bytes = export_df.to_csv(index=False).encode("utf-8")

                b1, b2, b3 = st.columns(3)
                with b1:
                    st.download_button(
                        label="🖼️ Download High-Res PNG (300 DPI)",
                        data=png_data,
                        file_name=f"MatriX_Rad_{meta['short']}.png",
                        mime="image/png",
                        use_container_width=True
                    )
                with b2:
                    st.download_button(
                        label="📄 Download Data (CSV)",
                        data=csv_bytes,
                        file_name=f"MatriX_Rad_{meta['short']}.csv",
                        mime="text/csv",
                        use_container_width=True
                    )
                with b3:
                    render_copy_button(tsv_str, f"copy_btn_{meta['key']}")

                st.markdown("#### 📋 Computed Numerical Data Table")
                st.dataframe(export_df, use_container_width=True, hide_index=True)

        # Full 12-parameter summary export across all active photon energies
        with st.container(border=True):
            st.subheader("📑 Export Complete All-Parameters Dataset (CSV)")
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
