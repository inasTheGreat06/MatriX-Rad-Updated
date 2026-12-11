# MatriX-Rad: Radiation Shielding Analysis Workstation

**MatriX-Rad** is an interactive Python/Streamlit web application for calculating, visualizing, and benchmarking gamma-ray and X-ray radiation shielding parameters across 12 key physical metrics for glass, ceramic, polymer, and composite systems ($Z = 1\text{–}92$).

## Key Features
- **NIST XCOM / Phy-X/PSD Validated Cross-Sections ($Z = 1\text{–}92$):** Uses official NIST XCOM photon mass attenuation data (Hubbell & Seltzer, 2004) with log-log energy interpolation.
- **Phy-X Style Energy Range Selector:** Supports standard 26-point energy grids (`0.015 – 15.0 MeV`), 3 representative validation energies (`0.100 MeV`, `0.662 MeV [Cs-137]`, `1.250 MeV`), characteristic X-rays ($K_\alpha/K_\beta$), radioactive isotopes (`Am-241`, `Ba-133`, `Cd-109`, `Cs-137`, `Co-60`, `Eu-152`, `Fe-55`, `Na-22`, `I-131`), and arbitrary custom photon energies (MeV).
- **Dual Composition Input (`mol%` & `wt%`):** Automatically converts molar percentages (`mol%`) to elemental weight fractions ($w_i$) using exact IUPAC atomic weights.
- **Complete 12-Parameter Shielding Suite:** Computes **MAC** ($\text{cm}^2/\text{g}$), **LAC** ($\text{cm}^{-1}$), **ECS** ($\text{cm}^2/\text{electron}$), **ACS** ($\text{cm}^2/\text{atom}$), **$Z_{\text{eff}}$**, **$Z_{\text{eq}}$** (Compton-to-Total ratio interpolation), **$C_{\text{eff}}$** ($\text{S/m}$), **$N_{\text{eff}}$** ($\text{electrons/g}$), **$R$** ($(\mu/\rho)_{\text{Compt}} / (\mu/\rho)_{\text{Total}}$), **HVL** ($\text{cm}$), **TVL** ($\text{cm}$), and **MFP** ($\text{cm}$).
- **Publication-Ready Exports:** Generates 300 DPI PNG plots, parameter-specific CSV tables, clipboard TSV tables, and full multi-sample validation CSV datasets.

## Project Structure
- `app.py` — Streamlit user interface, Phy-X energy selector, interactive composition editor, and 300 DPI plotting engine.
- `physics_engine.py` — Decoupled physics computation engine, chemical formula parser ($Z = 1\text{–}92$), `mol%`/`wt%` converter, and NIST XCOM cross-section interpolator.
- `test_physics_engine.py` — Automated `pytest` verification suite benchmarked against NIST XCOM standards.
- `requirements.txt` — Python package dependencies.

## Quickstart
```bash
pip install -r requirements.txt
pytest
streamlit run app.py
