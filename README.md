# MatriX-Rad: Radiation Shielding Analysis Workstation

**MatriX-Rad** is an interactive web application built with Streamlit and Python to compute, visualize, and export 12 gamma-ray shielding parameters across standard photon energies (`0.015–15 MeV`), 3 representative validation energies (`0.100`, `0.662 [Cs-137]`, `1.250 MeV`), Phy-X characteristic X-rays/radioactive isotopes, and arbitrary custom photon energies using NIST XCOM photon cross-section data and Phy-X/PSD mathematical formulations.

## System Architecture
- `physics_engine.py`: Pure numerical physics module (`Z = 1–92`, `mol%`/`wt%` molar mass conversion, NIST XCOM attenuation lookup, logarithmic $Z_{\text{eq}}$ interpolation, custom energy parser, and 12 shielding parameters).
- `app.py`: Streamlit user interface with Phy-X photon energy range selector, interactive SVG zoom plots, data editor, input validation, and JPEG/CSV/TXT export.
- `test_physics_engine.py`: Automated `pytest` verification suite benchmarked against NIST XCOM data.

## Quick Start
```bash
pip install -r requirements.txt
pytest
streamlit run app.py
