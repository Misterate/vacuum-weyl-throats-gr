# Apparent Dark Matter Halos from Matched-Asymptotic ADM Vacuum Weyl Throats in $T_{\mu\nu}^{\mathrm{DM}} \equiv 0$ General Relativity

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25466281.svg)](https://doi.org/10.5281/zenodo.25466281)
[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![Manuscript License: CC BY 4.0](https://img.shields.io/badge/Manuscript%20License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

**Author:** Kyle Torres (ORCID: `0009-0004-9076-5353`, `Kyle.bernard@outlook.com`)

## Repository Contents
- `Paper2_Vacuum_Weyl_Throats_Standalone.pdf` — Compiled standalone manuscript (9 pages).
- `Paper2_Vacuum_Weyl_Throats_Standalone.tex` — Self-contained LaTeX source (`natbib`, `amsmath`, `graphicx`, `booktabs`, `hyperref`).
- `paper2_figures/fig1_matched_asymptotics.pdf` through `fig5_bullet_cluster.pdf` — Publication-ready vector PDF figures.
- `paper2_sparc_and_figures.py` — 100% standalone Python script (zero local module dependencies) that performs live Nelder--Mead optimization of all $N = 121$ SPARC galaxies at shared $\omega_{\mathrm{throat}} = 0.11476$ ($\omega_{m,\mathrm{eff}} = 0.13713$, plus the 28-galaxy stratified benchmark and secondary $\omega_{m,\mathrm{eff}} = 0.14210$ sensitivity check), live 1D radial numerical quadrature (`scipy.integrate.quad`) verifying Theorems 1 and 2 to $< 10^{-15}$ for Fig. 1, analytical LTB + Roche curve evaluation for Fig. 3, and closed-form rendering of the four-pillar hardware bounds (Fig. 2) and Bullet Cluster convergence/X-ray profiles (Fig. 5), exporting `paper2_sparc_metrics.json`.
- `paper2_sparc_metrics.json` — Exact archived metrics from the pure-GR analytical LTB + Roche ($f_{\mathrm{sub}} = 0.068$) run.

## Requirements
- Python 3.9+ (`pip install -r requirements.txt`: `numpy>=1.24`, `scipy>=1.10`, `matplotlib>=3.7`)

## Public SPARC Data Setup
Download the two unmodified public machine-readable tables from the official Case Western SPARC archive (`http://astroweb.cwru.edu/SPARC/`, Lelli, McGaugh & Schombert 2016, AJ 152, 157):
1. `SPARC_Lelli2016c.mrt`
2. `MassModels_Lelli2016c.mrt`

Place both `.mrt` files inside `./data_cache/` (or `./SPARC/`, `./Rotmod_LTG/`, `./data/`, or directly alongside `paper2_sparc_and_figures.py`).

## Regenerating Metrics & All 5 Figures
```bash
python paper2_sparc_and_figures.py
```

This deterministically reproduces `paper2_sparc_metrics.json` (`N = 121` quality-cut SPARC median $\chi^2/\nu = 0.914$ at $\omega_{m,\mathrm{eff}} = 0.13713$, mean $2.137$, vs. NFW $1.297$; secondary Planck $\omega_{m,\mathrm{eff}} = 0.14210$ sensitivity median $0.913$; 28-galaxy stratified median $1.453$, gas-rich dwarfs $0.967$) and regenerates all 5 PDFs in `paper2_figures/`.

## Licensing
- **Code (`*.py`, `*.json`):** MIT License (see [LICENSE](LICENSE)).
- **Manuscript & Figures (`*.tex`, `*.pdf`):** Creative Commons Attribution 4.0 International (CC-BY-4.0).
