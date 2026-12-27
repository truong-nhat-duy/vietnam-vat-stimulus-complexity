# Who Benefits from Fiscal Stimulus in Emerging Markets?
### Heterogeneous Effects of Vietnam's Post-COVID VAT Cut Across Economic Complexity and Listed-to-Formal Firm Regimes

[![Target Journal](https://img.shields.io/badge/Manuscript-Economic_Modelling_Style-005A9C?style=flat)]()
[![Econometrics](https://img.shields.io/badge/Econometrics-PyFixest_(TWFE_DiD_%7C_DDD_%7C_Event_Study)-2E8B57?style=flat)]()
[![Causal ML](https://img.shields.io/badge/Causal_ML-EconML_CausalForestDML_%7C_TreeSHAP-008080?style=flat)]()
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat&logo=python&logoColor=white)]()
[![Reproducibility](https://img.shields.io/badge/Reproducibility-Automated_LaTeX_Pipeline-B22222?style=flat)]()
[![License](https://img.shields.io/badge/License-MIT_%2F_CC--BY_4.0-green.svg)](LICENSE)

Official replication repository and LaTeX manuscript pipeline for the empirical study evaluating **Vietnam's temporary two-percentage-point Value-Added Tax (VAT) reduction (from 10% to 8%, 2022–2025)** enacted under National Assembly Resolution No. 43/2022/QH15 and Government Decree No. 15/2022/ND-CP.

---

## 1. Research Overview & Identification Design

Emerging-market governments increasingly deploy temporary indirect tax cuts to stimulate post-crisis recovery, yet average treatment effects often conceal sharp cross-firm disparities in tax pass-through, working-capital relief, and pricing power. This study exploits two institutional features of Vietnam's 2022–2025 VAT reduction as a quasi-natural experiment:

1. **Statutory Sectoral Carve-Outs (`Decree No. 15/2022/ND-CP`):**
   - **Treated Non-Financial Sectors (`8% VAT`):** Consumer goods, food and beverage processing, textiles and apparel, general manufacturing, construction, wholesale and retail trade, logistics, and hospitality services.
   - **Control Non-Financial Sectors (`10% VAT`):** Telecommunications, information technology, real estate activities, basic and fabricated metals, mining (excluding coal), refined petroleum, chemicals, and excise-taxed goods.
   - **Strict Financial-Regime Exclusion:** All **85 listed financial institutions** (including 29 banks and licensed credit institutions verified via non-zero Net Interest Margins, plus 56 securities brokerages, insurance underwriters, and fund managers) are deterministically separated from the **1,420 non-financial corporate sample** to prevent capital-structure distortion.
2. **Time-Varying Statutory Dosage ($D_t \in [0, 1]$):**
   - Captures initial rollout in Feb–Dec 2022 ($D_{2022} = 11/12$), the **statutory six-month suspension during Jan–Jun 2023** ($D_{2023} = 6/12$), full-year extension in 2024 ($D_{2024} = 12/12$), and H1 2025 continuation ($D_{2025} = 6/12$), yielding a non-monotonic identification signature against secular post-COVID recovery trends.

### Two-Stage Empirical Framework
- **Stage 1 — Panel Econometrics (`PyFixest`):** Two-Way Fixed-Effects Difference-in-Differences (**TWFE DiD**), statutory dosage regressions, dynamic event studies normalized to $\tau = 2021$, pre-trend placebos, and Triple-Difference (**DDD**) specifications interacting VAT eligibility with pre-pandemic **Harvard Atlas Product Complexity ($\text{PCI}_{s,2019}$)**, with standard errors clustered at the `VSIC` 2-digit sector level (`CRV1`).
- **Stage 2 — Explainable Causal Machine Learning (`EconML` & `TreeSHAP`):** Five-fold cross-fitted **Causal Forests (`CausalForestDML`)** with honest tree splitting estimated on within-firm long differences ($\Delta Y_i = \bar{Y}_{i,\text{post}} - \bar{Y}_{i,\text{pre}}$), conditioned strictly on pre-policy (`2019–2021`) balance-sheet and complexity covariates to eliminate target leakage, decomposed via **TreeSHAP**.
- **Cross-Layer External Validity:** Benchmarks listed corporate profitability (`VietFin`) against formal-economy sector aggregates from the **GSO Vietnam Enterprise Survey (`VES`)** and macroeconomic series from **World Bank WDI**.

---

## 2. Four-Layer Data Architecture

| Layer | Data Source | Granularity | Coverage | Key Variables & Role |
| :--- | :--- | :--- | :---: | :--- |
| **Layer 1** | Audited VAS Corporate Disclosures & Daily Returns (`VietFin Gold`) | `1,505` listed firms (`1,420` non-financial) & `1.90M` daily prices | `2018–2025` | Winsorized (`1%–99%`) `ROE`, `ROA`, gross/EBIT/net margins, `D/E`, current ratio, asset turnover, and annualized Sharpe ratio ($R_f = 3\%$). |
| **Layer 2** | General Statistics Office Vietnam Enterprise Survey (`GSO VES`) | Formal sector (`VSIC 2-digit` $\times$ year) | `2018–2024` | Enterprise counts, labor productivity, and industry-wide net margins/ROA to measure the listed-vs-formal absorption gap. |
| **Layer 3** | Harvard Growth Lab Atlas of Economic Complexity | Product-year (`HS`) mapped to `VSIC 2018` | `2018–2024` | Export-weighted Product Complexity Index ($\text{PCI}_{s,2019}$), $\text{ECI}$, and $\text{RCA}$ via UNSD correspondence weights. |
| **Layer 4** | World Bank World Development Indicators (`WDI`) | National macro-year | `2018–2025` | Real GDP growth, CPI inflation, real lending interest rates, private credit (`% GDP`), and net FDI inflows. |

---

## 3. Repository Structure

```text
vietnam-vat-stimulus-complexity/
├── README.md                        # Replication guide and project documentation
├── LICENSE                          # MIT (code) & CC-BY 4.0 (manuscript)
├── pyproject.toml                   # Python 3.11+ package & dependency specification
├── Makefile                         # One-command replication workflow
├── data/
│   ├── raw/                         # Place vietfin_gold.duckdb here (excluded from Git)
│   ├── external/                    # Harmonized crosswalk & external benchmark tables
│   │   └── templates/               # Auto-generated CSV templates (--init-templates)
│   └── processed/                   # Clean non-financial firm-year panel (.parquet)
├── src/
│   ├── 01_build_cross_dataset_ml.py # Financial regime filter, PyFixest DiD/DDD & EconML/SHAP
│   ├── 02_populate_latex_paper.py   # Automated LaTeX table & abstract numerical population
│   └── 03_generate_figures.py       # Publication-ready figures (Event Study, CATE, SHAP)
├── outputs/
│   └── vietfin_cross_ml.json        # Structured econometric & causal ML results bundle
└── paper/
    ├── main.tex                     # Complete LaTeX manuscript (Sections 1–5 + embedded .bib)
    └── tables/                      # Standalone LaTeX table fragments (tab1_*.tex – tab7_*.tex)
```

---

## 4. Environment Setup & One-Command Replication

### Prerequisites
- **Python:** `3.11` or higher
- **LaTeX Distribution (Optional):** TeX Live or MiKTeX (`latexmk` or `pdflatex` + `bibtex`) for compiling `paper/main.tex` into PDF.

### Step 1: Install Dependencies

```bash
git clone [https://github.com/truong-nhat-duy/vietnam-vat-stimulus-complexity.git](https://github.com/truong-nhat-duy/vietnam-vat-stimulus-complexity.git)
cd vietnam-vat-stimulus-complexity

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -e .
```

### Step 2: Prepare Input Data
1. Place the Gold corporate lakehouse database at `data/raw/vietfin_gold.duckdb` (or pass `--db /path/to/vietfin_gold.duckdb`).
2. Generate standardized CSV templates for the external cross-dataset inputs:
   ```bash
   python src/01_build_cross_dataset_ml.py --db data/raw/vietfin_gold.duckdb --init-templates
   ```
3. Populate `data/external/` with the four harmonized tables:
   - `data/external/sector_crosswalk.csv` (`ticker`, `vsic2`, `sector_name`, `treated_vat8`)
   - `data/external/ves_sector.csv` (`vsic2`, `year`, `ves_firms_count`, `ves_net_margin_pct`, `ves_roa_pct`, ...)
   - `data/external/harvard_pci.csv` (`vsic2`, `year`, `pci_weighted`, `eci_vietnam`, `rca_sector`, `export_value_usd`)
   - `data/external/worldbank_wdi.csv` (`year`, `gdp_growth_pct`, `cpi_inflation_pct`, `real_interest_rate_pct`, ...)

### Step 3: Run Estimation & Auto-Populate LaTeX Manuscript

Using `Makefile`:
```bash
make all
```

Or step-by-step via Python CLI:
```bash
# 1. Estimate Stage 1 (PyFixest DiD/DDD) and Stage 2 (EconML CausalForestDML + TreeSHAP)
python src/01_build_cross_dataset_ml.py \
  --db data/raw/vietfin_gold.duckdb \
  --out outputs/vietfin_cross_ml.json

# 2. Populate all tables and narrative placeholders in paper/main.tex
python src/02_populate_latex_paper.py \
  --json outputs/vietfin_cross_ml.json \
  --parquet data/processed/vietfin_nonfin_panel.parquet \
  --tex paper/main.tex \
  --tables-dir paper/tables

# 3. Compile publication PDF
cd paper && latexmk -pdf main.tex
```

---

## 5. Data Availability & Confidentiality Statement

- **Listed Corporate Disclosures & Market Prices:** Derived from public filings on HOSE, HNX, and UPCoM (`2018–2025`). The cleaned non-financial panel (`data/processed/vietfin_nonfin_panel.parquet`) is generated deterministically by `src/01_build_cross_dataset_ml.py`.
- **GSO Vietnam Enterprise Survey (`VES`):** Protected under Vietnam's Statistics Law; only aggregated, non-disclosive `VSIC` 2-digit industry-year moments (`data/external/ves_sector.csv`) are used and distributed in replication artifacts.
- **Trade Complexity & Macro Series:** Constructed from public releases of the Harvard Growth Lab Atlas of Economic Complexity (`HS92`/`HS12`) and the World Bank World Development Indicators (`WDI`).

---

## 6. Citation

If you use this codebase, crosswalk design, or empirical framework in your research, please cite:

```bibtex
@unpublished{truong2026vatstimulus,
  author = {Truong, Nhat Duy},
  title  = {Who Benefits from Fiscal Stimulus in Emerging Markets? Heterogeneous Effects of Vietnam's Post-COVID VAT Cut Across Economic Complexity and Listed-to-Formal Firm Regimes},
  year   = {2026},
  note   = {Working Paper and Replication Package}
}
```

---

## 7. License

- **Code & Replication Scripts (`src/`, `Makefile`):** Released under the [MIT License](LICENSE).
- **Manuscript & Empirical Tables (`paper/`):** Released under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
