# vietnam-vat-stimulus-complexity

[![Working Paper PDF](https://img.shields.io/badge/Working%20Paper-PDF-b31b1b?logo=adobeacrobatreader&logoColor=white)](https://truong-nhat-duy.github.io/vietfin-analytics/paper/Truong_2026_Vietnam_VAT_Stimulus_Complexity.pdf)
[![Interactive Portal](https://img.shields.io/badge/Interactive%20Portal-VietFin%20Analytics-0f766e?logo=duckdb&logoColor=white)](https://truong-nhat-duy.github.io/vietfin-analytics/)
[![GitHub Repository](https://img.shields.io/badge/GitHub-Replication%20Package-181717?logo=github)](https://github.com/truong-nhat-duy/vietnam-vat-stimulus-complexity)
[![License: MIT / CC BY 4.0](https://img.shields.io/badge/License-MIT%20%2F%20CC%20BY%204.0-blue.svg)](LICENSE)

Replication package and manuscript for:

> *Who Benefits from Fiscal Stimulus in Emerging Markets? Heterogeneous Effects of Vietnam's Post-COVID VAT Cut Across Economic Complexity and Listed-to-Formal Firm Regimes*

Evaluation of the conditional average treatment effects (CATE) of Vietnam's
temporary two-percentage-point VAT reduction (10% -> 8%) on the financial
performance and risk-adjusted returns of listed non-financial corporations,
2018-2025.

### Quick Access Links
- **Working Paper (Compiled PDF — Direct View/Download):** [`Truong_2026_Vietnam_VAT_Stimulus_Complexity.pdf`](https://truong-nhat-duy.github.io/vietfin-analytics/paper/Truong_2026_Vietnam_VAT_Stimulus_Complexity.pdf) *(mirror in repo: [`paper/main.pdf`](paper/main.pdf))*
- **Interactive Companion Explorer (DuckDB-Wasm):** [`https://truong-nhat-duy.github.io/vietfin-analytics/`](https://truong-nhat-duy.github.io/vietfin-analytics/)
- **Verified Econometric & Causal ML Estimates (JSON):** [`outputs/vietfin_cross_ml.json`](outputs/vietfin_cross_ml.json) *(hosted mirror: [`vietfin_cross_ml.json`](https://truong-nhat-duy.github.io/vietfin-analytics/data/vietfin_cross_ml.json))*
- **Source Code & LaTeX Manuscript Repository:** [`https://github.com/truong-nhat-duy/vietnam-vat-stimulus-complexity`](https://github.com/truong-nhat-duy/vietnam-vat-stimulus-complexity)

---

## 1. Research Overview & Identification Design

The National Assembly Resolution No. 43/2022/QH15 and Government Decree
No. 15/2022/ND-CP cut the standard VAT rate from 10% to 8% effective 1 February
2022. The reform is neither universal nor continuous:

1. **Sectoral exclusion rule.** Two groups remain at the 10% rate: (i) financial
   intermediaries (banks, consumer-finance, securities, insurance) and (ii) a
   set of statutory carve-outs (mining, refined petroleum/chemicals, basic and
   fabricated metals, ICT/telecoms, real estate). The first group is dropped
   entirely from the estimation sample; the second forms the non-financial
   control group.
2. **Time-varying statutory dosage** `D_t in {0, 11/12, 6/12, 12/12, 6/12}` for
   2018-2021, 2022, H1-H2 2023, 2024, and 2025, respectively, with a statutory
   six-month suspension in January-June 2023.

Identification rests on sector-level eligibility (a quasi-DiD / event-study
design with `Treated_s x Post_t` and year fixed effects) and, in Stage 2, on
cross-sectional CATE variation across pre-policy balance-sheet profiles.

**Sample sizes actually computed by the pipeline (not assumptions):**

| Quantity | Value | Source |
|---|---|---|
| Listed universe in `vietfin_gold.duckdb` (`company_master`) | 1,505 tickers | `data/raw/vietfin_gold.duckdb` |
| Financial intermediaries excluded (name regex or `ABS(net_interest_margin) > 0`) | 81 | `meta.panel_stats.excluded_financial_tickers` |
| Non-financial firms (full coverage 2018-2025) | 1,424 | `meta.panel_stats.non_financial_tickers` |
| Non-financial firm-years | 10,765 | `meta.panel_stats.non_financial_firm_years` |
| Firms with a statutory VSIC 2-digit crosswalk | 1,396 | `meta.panel_stats.matched_crosswalk_tickers` |
| Matched firm-years | 10,576 | `meta.panel_stats.matched_firm_years` |
| Treated / control firms (crosswalk) | 762 / 634 | `meta.panel_stats` |
| Firms in PyFixest baseline (non-missing lagged controls) | 1,378 / 9,048 obs | `pyfixest_did.baseline_did` |
| Firms in CausalForestDML (balanced pre/post) | 1,331 | `econml_causal_forest.outcomes[*].n_firms` |

The 85 financial-intermediary figure quoted in the manuscript draft reflects an
earlier data snapshot; the verified snapshot produced 81. All tables are
generated dynamically from [`outputs/vietfin_cross_ml.json`](outputs/vietfin_cross_ml.json)
and `data/processed/vietfin_nonfin_panel.parquet` rather than hard-coded counts.

## 2. Four-Layer Data Architecture

| Layer | Dataset / Source | Observation unit | Coverage | Role |
|---|---|---|---|---|
| 1 | VietFin Gold Lakehouse (`data/raw/vietfin_gold.duckdb`) | Listed firm-year (`RATIO_YEAR`) and daily prices | 2018-2025 | VAS ratios, leverage, liquidity, efficiency, Sharpe (`R_f = 3%`) |
| 2 | GSO Vietnam Enterprise Survey (VES) aggregates ([`ves_sector.csv`](data/external/ves_sector.csv)) | Industry-year (VSIC 2-digit) | 2018-2024 | Listed-vs-formal benchmark |
| 3 | Harvard Growth Lab Atlas ([`harvard_pci.csv`](data/external/harvard_pci.csv)) | Export product-year (HS) mapped to VSIC | 2018-2024 | PCI / ECI / RCA, anchored at 2019 |
| 4 | World Bank WDI ([`worldbank_wdi_template.csv`](data/external/templates/worldbank_wdi_template.csv)) | Country-year (Vietnam) | 2018-2025 | Macro sensitivity checks |

Layer-1 hygiene is deterministic: `ratio_type = 'RATIO_YEAR'` only (quarter = 5),
duplicates on `(ticker, year)` dropped keeping the last record, financial
intermediaries removed by a two-rule filter, and all continuous ratios winsorized
at the 1st/99th percentiles.

## 3. Repository Structure

```text
vietnam-vat-stimulus-complexity/
├── README.md
├── LICENSE
├── CITATION.cff
├── .gitignore
├── pyproject.toml
├── Makefile
├── .github/workflows/ci.yml
├── data/
│   ├── raw/                  # vietfin_gold.duckdb (git-ignored)
│   ├── external/             # sector_crosswalk.csv, ves_sector.csv, harvard_pci.csv
│   │   └── templates/
│   └── processed/            # vietfin_nonfin_panel.parquet (git-ignored)
├── outputs/
│   └── vietfin_cross_ml.json # Verified PyFixest, EconML & TreeSHAP results
├── paper/
│   ├── main.tex              # Economic Modelling manuscript source
│   ├── main.pdf              # Compiled manuscript PDF
│   ├── references.bib        # BibTeX bibliography
│   ├── tables/               # tab1_policy_timeline.tex ... tab9_robustness.tex
│   └── figures/              # fig1..fig3 (300-DPI vector PDF & PNG)
└── src/
    ├── 00_build_sector_crosswalk.py
    ├── 01_build_cross_dataset_ml.py
    ├── 02_populate_latex_paper.py
    └── 03_generate_figures.py
