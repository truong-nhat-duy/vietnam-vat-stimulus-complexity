PYTHON ?= python
DB ?= data/raw/vietfin_gold.duckdb
JSON_OUT ?= outputs/vietfin_cross_ml.json
PARQUET_OUT ?= data/processed/vietfin_nonfin_panel.parquet
TEX_MAIN ?= paper/main.tex
TABLES_DIR ?= paper/tables
FIGURES_DIR ?= paper/figures

.PHONY: all templates estimate figures paper pdf clean

all: estimate figures paper pdf

templates:
	$(PYTHON) src/01_build_cross_dataset_ml.py --db $(DB) --init-templates

estimate:
	$(PYTHON) src/01_build_cross_dataset_ml.py --db $(DB) --out $(JSON_OUT)

figures:
	$(PYTHON) src/03_generate_figures.py --json $(JSON_OUT) --out-dir $(FIGURES_DIR)

paper:
	$(PYTHON) src/02_populate_latex_paper.py --json $(JSON_OUT) --parquet $(PARQUET_OUT) --tex $(TEX_MAIN) --tables-dir $(TABLES_DIR)

pdf:
	cd paper && latexmk -pdf -interaction=nonstopmode main.tex

clean:
	rm -f paper/*.aux paper/*.bbl paper/*.blg paper/*.log paper/*.out paper/*.fls paper/*.fdb_latexmk
