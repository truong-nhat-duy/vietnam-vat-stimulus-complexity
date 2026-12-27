"""03_generate_figures.py — Publication-Ready Figures for Economic Modelling.

Reads outputs/vietfin_cross_ml.json and exports 300-DPI vector PDF and PNG figures
into paper/figures/:
  - fig1_event_study.pdf / .png      : Dynamic Event Study (2018-2025, ref=2021)
  - fig2_cate_quartiles.pdf / .png   : CausalForestDML CATE Quartile Profiles (Q1-Q4)
  - fig3_treeshap_drivers.pdf / .png : Global TreeSHAP Feature Importance (Net Margin)

Usage:
  python src/03_generate_figures.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_JSON = os.path.join(ROOT, "outputs", "vietfin_cross_ml.json")
DEFAULT_FIG_DIR = os.path.join(ROOT, "paper", "figures")

FEATURE_LABELS = {
    "pre_roe_pct": "Pre-Policy ROE (%)",
    "pre_roa_pct": "Pre-Policy ROA (%)",
    "pre_gross_margin_pct": "Pre-Policy Gross Margin (%)",
    "pre_debt_to_equity": "Pre-Policy Debt-to-Equity (x)",
    "pre_asset_turnover": "Pre-Policy Asset Turnover (x)",
    "pre_current_ratio": "Pre-Policy Current Ratio (x)",
    "pre_ln_market_cap": "Pre-Policy Size (ln Market Cap)",
    "pre_pci_2019": "Harvard Atlas PCI (2019)",
    "pre_ves_productivity_gap": "Pre-Policy VES ROA Gap (pp)",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save_dual(fig: plt.Figure, out_dir: str, stem: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(os.path.join(out_dir, f"{stem}.pdf"), bbox_inches="tight", dpi=300)
    fig.savefig(os.path.join(out_dir, f"{stem}.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_event_study(data: dict, out_dir: str) -> None:
    es_all = (data.get("pyfixest_did") or {}).get("event_studies") or {}
    panels = [
        ("net_margin_pct", "(a) Net Profit Margin (pp)"),
        ("roe_pct", "(b) Return on Equity — ROE (pp)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), sharex=True)

    for ax, (key, title) in zip(axes, panels):
        series = (es_all.get(key) or {}).get("series") or []
        if not series:
            ax.text(0.5, 0.5, "Awaiting verified event-study estimates", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title)
            continue

        years = [int(p["year"]) for p in series]
        est = np.array([float(p["estimate"]) for p in series])
        ci_lo = np.array([float(p["ci_low"]) for p in series])
        ci_hi = np.array([float(p["ci_high"]) for p in series])

        ax.axvspan(2021.5, 2025.4, color="#E8F1FA", alpha=0.65, label="8% VAT Window (2022–2025)")
        ax.axvspan(2022.65, 2023.35, color="#FDECEC", alpha=0.85, label="H1 2023 Statutory Pause (D=0.5)")
        ax.axhline(0.0, color="#333333", linestyle="--", linewidth=0.9)
        ax.axvline(2021.5, color="#1F4E79", linestyle=":", linewidth=1.1)

        ax.errorbar(
            years, est,
            yerr=[est - ci_lo, ci_hi - est],
            fmt="o-", color="#1F4E79", ecolor="#5B9BD5",
            elinewidth=1.4, capsize=3.5, markersize=5.5, linewidth=1.6,
            label="Point Estimate & 95% CI (Ref = 2021)",
        )
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Fiscal Year")
        ax.set_ylabel("Treatment Effect Relative to 2021 (pp)")
        ax.set_xticks(years)
        ax.grid(axis="y", linestyle=":", alpha=0.5)

    axes[0].legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9)
    fig.tight_layout()
    save_dual(fig, out_dir, "fig1_event_study")


def plot_cate_quartiles(data: dict, out_dir: str) -> None:
    nm = ((data.get("econml_causal_forest") or {}).get("outcomes") or {}).get("net_margin_pct") or {}
    quartiles = nm.get("quartiles") or []
    fig, ax = plt.subplots(figsize=(7.2, 4.3))

    if not quartiles:
        ax.text(0.5, 0.5, "Awaiting verified CausalForestDML quartile profiles", ha="center", va="center", transform=ax.transAxes)
        save_dual(fig, out_dir, "fig2_cate_quartiles")
        return

    labels = [q["quartile"] for q in quartiles]
    means = [float(q["mean_cate"]) for q in quartiles]
    medians = [float(q["median_cate"]) for q in quartiles]
    ate = float(nm.get("ate", 0.0))

    x = np.arange(len(labels))
    width = 0.36
    bars1 = ax.bar(x - width / 2, means, width, label="Mean CATE (pp)", color="#1F4E79")
    bars2 = ax.bar(x + width / 2, medians, width, label="Median CATE (pp)", color="#6BAED6")

    ax.axhline(ate, color="#C00000", linestyle="--", linewidth=1.2, label=f"Overall ATE ({ate:+.2f} pp)")
    ax.axhline(0.0, color="#333333", linewidth=0.8)

    for b in list(bars1) + list(bars2):
        h = b.get_height()
        ax.annotate(
            f"{h:+.2f}",
            xy=(b.get_x() + b.get_width() / 2, h),
            xytext=(0, 3 if h >= 0 else -11),
            textcoords="offset points",
            ha="center", va="bottom" if h >= 0 else "top", fontsize=8,
        )

    ax.set_title("Conditional Average Treatment Effect (CATE) Across Predicted Quartiles", fontweight="bold")
    ax.set_ylabel("Predicted Net Profit Margin Gain (pp)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(frameon=True, facecolor="white")
    fig.tight_layout()
    save_dual(fig, out_dir, "fig2_cate_quartiles")


def plot_treeshap(data: dict, out_dir: str) -> None:
    nm = ((data.get("econml_causal_forest") or {}).get("outcomes") or {}).get("net_margin_pct") or {}
    shap_imp = nm.get("shap_global_importance") or {}
    fig, ax = plt.subplots(figsize=(7.6, 4.3))

    if not shap_imp:
        ax.text(0.5, 0.5, "Awaiting verified TreeSHAP feature attributions", ha="center", va="center", transform=ax.transAxes)
        save_dual(fig, out_dir, "fig3_treeshap_drivers")
        return

    items = list(shap_imp.items())[:8][::-1]
    names = [FEATURE_LABELS.get(k, k) for k, _ in items]
    vals = [float(v) for _, v in items]

    bars = ax.barh(names, vals, color="#2E75B6", height=0.6)
    for b in bars:
        w = b.get_width()
        ax.annotate(
            f"{w:.3f}",
            xy=(w, b.get_y() + b.get_height() / 2),
            xytext=(4, 0),
            textcoords="offset points",
            ha="left", va="center", fontsize=8.5,
        )

    ax.set_title("Pre-Policy Drivers of VAT Stimulus Heterogeneity (TreeSHAP)", fontweight="bold")
    ax.set_xlabel("Mean |SHAP Value| Attribution on Net Profit Margin CATE (pp)")
    ax.set_xlim(0, max(vals) * 1.18 if vals else 1.0)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    fig.tight_layout()
    save_dual(fig, out_dir, "fig3_treeshap_drivers")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate publication figures from vietfin_cross_ml.json.")
    parser.add_argument("--json", default=DEFAULT_JSON)
    parser.add_argument("--out-dir", default=DEFAULT_FIG_DIR)
    args = parser.parse_args()

    if not os.path.exists(args.json):
        raise FileNotFoundError(f"JSON results file not found: {args.json}")

    with open(args.json, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    plot_event_study(data, args.out_dir)
    plot_cate_quartiles(data, args.out_dir)
    plot_treeshap(data, args.out_dir)
    print(f"Exported 3 publication figures (PDF + PNG 300 DPI) to: {args.out_dir}")


if __name__ == "__main__":
    main()
