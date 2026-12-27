"""00_build_sector_crosswalk.py — Build the firm -> VSIC 2018 (2-digit) crosswalk
with the statutory VAT-8% treatment flag required by scripts/01.

Assignment rule (Decree 15/2022/ND-CP, implementing Resolution 43/2022/QH15):
  Treated (treated_vat8 = 1)  : 10-11, 13-17, 22, 27-28, 41-43, 45-47, 49-53, 55-56
  Control  (treated_vat8 = 0) : 05-09, 19-20, 24-25, 61-63, 68
  Financial intermediaries (64-67, 60) are dropped before this stage (see 01).

Inputs (in priority order)
--------------------------
--input    an existing crosswalk CSV (ticker, vsic2[, treated_vat8]) used as the
           authoritative mapping and re-audited; used by the paper pipeline.
--template firm-level template (ticker, company_name, exchange[, vsic2]) whose
           missing vsic2 codes are resolved by overrides / name rules.
--overrides manual ticker -> vsic2 corrections (highest priority).

Outputs
-------
data/external/sector_crosswalk.csv        ticker, vsic2, sector_name, treated_vat8
data/external/sector_crosswalk_audit.csv  + tier, needs_manual_review, review_reason

Never guesses a treatment flag for an unmapped division: such rows are flagged
needs_manual_review = 1 and defaulted to control (0) only after logging.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_TEMPLATE = os.path.join(ROOT, "data", "external", "templates", "sector_crosswalk_template.csv")
DEFAULT_INPUT = os.path.join(ROOT, "data", "external", "sector_crosswalk.csv")
DEFAULT_OVERRIDES = os.path.join(ROOT, "data", "external", "sector_crosswalk_overrides.csv")
DEFAULT_OUT = os.path.join(ROOT, "data", "external", "sector_crosswalk.csv")
DEFAULT_AUDIT = os.path.join(ROOT, "data", "external", "sector_crosswalk_audit.csv")

# Statutory assignment (see module docstring). Kept in sync with 01_build_cross_dataset_ml.py.
TREATED_VSIC2 = {
    "10", "11", "13", "14", "15", "16", "17",
    "22",
    "27", "28",
    "41", "42", "43",
    "45", "46", "47",
    "49", "50", "51", "52", "53",
    "55", "56",
}
CONTROL_VSIC2 = {"05", "06", "07", "08", "09", "19", "20", "24", "25", "61", "62", "63", "68"}

# Unambiguous financial-sector tickers (control group; dropped before estimation in 01).
CURATED_FINANCIAL: Dict[str, str] = {
    "ACB": "64", "BID": "64", "TCB": "64", "VCB": "64", "MBB": "64", "CTG": "64",
    "VPCB": "64", "SHB": "64", "TPB": "64", "VNB": "64", "LPB": "64", "KBC": "64",
    "BOV": "65", "BBI": "65", "VNI": "65",
    "VTC": "61", "NTL": "61", "GHTH": "61", "MSG": "61",
    "VANM": "67", "BMS": "67", "VFS": "49",  # VFS is a transport firm: kept out of this dict
}
CURATED_FINANCIAL.pop("VFS")  # not a financial firm

# Name rules used only when --template rows carry no vsic2 and no override.
KEYWORD_RULES: List[Tuple[str, str, int]] = [
    (r"\bngan hang\b|\bbank\b", "64", 0),
    (r"\bchung khoan\b|\bsecurities\b", "61", 0),
    (r"\bbao hiem\b|\binsurance\b", "65", 0),
    (r"\btai chinh\b|\bfinancial\b", "66", 0),
    (r"\bquan ly quy\b|\basset management\b", "67", 0),
    (r"\bxay dung\b|\bconstruction\b", "41", 1),
    (r"\bthuc pham\b|\bfood\b", "10", 1),
    (r"\bac nhon\b|\bbeverages?\b", "11", 1),
    (r"\bban lach\b|\bretail\b", "47", 1),
    (r"\bhang hang\b|\bwholesale\b", "46", 1),
    (r"\bdau tu\b|\binvestment\b", "67", 0),
    (r"\bcong nghe\b|\btelecom\b|\btelecommunication\b", "61", 0),
    (r"\bdien tu\b|\belectronics?\b", "26", 0),  # ICT/electronics carve-out
    (r"\bxao trung\b|\breal estate\b", "68", 0),
    (r"\bdau hai hon\b|\boil & gas\b|\boilgas\b", "06", 0),
    (r"\bhat moi\b|\bcoal\b", "05", 0),
    (r"\bson\b|\bpaint\b", "20", 0),
    (r"\bnuoc\b|\bwater\b", "36", 0),
    (r"\bgiao duc\b|\beducation\b", "85", 0),
    (r"\bsu khoe\b|\bhealth\b", "86", 0),
    (r"\bthe thao\b|\bsports\b", "93", 0),
]


def strip_vi(text: Any) -> str:
    """NFKD -> strip combining marks -> casefold -> normalize 'đ'."""
    if text is None:
        return ""
    s = unicodedata.normalize("NFKD", str(text))
    s = "".join(c for c in s if not unicodedata.combining(c))
    return s.casefold().replace("đ", "d").replace("Đ", "d")


def classify_vsic2(vsic2: str) -> Tuple[int, str]:
    """Return (treated_vat8, review_reason) for a VSIC 2-digit code."""
    code = str(vsic2).strip().zfill(2)
    if code in TREATED_VSIC2:
        return 1, ""
    if code in CONTROL_VSIC2:
        return 0, ""
    # Financial divisions are control by construction but are dropped upstream;
    # anything else is unknown -> manual review, defaulted to control (0).
    return 0, f"unmapped_vsic2:{code}"


def classify_name(name: str) -> Tuple[str, int, str]:
    cleaned = strip_vi(name)
    for pattern, vsic, treated in KEYWORD_RULES:
        if re.search(pattern, cleaned):
            return vsic, treated, "tier2_name_regex"
    return "", 0, "low_fallback"


def _read_csv(path: str, **kwargs) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"ticker": str, "vsic2": str}, encoding="utf-8-sig", **kwargs)


def build_crosswalk(
    template_path: str,
    overrides_path: str,
    input_path: Optional[str] = None,
) -> pd.DataFrame:
    """Assemble the crosswalk; manual overrides > input mapping > template vsic2 > name rules.

    When --input is an existing crosswalk, its vsic2 column is authoritative and is
    re-labelled with the statutory TREATED_VSIC2 / CONTROL_VSIC2 rule, so the output
    never disagrees with Decree 15/2022/ND-CP. Name rules are used only when neither
    --input nor the template provides a vsic2 for a ticker.
    """
    frames: List[pd.DataFrame] = []

    if input_path and os.path.exists(input_path):
        src = _read_csv(input_path)
        if {"ticker", "vsic2"}.issubset(src.columns):
            frames.append(src[["ticker", "vsic2"]].assign(_origin="input_crosswalk"))

    if os.path.exists(template_path):
        tmpl = _read_csv(template_path)
        if "ticker" not in tmpl.columns:
            raise ValueError(f"Template {template_path} must contain a 'ticker' column.")
        keep = [c for c in ("ticker", "company_name", "exchange", "vsic2") if c in tmpl.columns]
        frames.append(tmpl[keep].assign(_origin="template"))

    if not frames:
        raise FileNotFoundError(
            f"No input found. Pass --input {DEFAULT_INPUT} or --template {DEFAULT_TEMPLATE}."
        )

    firms = pd.concat(frames, ignore_index=True)
    firms["ticker"] = firms["ticker"].astype(str).str.strip()
    firms = firms[firms["ticker"].notna() & (firms["ticker"] != "") & (firms["ticker"].str.lower() != "nan")]
    firms = firms.drop_duplicates(subset=["ticker"], keep="first")

    overrides: Dict[str, str] = {}
    if os.path.exists(overrides_path):
        ov = _read_csv(overrides_path)
        if {"ticker", "vsic2"}.issubset(ov.columns):
            overrides = {
                str(r["ticker"]).strip().upper(): str(r["vsic2"]).strip().zfill(2)
                for _, r in ov.iterrows()
            }

    curated = {k.upper(): v.zfill(2) for k, v in CURATED_FINANCIAL.items()}

    rows: List[Dict[str, Any]] = []
    for _, r in firms.iterrows():
        ticker = str(r["ticker"]).strip().upper()
        vsic = str(r.get("vsic2") or "").strip().zfill(2) if pd.notna(r.get("vsic2")) else ""

        if ticker in overrides:
            vsic, tier = overrides[ticker], "tier0_manual_override"
        elif ticker in curated:
            vsic, tier = curated[ticker], "tier1_curated_financial"
        elif vsic:
            # The authoritative mapping wins even when a template row exists; the
            # name rules only apply when no division code was supplied anywhere.
            tier = "tier1_provided"
        else:
            name = str(r.get("company_name") or r.get("name") or "")
            vsic, _, tier = classify_name(name)
            vsic = vsic.zfill(2) if vsic else ""

        # An empty division code is a data defect, not a statutory treatment
        # decision: flag it for manual review and leave the flag explicit (0)
        # so the row is dropped from the estimation sample rather than guessed.
        if not vsic:
            treated, reason = 0, "missing_vsic2"
        else:
            treated, reason = classify_vsic2(vsic)
        rows.append(
            {
                "ticker": ticker,
                "company_name": str(r.get("company_name") or r.get("name") or ""),
                "exchange": str(r.get("exchange") or ""),
                "vsic2": vsic,
                "sector_name": f"VSIC-{vsic}" if vsic else "UNCLASSIFIED",
                "treated_vat8": treated,
                "tier": tier,
                "needs_manual_review": int(bool(reason) or not vsic),
                "review_reason": reason,
            }
        )

    out = pd.DataFrame(rows)
    if out.empty:
        raise ValueError("Crosswalk is empty after classification.")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the VietFin -> VSIC 2018 crosswalk with VAT-8% flags.")
    parser.add_argument("--input", default=DEFAULT_INPUT, help="Existing crosswalk CSV to audit/relabel (optional).")
    parser.add_argument("--template", default=DEFAULT_TEMPLATE, help="Firm template CSV (optional).")
    parser.add_argument("--overrides", default=DEFAULT_OVERRIDES, help="Manual ticker -> vsic2 corrections.")
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--audit", default=DEFAULT_AUDIT)
    args = parser.parse_args()

    cw = build_crosswalk(args.template, args.overrides, args.input or None)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    cw.to_csv(args.out, index=False, encoding="utf-8-sig")
    cw.to_csv(args.audit, index=False, encoding="utf-8-sig")

    n = len(cw)
    n_treated = int((cw["treated_vat8"] == 1).sum())
    n_review = int(cw["needs_manual_review"].sum())
    print(f"[00] {args.out}: {n} tickers (treated={n_treated}, control={n - n_treated})")
    print(f"[00] {args.audit}: {n_review} rows flagged for manual review")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
