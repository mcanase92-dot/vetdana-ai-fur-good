# EVAL: MIXTO — verified public price sheets (Fase 5 [R] sources) x usage
# hypotheses. All arithmetic exact (round half up at the cent); no magic
# numbers in callers: every price/fee lives in this module as a named
# constant with its source file reference.
"""Unit economics engine: Scenario A (commercial LLM API) vs Scenario B
(edge ONNX in the browser, $0/MAU in free tier / $5/mo paid) plus the
Malaysian payment-rail comparator (DuitNow QR / FPX / Stripe MY).

Sources of the constants (verified in investigacion/05 in this repo):
  * LLM token prices: investigacion/05_ciencia_datos_y_bajo_coste.md §3.2
    (official 2026 price sheets; GPT-4o-mini excluded as NO_VERIFICADO).
  * Cloudflare free tiers + $5/mo Workers floor: same file §3.1.
  * MY payment fees: same file (Stripe MY 3%+RM1; FPX flat tiers;
    DuitNow QR 0-0.5%).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

# --- usage hypothesis (declared, from Fase 5 §3.2) ------------------------
ANALYSES_PER_MAU_PER_MONTH = 7.5          # 5-10 photo analyses/MAU/month
IMAGE_TOKENS = 560                        # 448px photo ~ 560 tokens (Google-published)
PROMPT_TOKENS = 20
OUTPUT_TOKENS = 120

SCENARIOS = {
    # model id: USD per million input / output tokens (official sheets)
    "gemini_2_5_flash_lite_batch": {"in_per_mtok": 0.05, "out_per_mtok": 0.20},
    "gemini_2_5_flash_lite_std":   {"in_per_mtok": 0.10, "out_per_mtok": 0.40},
    "gemini_3_1_flash_lite":       {"in_per_mtok": 0.25, "out_per_mtok": 1.50},
    "gemini_3_5_flash_lite":       {"in_per_mtok": 0.30, "out_per_mtok": 2.50},
    "gemini_2_5_flash_std":        {"in_per_mtok": 0.30, "out_per_mtok": 2.50},
    "claude_haiku_5_5":            {"in_per_mtok": 0.10, "out_per_mtok": 0.50},
    "claude_haiku_4_5":            {"in_per_mtok": 1.00, "out_per_mtok": 5.00},
    "claude_sonnet_5_6":           {"in_per_mtok": 2.00, "out_per_mtok": 10.00},
}

# Scenario B — edge stack fixed monthly cost (USD). Free tier = 0.
EDGE_FIXED_COSTS_USD = {"free_tier": 0.0, "workers_paid_floor": 5.0}

SCALING_LEVELS_MAU = (1_000, 10_000, 100_000)


def _usd(x: float, places: int = 4) -> float:
    q = Decimal(str(x)).quantize(Decimal("1." + "0" * places),
                                 rounding=ROUND_HALF_UP)
    return float(q)


def cost_per_1k_analyses_usd(model: str) -> float:
    """Exact USD per 1.000 vision analyses for a Scenario-A model."""
    p = SCENARIOS[model]
    in_mtok = (IMAGE_TOKENS + PROMPT_TOKENS) * 1_000 / 1e6
    out_mtok = OUTPUT_TOKENS * 1_000 / 1e6
    return _usd(in_mtok * p["in_per_mtok"] + out_mtok * p["out_per_mtok"])


def scenario_a_monthly_usd(model: str, mau: int) -> float:
    """Scenario A monthly cost = (analyses/1k) * price, no fixed cost."""
    analyses = mau * ANALYSES_PER_MAU_PER_MONTH
    return _usd(cost_per_1k_analyses_usd(model) * analyses / 1_000)


def break_even_mau(model: str, edge_fixed_usd: float) -> float | None:
    """MAU where Scenario A variable cost = Scenario B fixed cost.

    None => Scenario A is always cheaper (can't break even) or model
    unknown edge (fixed=0 -> every user already cheaper in B only if A
    cost > 0 which is true, so break-even is 0 MAU)."""
    if edge_fixed_usd <= 0:
        return 0.0
    per_mau = scenario_a_monthly_usd(model, 1)  # exact per-MAU variable cost
    if per_mau <= 0:
        return None
    return _usd(edge_fixed_usd / per_mau, 2)


def scaling_table(model: str) -> dict:
    return {mau: scenario_a_monthly_usd(model, mau)
            for mau in SCALING_LEVELS_MAU}


def scenario_b_monthly_usd(free_tier: bool = True) -> float:
    return (EDGE_FIXED_COSTS_USD["free_tier"] if free_tier
            else EDGE_FIXED_COSTS_USD["workers_paid_floor"])


# --- Malaysian payment rails ----------------------------------------------
# Exact published schedules (Fase 5 §; no magic numbers elsewhere).
DUITNOW_QR_BANK_EXEMPT_PCT = Decimal("0.0000")   # bank-exempt QR (e.g. public bank rails)
DUITNOW_QR_RHB_PCT = Decimal("0.0035")           # RHB MYDQP-style, 0.35 %
DUITNOW_QR_TNG_PCT = Decimal("0.0050")           # Touch 'n Go eWallet QR, 0.50 %

FPX_TIERS = (  # (max_amount_rm_exclusive, flat_fee_rm)
    (Decimal("2000"), Decimal("0.39")),
    (Decimal("5000"), Decimal("1.00")),
    (None, Decimal("10.00")),
)

STRIPE_MY_RATE = Decimal("0.03")
STRIPE_MY_FIXED_RM = Decimal("1.00")


def _rm(x: Decimal | float | str) -> Decimal:
    return Decimal(str(x))


def fpx_fee_rm(amount_rm: Decimal | float | str) -> Decimal:
    """FPX flat interbank transfer fee (tiered by amount)."""
    a = _rm(amount_rm)
    if a <= 0:
        raise ValueError("amount must be > 0")
    for cap, fee in FPX_TIERS:
        if cap is None or a <= cap:
            return fee


def stripe_my_fee_rm(amount_rm: Decimal | float | str) -> Decimal:
    a = _rm(amount_rm)
    if a <= 0:
        raise ValueError("amount must be > 0")
    return (a * STRIPE_MY_RATE + STRIPE_MY_FIXED_RM).quantize(
        Decimal("0.01"), rounding=ROUND_HALF_UP)


@dataclass
class RailQuote:
    rail: str
    amount_rm: Decimal
    fee_rm: Decimal
    net_to_clinic_rm: Decimal
    pct_lost: Decimal  # percentage of the donation lost to fees


def quote_payment_rails(amount_rm: Decimal | float | str) -> list[RailQuote]:
    """All MY rails for any RM donation amount, sorted by fee ascending.

    DuitNow QR: percentage-based (0 % / 0.35 % / 0.50 % depending on
    acquiring bank/wallet). FPX: flat tier fee. Stripe MY: 3 % + RM1.
    """
    a = _rm(amount_rm)
    if a <= 0:
        raise ValueError("amount must be > 0")
    rails: list[RailQuote] = []

    def add(name: str, fee: Decimal) -> None:
        fee = fee.quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
        pct = (fee / a * Decimal(100)).quantize(Decimal("0.0001"),
                                                rounding=ROUND_HALF_UP)
        rails.append(RailQuote(name, a, fee,
                               (a - fee).quantize(Decimal("0.0001")), pct))

    add("duitnow_qr_bank_exempt", a * DUITNOW_QR_BANK_EXEMPT_PCT)
    add("duitnow_qr_rhb_0_35pct", a * DUITNOW_QR_RHB_PCT)
    add("duitnow_qr_tng_0_50pct", a * DUITNOW_QR_TNG_PCT)
    add("fpx_flat", fpx_fee_rm(a))
    add("stripe_my_3pct_plus_rm1", stripe_my_fee_rm(a))
    return sorted(rails, key=lambda r: r.fee_rm)


def rail_comparison_table(amounts_rm: list[float]) -> list[dict]:
    out = []
    for amt in amounts_rm:
        out.append({
            "amount_rm": float(amt),
            "rails": [
                {"rail": q.rail,
                 "fee_rm": float(q.fee_rm),
                 "pct_lost": float(q.pct_lost),
                 "net_to_clinic_rm": float(q.net_to_clinic_rm)}
                for q in quote_payment_rails(amt)],
        })
    return out


def build_unit_economics_table(out_path: Path | None = None) -> dict:
    """Full table for the web + writeup; optionally written as JSON."""
    table = {
        "schema_version": 1,
        "label": "[S]/[R] MIXTO — official price sheets x declared usage",
        "usage_hypothesis": {
            "analyses_per_mau_per_month": ANALYSES_PER_MAU_PER_MONTH,
            "image_tokens": IMAGE_TOKENS,
            "prompt_tokens": PROMPT_TOKENS,
            "output_tokens": OUTPUT_TOKENS,
        },
        "edge_fixed_costs_usd_per_month": EDGE_FIXED_COSTS_USD,
        "scenario_a_models": {},
        "break_even_mau_vs_edge_5usd": {},
        "payment_rails_rm": rail_comparison_table(
            [250.0, 415.0]
            + [float(v) for v in _donation_demo_amounts()]),
    }
    for model in SCENARIOS:
        table["scenario_a_models"][model] = {
            "usd_per_1k_analyses": cost_per_1k_analyses_usd(model),
            "usd_per_month_by_mau": scaling_table(model),
        }
        table["break_even_mau_vs_edge_5usd"][model] = break_even_mau(
            model, EDGE_FIXED_COSTS_USD["workers_paid_floor"])
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(table, indent=2, ensure_ascii=False),
                            encoding="utf-8")
    return table


def _donation_demo_amounts() -> tuple:
    return (5.0, 10.0, 25.0, 50.0, 100.0, 1000.0, 5000.0)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/unit_economics_table.json")
    args = ap.parse_args()
    t = build_unit_economics_table(Path(args.out))
    print(f"wrote {args.out}: {len(t['scenario_a_models'])} models, "
          f"{len(t['payment_rails_rm'])} amounts")
