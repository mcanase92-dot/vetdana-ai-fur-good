# Tests — unit economics: break-even vs Fase 5 + MY payment rails.
import json
import math
from decimal import Decimal
from pathlib import Path

import pytest

from src.economics.unit_economics import (
    ANALYSES_PER_MAU_PER_MONTH, SCENARIOS, break_even_mau,
    build_unit_economics_table, cost_per_1k_analyses_usd,
    fpx_fee_rm, quote_payment_rails, scenario_a_monthly_usd,
    stripe_my_fee_rm,
)


def test_cost_per_1k_matches_research_table():
    # investigacion/05 §3.2 table (official 2026 sheets)
    expected = {
        "gemini_2_5_flash_lite_batch": 0.053,
        "gemini_2_5_flash_lite_std": 0.106,
        "gemini_3_1_flash_lite": 0.325,
        "claude_haiku_4_5": 1.180,
        "claude_sonnet_5_6": 2.360,
    }
    for model, usd in expected.items():
        assert abs(cost_per_1k_analyses_usd(model) - usd) <= 0.0011, model


def test_break_even_fase5_values():
    fixed = 5.0
    assert break_even_mau("gemini_2_5_flash_lite_std", fixed) == pytest.approx(6250, rel=0.02)
    assert break_even_mau("gemini_2_5_flash_lite_batch", fixed) == pytest.approx(12500, rel=0.02)
    assert break_even_mau("claude_haiku_4_5", fixed) == pytest.approx(565, rel=0.02)
    assert break_even_mau("claude_sonnet_5_6", fixed) == pytest.approx(282.5, rel=0.02)


def test_scenario_a_scales_linearly_with_mau():
    m = "gemini_2_5_flash_lite_std"
    c1 = scenario_a_monthly_usd(m, 1000)
    c10 = scenario_a_monthly_usd(m, 10_000)
    c100 = scenario_a_monthly_usd(m, 100_000)
    assert c10 == pytest.approx(c1 * 10, rel=1e-6)
    assert c100 == pytest.approx(c1 * 100, rel=1e-6)
    # 1.000 MAU x 7.5 analyses = 7.500 analyses -> 0.80 USD/mes (Std)
    assert c1 == pytest.approx(0.80, abs=0.01)


def test_scenario_a_never_free_at_scale():
    for m in SCENARIOS:
        assert scenario_a_monthly_usd(m, 100_000) > 0


def test_fpx_tier_boundaries():
    assert fpx_fee_rm(Decimal("2000")) == Decimal("0.39")
    assert fpx_fee_rm(Decimal("2000.01")) == Decimal("1.00")
    assert fpx_fee_rm(Decimal("5000")) == Decimal("1.00")
    assert fpx_fee_rm(Decimal("5000.01")) == Decimal("10.00")
    with pytest.raises(ValueError):
        fpx_fee_rm(0)


def test_stripe_my_exact():
    assert stripe_my_fee_rm(Decimal("100")) == Decimal("4.00")
    assert stripe_my_fee_rm(Decimal("250")) == Decimal("8.50")


def test_payment_rails_ordering_and_nets():
    quotes = {q.rail: q for q in quote_payment_rails(43.0)}
    assert quotes["duitnow_qr_bank_exempt"].fee_rm == Decimal("0.0000")
    assert quotes["duitnow_qr_tng_0_50pct"].pct_lost == Decimal("0.5000")
    assert quotes["fpx_flat"].fee_rm == Decimal("0.39")
    assert quotes["stripe_my_3pct_plus_rm1"].fee_rm == Decimal("2.29")
    for q in quotes.values():
        assert float(q.net_to_clinic_rm) == pytest.approx(
            float(Decimal("43") - q.fee_rm), abs=1e-4)


def test_big_amount_fpx_beats_stripe():
    rails = quote_payment_rails(5000.0)
    stripe = next(r for r in rails if r.rail.startswith("stripe"))
    fpx = next(r for r in rails if r.rail == "fpx_flat")
    assert fpx.fee_rm < stripe.fee_rm


def test_build_table_writes_json(tmp_path):
    out = tmp_path / "unit_economics_table.json"
    t = build_unit_economics_table(out)
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["break_even_mau_vs_edge_5usd"]["claude_sonnet_5_6"] == pytest.approx(282.49, abs=0.1)
    assert set(data["scenario_a_models"]) == set(SCENARIOS)
    assert len(data["payment_rails_rm"]) == 9
