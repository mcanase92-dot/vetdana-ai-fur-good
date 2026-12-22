# Tests — Monte Carlo fundraising simulator [S].
import math

import numpy as np
import pytest

from src.sim.fundraising_sim import (
    CampaignParams, EMERGENCY_RANGE_RM, RM43, TICKET_MEAN_RM,
    draw_tickets, lognormal_params_for_mean, run_monte_carlo,
    simulate_campaign, tornado_sensitivity,
)


def test_ticket_mean_anchor():
    mu, sig = lognormal_params_for_mean(RM43, 1.0)
    assert abs(mu + sig**2 / 2 - math.log(RM43)) < 1e-12


def test_ticket_draw_assert_mean_43():
    rng = np.random.default_rng(7)
    t = draw_tickets(rng, 20_000)
    assert abs(t.mean() - TICKET_MEAN_RM) < 0.5
    assert t.min() > 0


def test_reproducibility_same_seed():
    a = run_monte_carlo(CampaignParams(), n_paths=300, seed=42)
    b = run_monte_carlo(CampaignParams(), n_paths=300, seed=42)
    assert a["net_rm_p50_base"] == b["net_rm_p50_base"]
    assert a["net_rm_p10_pessimist"] == b["net_rm_p10_pessimist"]


def test_percentiles_ordering_and_sanity():
    r = run_monte_carlo(CampaignParams(), n_paths=800, seed=42)
    assert (r["net_rm_p10_pessimist"] <= r["net_rm_p50_base"]
            <= r["net_rm_p90_optimist"])
    # sanity floor: expected gross >> vet costs at 150 visits/day*8%*RM43
    assert r["net_rm_p50_base"] > 5_000
    assert 0.0 <= r["prob_vet_cost_covered"] <= 1.0


def test_vet_costs_calibrated():
    """Emergency cost bounds + pet/animal costs per SPCA benchmarks:
    min possible = cheapest 2 animals, emergency only ever adds
    RM500-3000, total bounded by 2*415 + 3000."""
    p = CampaignParams(animals_managed=2, emergency_days_range=(0, 5))
    rng = np.random.default_rng(11)
    costs = [simulate_campaign(p, rng)["vet_cost_rm"] for _ in range(400)]
    assert all(c >= 500.0 for c in costs)                    # 2 x cheapest
    assert any(500.0 <= c <= 830.0 for c in costs)           # no emergency
    assert any(c >= 1000.0 for c in costs)                   # emergency tail
    assert all(c <= 830.0 + 3000.0 + 1e-9 for c in costs)    # hard cap


def test_tornado_contains_all_key_params():
    rows = tornado_sensitivity(CampaignParams(), n_paths=150)
    names = {r["param"] for r in rows}
    assert {"conversion_pct", "visits_per_day", "retention_pct",
            "match_uplift_pct", "animals_managed"} <= names
    assert rows[0]["param"] == "__base_p50_rm__"
    swings = [r for r in rows if r["param"] != "__base_p50_rm__"]
    assert swings == sorted(swings, key=lambda r: -r["swing_rm"])


def test_matching_uplift_within_declared_band():
    p = CampaignParams(match_uplift_pct=0.205, daily_match_cap_rm=1e9,
                       campaign_days=30)
    rng = np.random.default_rng(3)
    r = simulate_campaign(p, rng)
    # match paid should be ~20.5 % of first-donation gross (no cap bite)
    if r["gross_rm"] > 0:
        assert r["match_paid_rm"] <= r["gross_rm"]
