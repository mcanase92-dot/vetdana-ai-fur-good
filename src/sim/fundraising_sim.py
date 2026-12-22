# EVAL: SINTETICO — Monte Carlo fundraising simulator [S].
"""Calibrated Monte Carlo fundraising simulator for VetDana campaigns.

DISCLAIMER (mandatory next to every output figure): "Simulación calibrada
con benchmarks públicos; no mide el desempeño real de la plataforma."

Calibration (source: investigacion/02_petfinder_malasia_y_mercado.md and
investigacion/04_modelos_fundraising_mundial.md in this repo; re-check
those files before touching these constants):

  * donation ticket     : lognormal, MEAN forced to RM 43 (asserted)
  * visit->donation     : 8.0 % mobile campaign baseline
                          (5.0 % animal-welfare control rate)
  * retention 1st->2nd  : 18.9 % baseline -> 51.9 % with matched funding
  * matching 1:1 uplift : +19 % .. +22 % with a daily cap
  * campaign success    : 7.5 % of campaigns reach their goal
  * vet costs (SPCA)    : RM 250 per cat / RM 415 per dog;
                          emergencies RM 500-3000 uniform

Everything is seeded (default 42) and reproducible: 10.000 trajectories,
P10/P50/P90 percentiles + Tornado sensitivity over the key parameters.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# --- calibrated parameters (see module docstring sources) -----------------
RM43 = 43.0
TICKET_MEAN_RM = RM43
LOGNORMAL_SIGMA = 1.0                # spread of donation sizes (log space)
TICKET_MEAN_TOL_RM = 0.5             # assert tolerance (per spec)
TICKET_CAP_QUANTILE = 0.995          # P99.5 right-tail cap (antighosting)

CONV_MOBILE_PCT = 0.08               # 8 % mobile campaign conversion
CONV_WELFARE_PCT = 0.05              # 5 % animal-welfare control
RETENTION_BASE_PCT = 0.189           # 1st -> 2nd donation, no match
RETENTION_MATCH_PCT = 0.519          # 1st -> 2nd donation with match
MATCH_UPLIFT_RANGE = (0.19, 0.22)    # 1:1 matching uplift band
CAMPAIGN_SUCCESS_PCT = 0.075         # 7.5 % campaigns hit goal
COST_CAT_RM = 250.0
COST_DOG_RM = 415.0
EMERGENCY_RANGE_RM = (500.0, 3_000.0)

DEFAULT_SEED = 42
DEFAULT_N_PATHS = 10_000


def lognormal_params_for_mean(mean: float, sigma: float) -> tuple[float, float]:
    """(mu, s) of the underlying normal so that E[X] == mean."""
    mu = float(np.log(mean) - sigma**2 / 2.0)
    return mu, sigma


# assert the ticket calibration is exact enough BEFORE anything uses it
_MU, _SIGMA = lognormal_params_for_mean(TICKET_MEAN_RM, LOGNORMAL_SIGMA)
_probe_mean = float(np.exp(_MU + _SIGMA**2 / 2.0))
assert abs(_probe_mean - TICKET_MEAN_RM) < 1e-6, "lognormal reparam broke"


def draw_tickets(rng: np.random.Generator, n: int) -> np.ndarray:
    """Ticket sizes ~ lognormal(mean=RM43), P99.5-capped, mean renormalised
    back onto the RM43 anchor (assert |mean - 43| < RM0.50)."""
    raw = rng.lognormal(mean=_MU, sigma=_SIGMA, size=n)
    cap = np.quantile(raw, TICKET_CAP_QUANTILE)
    capped = np.minimum(raw, cap)
    tickets = capped * (TICKET_MEAN_RM / max(capped.mean(), 1e-12))
    assert abs(tickets.mean() - TICKET_MEAN_RM) < TICKET_MEAN_TOL_RM, (
        f"ticket mean {tickets.mean():.3f} drifted from RM{TICKET_MEAN_RM}")
    return tickets


@dataclass
class CampaignParams:
    """One scenario's parameters — all calibrated (see module docstring)."""
    visits_per_day: float = 150.0
    campaign_days: int = 30
    conversion_pct: float = CONV_MOBILE_PCT
    retention_pct: float = RETENTION_BASE_PCT
    retention_with_match_pct: float = RETENTION_MATCH_PCT
    match_uplift_pct: float = 0.205        # midpoint of 19-22 % band
    daily_match_cap_rm: float = 300.0
    animal_mix_cat_pct: float = 0.62       # cats dominate MY rescues
    animals_managed: int = 4
    emergency_days_range: tuple[int, int] = (0, 0)  # per-campaign draw


def _vet_cost_per_animal(rng: np.random.Generator, p: CampaignParams) -> float:
    per = np.where(rng.random(p.animals_managed) < p.animal_mix_cat_pct,
                   COST_CAT_RM, COST_DOG_RM)
    emergency = 0.0
    lo, hi = p.emergency_days_range
    if hi > 0 and rng.random() < 0.25:     # 25 % of campaigns face one
        emergency = rng.uniform(*EMERGENCY_RANGE_RM)
    return float(per.sum() + emergency)


def simulate_campaign(p: CampaignParams, rng: np.random.Generator) -> dict:
    """One Monte Carlo trajectory of a 30-day invoice fundraiser."""
    total_visits = p.visits_per_day * p.campaign_days
    n_donors = rng.binomial(int(round(total_visits)), p.conversion_pct)
    if n_donors == 0:
        return {"gross_rm": 0.0, "net_rm": 0.0, "match_paid_rm": 0.0,
                "second_donations": 0, "vet_cost_rm":
                _vet_cost_per_animal(rng, p)}
    tickets = draw_tickets(rng, int(n_donors))
    first_gross = float(tickets.sum())

    # second donations: retention (higher WITH matching uplift exposure)
    retained = rng.binomial(int(n_donors),
                            max(p.retention_pct,
                                min(p.retention_with_match_pct,
                                    p.retention_pct * (1 + p.match_uplift_pct))))
    second_gross = 0.0
    if retained:
        second_tickets = draw_tickets(rng, int(retained))
        second_gross = float(second_tickets.sum())

    # 1:1 matching with daily cap over campaign window
    match_budget = p.daily_match_cap_rm * p.campaign_days
    match_paid = min(first_gross * p.match_uplift_pct, match_budget)

    gross = first_gross + second_gross + match_paid
    vet = _vet_cost_per_animal(rng, p)
    return {
        "gross_rm": gross,
        "net_rm": gross - vet,
        "match_paid_rm": match_paid,
        "second_donations": int(retained),
        "vet_cost_rm": vet,
    }


def run_monte_carlo(p: CampaignParams | None = None,
                    n_paths: int = DEFAULT_N_PATHS,
                    seed: int = DEFAULT_SEED) -> dict:
    """n_paths trajectories -> P10/P50/P90 + P(covering vet cost)."""
    p = p or CampaignParams()
    rng = np.random.default_rng(seed)
    nets, gross, coverage = [], [], 0
    for _ in range(n_paths):
        r = simulate_campaign(p, rng)
        nets.append(r["net_rm"])
        gross.append(r["gross_rm"])
        if r["vet_cost_rm"] > 0 and r["gross_rm"] >= r["vet_cost_rm"]:
            coverage += 1
    nets_a = np.array(nets)
    return {
        "seed": seed,
        "n_paths": n_paths,
        "params": {k: (list(v) if isinstance(v, tuple) else v)
                   for k, v in p.__dict__.items()},
        "net_rm_p10_pessimist": round(float(np.percentile(nets_a, 10)), 2),
        "net_rm_p50_base": round(float(np.percentile(nets_a, 50)), 2),
        "net_rm_p90_optimist": round(float(np.percentile(nets_a, 90)), 2),
        "gross_rm_mean": round(float(np.mean(gross)), 2),
        "prob_vet_cost_covered": round(coverage / n_paths, 4),
    }


def tornado_sensitivity(p: CampaignParams,
                        n_paths: int = 2_000,
                        seed: int = DEFAULT_SEED,
                        factors: dict | None = None) -> list[dict]:
    """One-at-a-time ±1 plausible-range swings -> |ΔP50 net RM| ranking."""
    if factors is None:
        factors = {
            "conversion_pct": (CONV_WELFARE_PCT, CONV_MOBILE_PCT),
            "visits_per_day": (0.7, 1.3),          # multiplicative
            "retention_pct": (RETENTION_BASE_PCT,
                              RETENTION_MATCH_PCT),
            "match_uplift_pct": (MATCH_UPLIFT_RANGE[0],
                                 MATCH_UPLIFT_RANGE[1]),
            "animals_managed": (2, 8),
            "emergency_days_range": ((0, 0), (0, 3)),
        }
    base = run_monte_carlo(p, n_paths, seed)["net_rm_p50_base"]
    rows = []
    for name, (lo, hi) in factors.items():
        swings = []
        for level in (lo, hi):
            q = CampaignParams(**{**p.__dict__, name: level})
            swings.append(run_monte_carlo(q, n_paths, seed)["net_rm_p50_base"])
        rows.append({"param": name, "low_p50_rm": round(min(swings), 2),
                     "high_p50_rm": round(max(swings), 2),
                     "swing_rm": round(abs(swings[1] - swings[0]), 2)})
    rows.sort(key=lambda r: -r["swing_rm"])
    rows.insert(0, {"param": "__base_p50_rm__", "swing_rm": base})
    return rows


def run_both_scenarios(n_paths: int = DEFAULT_N_PATHS,
                       seed: int = DEFAULT_SEED) -> dict:
    """Mobile-campaign (8 %) vs animal-welfare control (5 %) sim sets."""
    mobile = CampaignParams()
    welfare = CampaignParams(conversion_pct=CONV_WELFARE_PCT,
                             retention_pct=RETENTION_BASE_PCT)
    return {
        "label": "[S] calibrated simulation — not platform performance",
        "disclaimer": ("Simulación calibrada con benchmarks públicos; no "
                       "mide el desempeño real de la plataforma."),
        "mobile_campaign_8pct": run_monte_carlo(mobile, n_paths, seed),
        "welfare_control_5pct": run_monte_carlo(welfare, n_paths, seed),
        "tornado_mobile": tornado_sensitivity(mobile, seed=seed),
    }


def main(out: Path | None = None, n_paths: int = DEFAULT_N_PATHS) -> dict:
    res = run_both_scenarios(n_paths=n_paths)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2, ensure_ascii=False),
                       encoding="utf-8")
    return res


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/fundraising_mc.json")
    ap.add_argument("--paths", type=int, default=DEFAULT_N_PATHS)
    args = ap.parse_args()
    r = main(Path(args.out), args.paths)
    m = r["mobile_campaign_8pct"]
    print(f"MC mobile 8%: P10={m['net_rm_p10_pessimist']} "
          f"P50={m['net_rm_p50_base']} P90={m['net_rm_p90_optimist']} "
          f"P(cost covered)={m['prob_vet_cost_covered']}")
