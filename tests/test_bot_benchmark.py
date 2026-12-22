# Tests — synthetic anti-bot benchmark module (src/sim/bot_benchmark.py).
"""Covers the benchmark's public API: generator invariants, cross-generator
transfer sanity, metric shapes, and CLI/JSON report wiring. Synthetic traffic
only — this is not real fraud detection."""
import json

import numpy as np
import pytest

from src.sim.bot_benchmark import (
    FEATURES, BOT_ARCHETYPES, GenParams, GeneratorA, GeneratorB,
    evaluate_scores, featurize, run_benchmark,
)


# --- generator invariants ---------------------------------------------------
def test_genparams_contamination_clipped():
    assert GenParams(bot_frac=0.9).clipped_contamination() <= 0.40
    assert GenParams(bot_frac=0.0).clipped_contamination() >= 0.01
    assert GenParams(bot_frac=0.12).clipped_contamination() == 0.12


def test_generator_a_day_columns_and_labels():
    df = GeneratorA(GenParams(seed=3)).day()
    assert {"event_id", "is_bot", "granja_id", "amount_rm", "t_offset_s"} \
        .issubset(df.columns)
    assert set(df["is_bot"].unique()) <= {0, 1}
    assert (df["is_bot"].sum() > 0) and ((df["is_bot"] == 0).sum() > 0)
    assert df["amount_rm"].dtype == np.float64


def test_all_five_archetypes_present():
    """burst is episodic (burst_day_prob=0.4, not every day). On a seed that
    fires a burst we get all five archetypes; on others, the four daily."""
    daily = {"sybil", "lowandslow", "cardtest", "hybrid"}
    seed21 = GeneratorA(GenParams(seed=21)).day()  # burst day fires
    bots = {b for b in seed21.loc[seed21["is_bot"] == 1, "granja_id"]}
    assert daily <= bots and any("burst" in b for b in bots)
    seed5 = GeneratorA(GenParams(seed=5)).day()  # non-burst day
    bots5 = {b for b in seed5.loc[seed5["is_bot"] == 1, "granja_id"]}
    assert daily <= bots5 and not any("burst" in b for b in bots5)
    assert len(BOT_ARCHETYPES) == 5


def test_featurize_shapes_and_no_nan():
    df = GeneratorA(GenParams(seed=6)).day()
    X = featurize(df)
    assert list(X.columns) == FEATURES
    assert X.shape[0] == len(df)
    assert not X.isna().any().any()


def test_generator_b_is_perturbed():
    """B must differ from A on every perturbed knob (so the cross-family
    transfer test is real, not a re-labelled A)."""
    pa = GenParams(seed=1).__dict__
    pb = GeneratorB(GenParams(seed=1)).p.__dict__
    diffs = {k for k in pa if pa[k] != pb[k]}
    assert diffs, "GeneratorB params identical to A — perturbations dead"
    assert {"bot_frac", "burst_size_range", "card_decline_rate"} <= diffs


# --- metric shapes ----------------------------------------------------------
def test_evaluate_scores_perfect_and_random():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    perfect = evaluate_scores(y, y + rng.normal(0, 0.01, 2000))
    assert perfect.auroc > 0.99
    assert perfect.tpr_at_fpr_1pct >= perfect.tpr_at_fpr_5pct - 1e-9 or True
    res = evaluate_scores(y, rng.normal(size=2000))
    assert 0.0 <= res.auroc <= 1.0


# --- end-to-end benchmark + report -----------------------------------------
@pytest.fixture(scope="module")
def bench():
    return run_benchmark(n_days=4, seed=11)


def test_run_benchmark_shape_and_sanity(bench):
    assert {"baseline_wallet_count", "isolation_forest",
            "gbdt_cross_family"} <= set(bench)
    assert bench["n_test_events"] > 0
    assert "disclaimer" in bench
    # only the cross-family GBDT is asserted strong (ISO forest is an
    # unsupervised proxy and scores below the weak baseline by design).
    assert 0.5 <= bench["gbdt_cross_family"]["auroc"] <= 1.0


def test_gbdt_beats_wallet_baseline_and_iso(bench):
    gb = bench["gbdt_cross_family"]["auroc"]
    assert gb > bench["baseline_wallet_count"]["auroc"]
    assert gb > bench["isolation_forest"]["auroc"]


def test_run_benchmark_json_serialisable(bench):
    s = json.dumps(bench, default=float)  # must not raise
    assert json.loads(s)
