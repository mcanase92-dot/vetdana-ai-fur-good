"""Clean pure-Python tree-walk reference parity module (v2.3).

Provides the minimal deterministic helpers that ``scripts/gen_scorer_gold.py``
needs to generate the Python gold vectors consumed by
``web_engine/tests/vetdana_scorer_parity.mjs`` and ``tests/test_js_parity.py``:

  * ``make_synthetic_tabular_profiles(n, seed)`` — deterministic (n, 16)
    tabular synthetic profile matrix whose marginals straddle the deployed
    artifact's split thresholds.
  * ``build_gold(artifact, X)`` — pure-Python tree walk + exact additive
    per-feature attribution over a ``vetdana-gbdt-v2.2-treeshap-full-ieee754``
    artifact dict (7-slot node records
    ``[feature, threshold, left, right, missing, leaf_value, cover]``; NaN
    routes to ``rec[4]``).

No model training and no artifact export live here: the ONLY training and
export path is the canonical ``scripts/train_v2_nested_strict.py`` pipeline.
"""
from __future__ import annotations

import numpy as np

# Feature order of the 16 tabular columns (mirrors BROWSER_16 in the canonical
# pipeline; profiles only need plausible marginals, not real rows).
TABULAR_FEATURE_NAMES = [
    "type",
    "age_years",
    "gender",
    "is_neutered",
    "vaccinated",
    "dewormed",
    "health_score",
    "fur_length",
    "maturity_size",
    "photo_amt",
    "video_amt",
    "description_len",
    "fee_rm",
    "quantity",
    "state_income_median_rm",
    "state_population_thousands",
]


def make_synthetic_tabular_profiles(n: int, seed: int = 99) -> np.ndarray:
    """Deterministic (n, 16) synthetic tabular profile matrix.

    Column-by-column marginals (plausible Malaysian ranges; never real users)
    are drawn in a fixed order from ``np.random.default_rng(seed)`` so gold
    vectors reproduce bit-for-bit across machines.
    """
    rng = np.random.default_rng(seed)
    f = {}
    f["type"] = rng.integers(1, 3, n).astype(float)                       # 1 cat 2 dog
    f["age_years"] = np.clip(rng.gamma(2.0, 1.6, n), 0.1, 18.0)
    f["gender"] = rng.choice([1.0, 2.0, 3.0], n)
    f["is_neutered"] = (rng.random(n) < 0.55).astype(float)
    f["vaccinated"] = rng.choice([0.0, 1.0, 2.0, 3.0], n, p=[0.2, 0.25, 0.3, 0.25])
    f["dewormed"] = rng.choice([0.0, 1.0, 2.0, 3.0], n, p=[0.25, 0.25, 0.3, 0.2])
    f["health_score"] = rng.choice([0.0, 1.0, 2.0, 3.0], n, p=[0.1, 0.2, 0.35, 0.35])
    f["fur_length"] = rng.choice([0.0, 1.0, 2.0], n)
    f["maturity_size"] = rng.choice([1.0, 2.0, 3.0, 4.0], n)
    f["photo_amt"] = rng.integers(1, 17, n).astype(float)
    f["video_amt"] = (rng.random(n) < 0.12).astype(float)
    f["description_len"] = np.clip(rng.normal(120, 70, n), 0, 900)
    f["fee_rm"] = np.clip(rng.gamma(2.0, 60.0, n), 0, 1500)
    f["quantity"] = rng.choice([1.0, 2.0, 3.0, 4.0, 5.0], n, p=[0.6, 0.2, 0.1, 0.06, 0.04])
    # OpenDOSM-realistic anchors (median household income RM / pop thousands)
    f["state_income_median_rm"] = np.clip(rng.normal(6200, 1400, n), 3000, 12000)
    f["state_population_thousands"] = np.clip(rng.lognormal(6.0, 0.9, n), 100, 7000)
    return np.column_stack([f[name] for name in TABULAR_FEATURE_NAMES]).astype(np.float64)


# --- tree walk (JS-consumable 7-slot node records) --------------------------
def _leaf_value_under(nodes, idx, x):
    """Leaf value reached from ``idx`` following feature values ``x``.

    Node layout: ``[feature, threshold, left, right, missing, leaf_value,
    cover]``; NaN routes through ``rec[4]`` exactly like the JS walker.
    """
    while True:
        rec = nodes[idx]
        if rec[0] == -1:
            return rec[5]
        v = x[rec[0]]
        if np.isnan(v):
            idx = rec[4]
        elif v <= rec[1]:
            idx = rec[2]
        else:
            idx = rec[3]


def _chosen_child(rec, x):
    """Child index chosen by ``x`` at an internal node record."""
    v = x[rec[0]]
    if np.isnan(v):
        return rec[4]
    return rec[2] if v <= rec[1] else rec[3]


def raw_tree_logit(trees: list[dict], base_value: float, x: np.ndarray) -> float:
    """raw logit = base_value + sum of traversed-tree leaf values."""
    s = base_value
    for tree in trees:
        s += _leaf_value_under(tree["nodes"], 0, x)
    return float(s)


def path_tree_shap(trees: list[dict], base_value: float, x: np.ndarray) -> np.ndarray:
    """Exact additive per-feature attribution (local accuracy by construction).

    Each internal node on the traversed root->leaf path credits its split
    feature with ``leaf_value(chosen_child) - leaf_value(this_node)``; the
    deltas telescope to that tree's traversed leaf value, so
    ``base_value + sum(contribs)`` reconstructs ``raw_tree_logit`` exactly
    (the equivalent-scheme contract checked by ``vetdana_scorer_parity.mjs``
    and ``tests/test_js_parity.py``).
    """
    contribs = np.zeros(x.shape[0])  # one slot per feature of THIS artifact
    for tree in trees:
        nodes = tree["nodes"]
        idx = 0
        prev_leaf = 0.0  # node's "own value" starts at the no-split baseline 0
        while nodes[idx][0] != -1:
            rec = nodes[idx]
            chosen = _chosen_child(rec, x)
            chosen_leaf = _leaf_value_under(nodes, chosen, x)
            contribs[rec[0]] += chosen_leaf - prev_leaf
            prev_leaf = chosen_leaf
            idx = chosen
    return contribs


def build_gold(artifact: dict, profiles: np.ndarray) -> list[dict]:
    """Python ground-truth prob_raw / contribs / raw_logit per profile.

    Reference the JS scorer is compared against in tests/test_js_parity.py:
    prob_raw uses the SAME exported ``trees`` + ``base_value`` pure-Python
    tree walk, so the parity contract is Python-tree-walk == JS-tree-walk on
    identical serialized inputs.
    """
    trees = artifact["trees"]
    base = artifact["base_value"]
    gold = []
    for x in profiles:
        contribs = path_tree_shap(trees, base, x)
        raw = raw_tree_logit(trees, base, x)
        gold.append({
            "features": [None if np.isnan(v) else float(v) for v in x],
            "raw_logit": raw,
            "prob_raw": float(1.0 / (1.0 + np.exp(-raw))),
            "contribs": [float(c) for c in contribs],
            "contrib_sum": float(np.sum(contribs)),
        })
    return gold
