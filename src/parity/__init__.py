"""Python reference parity helpers for the VetDana browser scorer.

``tree_walk_ref`` is the clean pure-Python tree-walk reference consumed by
``scripts/gen_scorer_gold.py`` to produce the gold vectors verified against
``web_engine/tests/vetdana_scorer_parity.mjs`` (tests/test_js_parity.py).
It contains no training and no export logic.
"""
