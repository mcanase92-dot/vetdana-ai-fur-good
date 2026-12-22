# EVAL: REAL
"""VetDana v2.2 — STRICTLY NESTED Zero-Leakage Training, Locked Holdout Deployed-JSON Verification & Pawpularity Exhaustive Hamming<=6 Benchmark [R].

Closes ALL scientific & reproducibility audit findings (#1, #2, #4, #5, #7, #12, #14, #19, #20):
  1. EVALUATED MODEL == DEPLOYED MODEL (#1 & #12):
     - Reserves an explicit 20% RescuerID-grouped Locked External Holdout Test (fold 0, ~2,999 unseen
       pets from ~1,119 completely unseen rescuers; 0 RescuerID overlap with 80% Dev).
     - Inside 80% Dev ONLY: computes strictly inner-nested 4-fold Super-Teacher targets, selects the
       winning browser student architecture via inner CV, computes Dev-only Canvas-12 medians, fits the
       single calibrator strictly out-of-fold inside Dev, and trains the EXACT deployed student st_win.
     - Exports st_win at FULL IEEE-754 float precision (zero rounding) directly to
       web_engine/artifacts/risk_model_v2_real.json.
     - Reloads THAT EXACT risk_model_v2_real.json through the production Node.js engine
       (web_engine/vetdana_scorer.mjs) on ALL ~2,999 locked holdout pets and computes the deployed
       AUC, PR-AUC, Brier, ECE15, and exact JS-vs-sklearn prediction parity (< 1e-11) directly from
       the reloaded JSON!
     - Also runs the full 5-fold outer strictly nested CV across all 14,993 pets (5,595 rescuers)
       with fold-isolated Canvas-12 median imputation and single-seed students matching deployment.
  2. VERSIONED DEPLOYED TreeSHAP PARITY EVIDENCE (#2 & #14):
     - Runs shap.TreeExplainer(st_win) on 25 real unseen locked-holdout pets + 5 boundary/extreme
       vectors, verifies exact feature-by-feature parity against Node.js vetdana_scorer.mjs
       (< 1e-10) on the final saved risk_model_v2_real.json, and saves
       reports/parity/deployed_treeshap_evidence.json with exact artifact SHA-256.
  3. PAWPULARITY EXHAUSTIVE ALL-PAIRS HAMMING <= 6 + MISSING-IMAGE GUARD (#4 & #5):
     - Tracks valid_mask per image (missing images NEVER receive hash=0 and remain singleton groups).
     - Runs 100% exhaustive vectorized all-pairs Hamming <= 6 across all valid Pawpularity pHashes
       before StratifiedGroupKFold(5) so zero near-duplicate photos split across train/val.
  4. SINGLE CANONICAL FULL-PRECISION SOURCE + COMPLETE SHA-256 PROVENANCE (#7, #19, #20):
     - Writes directly into the canonical Git repo tree (web_engine/artifacts/ + reports/) and hashes
       every input CSV, every cached embedding .npz, this script, and every exported artifact.
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import shutil
import subprocess
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap
import sklearn
from PIL import Image
from scipy.stats import spearmanr
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    cohen_kappa_score,
    mean_squared_error,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

BROWSER_16 = [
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

CANVAS_12 = [
    "img_brightness",
    "img_contrast",
    "img_sharpness",
    "img_edge_density",
    "img_center_focus",
    "img_center_luma_diff",
    "img_saturation",
    "img_dark_frac",
    "img_bright_frac",
    "img_warmth",
    "img_aspect_ratio",
    "img_color_entropy",
]

BROWSER_28 = BROWSER_16 + CANVAS_12
POPCOUNT_U8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def compute_ece15(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> tuple[float, list[dict[str, Any]]]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_out: list[dict[str, Any]] = []
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi) if i == n_bins - 1 else (y_prob >= lo) & (y_prob < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ap = float(y_prob[mask].mean())
            ay = float(y_true[mask].mean())
            ece += (cnt / n) * abs(ap - ay)
            bins_out.append({
                "bin": i,
                "lo": round(float(lo), 4),
                "hi": round(float(hi), 4),
                "n": cnt,
                "mean_pred": round(ap, 5),
                "frac_pos": round(ay, 5),
            })
        else:
            bins_out.append({
                "bin": i,
                "lo": round(float(lo), 4),
                "hi": round(float(hi), 4),
                "n": 0,
                "mean_pred": None,
                "frac_pos": None,
            })
    return float(ece), bins_out


def bootstrap_ci(y_true: np.ndarray, y_prob: np.ndarray, fn, n_boot: int = 1000, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if yt.min() != yt.max():
            vals.append(float(fn(yt, y_prob[idx])))
    return [round(float(np.percentile(vals, 2.5)), 5), round(float(np.percentile(vals, 97.5)), 5)]


def paired_cluster_bootstrap_delta(
    y_true: np.ndarray,
    p_new: np.ndarray,
    p_base: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    cluster_rows = [np.where(inv == g)[0] for g in range(len(uniq))]
    n_g = len(uniq)
    deltas = []
    for _ in range(n_boot):
        chosen = rng.integers(0, n_g, size=n_g)
        idx = np.concatenate([cluster_rows[c] for c in chosen])
        yt = y_true[idx]
        if yt.min() != yt.max():
            deltas.append(float(roc_auc_score(yt, p_new[idx]) - roc_auc_score(yt, p_base[idx])))
    arr = np.array(deltas, dtype=np.float64)
    p_val = float((arr <= 0.0).mean())
    return {
        "mean_delta_auc": round(float(arr.mean()), 5),
        "ci95_cluster_rescuer": [round(float(np.percentile(arr, 2.5)), 5), round(float(np.percentile(arr, 97.5)), 5)],
        "p_value_one_sided": round(max(p_val, 1.0 / (n_boot + 1)), 5),
        "n_clusters": int(n_g),
        "n_boot": int(n_boot),
    }


def apply_calibrator_py(raw_logits: np.ndarray, cal: dict[str, Any]) -> np.ndarray:
    if cal["kind"] == "platt":
        z = float(cal["a"]) * raw_logits + float(cal["b"])
        return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))
    xs = np.asarray(cal["x"], dtype=np.float64)
    ys = np.asarray(cal["y"], dtype=np.float64)
    return np.interp(raw_logits, xs, ys)


def fit_single_best_calibrator_oof(
    raw_oof: np.ndarray, y_true: np.ndarray, folds: np.ndarray
) -> tuple[np.ndarray, dict[str, Any], float, float, list[dict[str, Any]], str]:
    """Select Platt OR Isotonic strictly out-of-fold; export ONLY the chosen calibrator at full float precision."""
    platt_oof = np.zeros_like(raw_oof, dtype=np.float64)
    iso_oof = np.zeros_like(raw_oof, dtype=np.float64)
    for f in np.unique(folds):
        tr, va = folds != f, folds == f
        lr = LogisticRegression(C=1e6)
        lr.fit(raw_oof[tr].reshape(-1, 1), y_true[tr])
        platt_oof[va] = lr.predict_proba(raw_oof[va].reshape(-1, 1))[:, 1]
        iso = IsotonicRegression(y_min=0.001, y_max=0.999, out_of_bounds="clip")
        iso.fit(raw_oof[tr], y_true[tr])
        iso_oof[va] = iso.predict(raw_oof[va])

    b_platt = float(brier_score_loss(y_true, platt_oof))
    b_iso = float(brier_score_loss(y_true, iso_oof))
    e_platt, rel_platt = compute_ece15(y_true, platt_oof)
    e_iso, rel_iso = compute_ece15(y_true, iso_oof)

    if b_platt <= b_iso:
        lr_full = LogisticRegression(C=1e6).fit(raw_oof.reshape(-1, 1), y_true)
        cal = {
            "kind": "platt",
            "a": float(lr_full.coef_[0, 0]),
            "b": float(lr_full.intercept_[0]),
        }
        return platt_oof, cal, b_platt, e_platt, rel_platt, "platt"
    iso_full = IsotonicRegression(y_min=0.001, y_max=0.999, out_of_bounds="clip").fit(raw_oof, y_true)
    cal = {
        "kind": "isotonic",
        "x": [float(v) for v in iso_full.X_thresholds_],
        "y": [float(v) for v in iso_full.y_thresholds_],
    }
    return iso_oof, cal, b_iso, e_iso, rel_iso, "isotonic"


def load_npz_aligned(path: Path, ids: np.ndarray, key: str | None = None) -> np.ndarray:
    d = np.load(path, allow_pickle=False)
    k = key
    if k is None:
        for cand in ("embeddings", "emb", "features"):
            if cand in d.files:
                k = cand
                break
    arr = d[k].astype(np.float32)
    src_ids = d["ids"]
    idx_map = {str(s): i for i, s in enumerate(src_ids)}
    fill = np.nan if k == "features" else 0.0
    out = np.full((len(ids), arr.shape[1]), fill, dtype=np.float32)
    for row_i, pid in enumerate(ids):
        j = idx_map.get(str(pid))
        if j is not None:
            out[row_i] = arr[j]
    return out


def impute_canvas_pair(
    raw_canvas: np.ndarray, tr_mask: np.ndarray, va_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fold-isolated Canvas-12 median imputation (medians computed STRICTLY on tr_mask only!)."""
    med = np.nanmedian(raw_canvas[tr_mask], axis=0).astype(np.float64)
    c_tr = np.where(np.isnan(raw_canvas[tr_mask]), med[None, :], raw_canvas[tr_mask]).astype(np.float64)
    c_va = np.where(np.isnan(raw_canvas[va_mask]), med[None, :], raw_canvas[va_mask]).astype(np.float64)
    return c_tr, c_va, med


def parse_adoption_full(
    root: Path, dosm_csv: Path, emb_dir: Path
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Return raw dataframe, browser_16 df, raw canvas12 array (with NaNs intact for fold-isolated imputation), and extra tabular df."""
    adopt = root / "petfinder-adoption-prediction"
    df = pd.read_csv(adopt / "train/train.csv")
    states = pd.read_csv(adopt / "state_labels.csv")
    dosm = pd.read_csv(dosm_csv)

    state_map = dict(zip(states["StateID"], states["StateName"]))
    df["state_name"] = df["State"].map(state_map)
    dosm_map = dosm.set_index("state_name")[["income_median_rm", "population_thousands"]].to_dict(orient="index")
    df["state_income_median_rm"] = df["state_name"].map(lambda s: dosm_map.get(s, {}).get("income_median_rm", 7386.0))
    df["state_population_thousands"] = df["state_name"].map(lambda s: dosm_map.get(s, {}).get("population_thousands", 2000.0))

    browser = pd.DataFrame({
        "type": np.where(df["Type"] == 2, 1.0, 2.0).astype(np.float64),
        "age_years": (df["Age"].fillna(0).clip(0, 240) / 12.0).astype(np.float64),
        "gender": df["Gender"].fillna(1).astype(np.float64),
        "is_neutered": (df["Sterilized"] == 1).astype(np.float64),
        "vaccinated": (df["Vaccinated"] == 1).astype(np.float64),
        "dewormed": (df["Dewormed"] == 1).astype(np.float64),
        "health_score": df["Health"].map({1: 3.0, 2: 2.0, 3: 1.0, 0: 2.0}).fillna(2.0).astype(np.float64),
        "fur_length": df["FurLength"].fillna(0).astype(np.float64),
        "maturity_size": df["MaturitySize"].fillna(0).astype(np.float64),
        "photo_amt": df["PhotoAmt"].fillna(0).clip(0, 30).astype(np.float64),
        "video_amt": df["VideoAmt"].fillna(0).clip(0, 10).astype(np.float64),
        "description_len": df["Description"].fillna("").str.len().astype(np.float64),
        "fee_rm": df["Fee"].fillna(0).clip(0, 3000).astype(np.float64),
        "quantity": df["Quantity"].fillna(1).clip(1, 20).astype(np.float64),
        "state_income_median_rm": df["state_income_median_rm"].astype(np.float64),
        "state_population_thousands": df["state_population_thousands"].astype(np.float64),
    })

    canvas12_raw = load_npz_aligned(emb_dir / "adopt_canvas12.npz", df["PetID"].values, key="features").astype(np.float64)

    sent_dir = adopt / "train_sentiment"
    meta_dir = adopt / "train_metadata"
    n = len(df)
    sent_score = np.zeros(n)
    sent_mag = np.zeros(n)
    has_sent = np.zeros(n)
    lang_en = np.zeros(n)
    n_entities = np.zeros(n)
    vis_top_score = np.zeros(n)
    vis_n_labels = np.zeros(n)
    vis_color_score = np.zeros(n)
    vis_color_frac = np.zeros(n)
    vis_crop_conf = np.zeros(n)
    vis_crop_imp = np.zeros(n)
    for idx, pid in enumerate(df["PetID"].values):
        sp = sent_dir / f"{pid}.json"
        if sp.exists():
            try:
                js = json.loads(sp.read_text(encoding="utf-8", errors="ignore"))
                ds = js.get("documentSentiment", {})
                sent_score[idx] = float(ds.get("score", 0.0))
                sent_mag[idx] = float(ds.get("magnitude", 0.0))
                has_sent[idx] = 1.0
                lang_en[idx] = 1.0 if js.get("language") == "en" else 0.0
                n_entities[idx] = float(len(js.get("entities", [])))
            except Exception:
                pass
        mp = meta_dir / f"{pid}-1.json"
        if mp.exists():
            try:
                jm = json.loads(mp.read_text(encoding="utf-8", errors="ignore"))
                la = jm.get("labelAnnotations", [])
                if la:
                    vis_top_score[idx] = float(la[0].get("score", 0.0))
                    vis_n_labels[idx] = float(len(la))
                cols = jm.get("imagePropertiesAnnotation", {}).get("dominantColors", {}).get("colors", [])
                if cols:
                    vis_color_score[idx] = float(cols[0].get("score", 0.0))
                    vis_color_frac[idx] = float(cols[0].get("pixelFraction", 0.0))
                ch = jm.get("cropHintsAnnotation", {}).get("cropHints", [])
                if ch:
                    vis_crop_conf[idx] = float(ch[0].get("confidence", 0.0))
                    vis_crop_imp[idx] = float(ch[0].get("importanceFraction", 0.0))
            except Exception:
                pass

    desc = df["Description"].fillna("").astype(str)
    extra = pd.DataFrame({
        "breed1": df["Breed1"].fillna(0).astype(np.float64),
        "breed2": df["Breed2"].fillna(0).astype(np.float64),
        "is_mixed": ((df["Breed1"] == 307) | (df["Breed2"] > 0)).astype(np.float64),
        "has_name": (~df["Name"].fillna("").str.strip().str.lower().isin(["", "no name", "noname", "unnamed"])).astype(np.float64),
        "name_len": df["Name"].fillna("").str.len().astype(np.float64),
        "color1": df["Color1"].fillna(0).astype(np.float64),
        "color2": df["Color2"].fillna(0).astype(np.float64),
        "color3": df["Color3"].fillna(0).astype(np.float64),
        "n_colors": ((df["Color1"] > 0).astype(int) + (df["Color2"] > 0).astype(int) + (df["Color3"] > 0).astype(int)).astype(np.float64),
        "med_ready_sum": (browser["vaccinated"] + browser["dewormed"] + browser["is_neutered"]).astype(np.float64),
        "log_age": np.log1p(df["Age"].fillna(0).clip(0, 240)).astype(np.float64),
        "log_fee": np.log1p(df["Fee"].fillna(0).clip(0, 3000)).astype(np.float64),
        "is_free": (df["Fee"].fillna(0) == 0).astype(np.float64),
        "photo_per_pet": (browser["photo_amt"] / browser["quantity"].clip(1)).astype(np.float64),
        "desc_words": desc.str.split().str.len().astype(np.float64),
        "desc_exclam": desc.str.count("!").astype(np.float64),
        "desc_digits": desc.str.count(r"\d").astype(np.float64),
        "desc_upper_ratio": desc.map(lambda s: sum(1 for c in s if c.isupper()) / max(len(s), 1)).astype(np.float64),
        "sent_score": sent_score,
        "sent_mag": sent_mag,
        "has_sent": has_sent,
        "lang_en": lang_en,
        "n_entities": n_entities,
        "vis_top_score": vis_top_score,
        "vis_n_labels": vis_n_labels,
        "vis_color_score": vis_color_score,
        "vis_color_frac": vis_color_frac,
        "vis_crop_conf": vis_crop_conf,
        "vis_crop_imp": vis_crop_imp,
    })

    return df, browser, canvas12_raw, extra


def build_fold_multimodal_features(
    tr_mask: np.ndarray,
    va_mask: np.ndarray,
    X_b16: np.ndarray,
    canvas12_raw: np.ndarray,
    X_extra: np.ndarray,
    y_bin: np.ndarray,
    y_ord: np.ndarray,
    groups: np.ndarray,
    desc_texts: np.ndarray,
    emb_cn: np.ndarray,
    emb_sw: np.ndarray,
    emb_dv: np.ndarray,
    emb_sg: np.ndarray,
    emb_e5: np.ndarray,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Build multimodal features STRICTLY from tr_mask only (including Canvas-12 median imputation!)."""
    tr_idx = np.where(tr_mask)[0]
    va_idx = np.where(va_mask)[0]

    c_tr, c_va, _ = impute_canvas_pair(canvas12_raw, tr_mask, va_mask)
    Xtr_tab = np.hstack([X_b16[tr_idx], c_tr, X_extra[tr_idx]]).astype(np.float32)
    Xva_tab = np.hstack([X_b16[va_idx], c_va, X_extra[va_idx]]).astype(np.float32)

    igkf = StratifiedGroupKFold(n_splits=4)
    inner_splits = list(igkf.split(tr_idx, y_ord[tr_idx], groups[tr_idx]))

    def ridge_proj(E: np.ndarray, y_target: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
        tr_oof = np.zeros(len(tr_idx), dtype=np.float32)
        for itr, iva in inner_splits:
            m = Ridge(alpha=alpha)
            m.fit(E[tr_idx[itr]], y_target[tr_idx[itr]])
            tr_oof[iva] = m.predict(E[tr_idx[iva]])
        m_full = Ridge(alpha=alpha)
        m_full.fit(E[tr_idx], y_target[tr_idx])
        va_pred = m_full.predict(E[va_idx]).astype(np.float32)
        return tr_oof.reshape(-1, 1), va_pred.reshape(-1, 1)

    p_cn = ridge_proj(emb_cn, y_bin.astype(np.float64), 150.0)
    p_sw = ridge_proj(emb_sw, y_bin.astype(np.float64), 150.0)
    p_dv = ridge_proj(emb_dv, y_bin.astype(np.float64), 100.0)
    p_sg = ridge_proj(emb_sg, y_bin.astype(np.float64), 100.0)
    p_e5 = ridge_proj(emb_e5, y_bin.astype(np.float64), 50.0)
    V_all = np.hstack([emb_cn, emb_sw, emb_dv, emb_sg])
    p_vo = ridge_proj(V_all, y_ord.astype(np.float64), 400.0)
    p_eo = ridge_proj(emb_e5, y_ord.astype(np.float64), 50.0)

    vec = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), min_df=3)
    Xtr_tf = vec.fit_transform(desc_texts[tr_idx])
    Xva_tf = vec.transform(desc_texts[va_idx])
    svd_tf = TruncatedSVD(n_components=20, random_state=seed)
    tr_tf, va_tf = svd_tf.fit_transform(Xtr_tf).astype(np.float32), svd_tf.transform(Xva_tf).astype(np.float32)

    svd_v = TruncatedSVD(n_components=28, random_state=seed)
    tr_v, va_v = svd_v.fit_transform(V_all[tr_idx]).astype(np.float32), svd_v.transform(V_all[va_idx]).astype(np.float32)

    svd_e = TruncatedSVD(n_components=16, random_state=seed)
    tr_e, va_e = svd_e.fit_transform(emb_e5[tr_idx]).astype(np.float32), svd_e.transform(emb_e5[va_idx]).astype(np.float32)

    Xtr_full = np.hstack([Xtr_tab, p_cn[0], p_sw[0], p_dv[0], p_sg[0], p_e5[0], p_vo[0], p_eo[0], tr_tf, tr_v, tr_e]).astype(np.float32)
    Xva_full = np.hstack([Xva_tab, p_cn[1], p_sw[1], p_dv[1], p_sg[1], p_e5[1], p_vo[1], p_eo[1], va_tf, va_v, va_e]).astype(np.float32)
    return Xtr_full, Xva_full


def fit_4family_teachers(Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    m_lgb = lgb.LGBMClassifier(
        n_estimators=450, learning_rate=0.025, num_leaves=31,
        subsample=0.8, colsample_bytree=0.55, min_child_samples=35,
        reg_alpha=1.5, reg_lambda=4.0, random_state=seed, n_jobs=8, verbose=-1,
    )
    m_lgb.fit(Xtr, ytr)
    p_lgb = m_lgb.predict(Xva, raw_score=True)

    m_xgb = xgb.XGBClassifier(
        n_estimators=450, learning_rate=0.025, max_depth=5,
        subsample=0.8, colsample_bytree=0.5, min_child_weight=25,
        reg_alpha=1.5, reg_lambda=5.0, tree_method="hist",
        random_state=seed, n_jobs=8, eval_metric="logloss",
    )
    m_xgb.fit(Xtr, ytr)
    p_xgb = m_xgb.predict(Xva, output_margin=True)

    m_cat = CatBoostClassifier(
        iterations=650, learning_rate=0.03, depth=6, l2_leaf_reg=6.0,
        random_seed=seed, thread_count=8, verbose=0,
    )
    m_cat.fit(Xtr, ytr)
    p_cat = m_cat.predict(Xva, prediction_type="RawFormulaVal")

    sc = StandardScaler()
    Xtr_s = np.clip(sc.fit_transform(Xtr), -6.0, 6.0)
    Xva_s = np.clip(sc.transform(Xva), -6.0, 6.0)
    m_mlp = MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1.5, learning_rate_init=1e-3, max_iter=35, early_stopping=True, random_state=seed)
    m_mlp.fit(Xtr_s, ytr)
    p_mlp = logit(m_mlp.predict_proba(Xva_s)[:, 1])

    return {"lgb": p_lgb, "xgb": p_xgb, "cat": p_cat, "mlp": p_mlp}


def compute_strict_inner_teacher_targets(
    tr_mask: np.ndarray,
    X_b16: np.ndarray,
    canvas12_raw: np.ndarray,
    X_extra: np.ndarray,
    y_bin: np.ndarray,
    y_ord: np.ndarray,
    groups: np.ndarray,
    desc_texts: np.ndarray,
    emb_cn: np.ndarray,
    emb_sw: np.ndarray,
    emb_dv: np.ndarray,
    emb_sg: np.ndarray,
    emb_e5: np.ndarray,
    seed: int = 42,
) -> np.ndarray:
    """Strictly nested inner 4-fold StratifiedGroupKFold Teacher OOF inside tr_mask ONLY!"""
    tr_idx = np.where(tr_mask)[0]
    igkf = StratifiedGroupKFold(n_splits=4)
    inner_preds = {k: np.zeros(len(tr_idx), dtype=np.float64) for k in ("lgb", "xgb", "cat", "mlp")}
    inner_fold_id = np.zeros(len(tr_idx), dtype=np.int32)

    for inf, (itr, iva) in enumerate(igkf.split(tr_idx, y_ord[tr_idx], groups[tr_idx])):
        assert len(set(groups[tr_idx[itr]]).intersection(set(groups[tr_idx[iva]]))) == 0, "INNER LEAKAGE!"
        inner_fold_id[iva] = inf
        sub_tr_mask = np.zeros(len(y_bin), dtype=bool)
        sub_va_mask = np.zeros(len(y_bin), dtype=bool)
        sub_tr_mask[tr_idx[itr]] = True
        sub_va_mask[tr_idx[iva]] = True

        Xtr_i, Xva_i = build_fold_multimodal_features(
            sub_tr_mask, sub_va_mask, X_b16, canvas12_raw, X_extra,
            y_bin, y_ord, groups, desc_texts, emb_cn, emb_sw, emb_dv, emb_sg, emb_e5, seed=seed + inf
        )
        preds = fit_4family_teachers(Xtr_i, y_bin[sub_tr_mask], Xva_i, seed=seed + inf)
        for k in inner_preds:
            inner_preds[k][iva] = preds[k]

    M = np.column_stack([inner_preds["lgb"], inner_preds["xgb"], inner_preds["cat"], inner_preds["mlp"]])
    y_tr = y_bin[tr_idx]
    nested_teacher_oof = np.zeros(len(tr_idx), dtype=np.float64)
    for inf in range(4):
        m_tr = inner_fold_id != inf
        m_va = inner_fold_id == inf
        meta = LogisticRegression(C=0.5)
        meta.fit(M[m_tr], y_tr[m_tr])
        nested_teacher_oof[m_va] = meta.decision_function(M[m_va])
    return nested_teacher_oof


def export_gbdt_artifact_full_precision(
    clf: Any,
    feature_names: list[str],
    calibrator: dict[str, Any],
    nested_cv_metrics: dict[str, Any],
    holdout_metrics: dict[str, Any] | None,
    reliability: list[dict[str, Any]],
    out_path: Path,
    model_note: str,
    canvas_medians: list[float] | None = None,
) -> dict[str, Any]:
    """Export GBDT at FULL IEEE-754 float precision with node cover for exact Lundberg TreeSHAP
    and ONLY the single selected calibrator (Platt OR Isotonic).
    Node layout: [feature, threshold, left, right, missing, leaf_value, cover]
    """
    if hasattr(clf.init_, "class_prior_"):
        p0 = float(clf.init_.class_prior_[1])
        base_value = float(math.log(p0 / (1.0 - p0)))
    else:
        base_value = float(np.asarray(clf.init_.constant_).ravel()[0])
    lr = float(clf.learning_rate)
    trees = []
    for est_arr in clf.estimators_:
        t = est_arr[0].tree_
        nodes = []
        for i in range(t.node_count):
            left = int(t.children_left[i])
            right = int(t.children_right[i])
            cover = float(t.weighted_n_node_samples[i])
            if left == right:
                nodes.append([-1, 0.0, -1, -1, -1, float(t.value[i, 0, 0] * lr), cover])
            else:
                miss = left if t.weighted_n_node_samples[left] >= t.weighted_n_node_samples[right] else right
                nodes.append([int(t.feature[i]), float(t.threshold[i]), left, right, miss, 0.0, cover])
        trees.append({"nodes": nodes})

    artifact: dict[str, Any] = {
        "schema_version": "vetdana-gbdt-v2.2-treeshap-full-ieee754",
        "model_status": "REAL_PETFINDER_TRAINED",
        "eval_tag": "REAL",
        "nested_validation": True,
        "deployed_matches_evaluated": True,
        "precision": "ieee754_float64_full",
        "treeshap_algorithm": "lundberg_exact_path_dependent",
        "model_note": model_note,
        "target": "adoption_speed_4_over_100d",
        "feature_names": feature_names,
        "base_value": base_value,
        "base_score": base_value,
        "learning_rate": lr,
        "n_trees": len(trees),
        "trees": trees,
        "calibration": calibrator,
        "oof_metrics_real": nested_cv_metrics,
        "reliability_bins_15": reliability,
    }
    if holdout_metrics is not None:
        artifact["deployed_holdout_metrics_real"] = holdout_metrics
    if canvas_medians is not None:
        artifact["canvas12_medians"] = [float(x) for x in canvas_medians]
    out_path.write_text(json.dumps(artifact, separators=(",", ":")), encoding="utf-8")
    return artifact


def run_node_scorer_batch(
    scorer_mjs: Path,
    artifact_path: Path,
    feature_names: list[str],
    X: np.ndarray,
    with_shap: bool = False,
) -> dict[str, Any]:
    """Load the EXACT exported JSON artifact into production web_engine/vetdana_scorer.mjs via Node.js."""
    node_bin = shutil.which("node")
    assert node_bin is not None, "node binary required on HP to verify reloaded JSON artifact!"
    rows = [[None if (isinstance(v, float) and math.isnan(v)) else float(v) for v in row] for row in X]
    with tempfile.TemporaryDirectory() as td:
        inp_p = Path(td) / "inputs.json"
        out_p = Path(td) / "outputs.json"
        scr_p = Path(td) / "run.mjs"
        inp_p.write_text(json.dumps(rows), encoding="utf-8")
        scr_p.write_text(
            f"import fs from 'fs';\n"
            f"import {{ loadArtifact, predict }} from {json.dumps(scorer_mjs.resolve().as_uri())};\n"
            f"const art = loadArtifact(JSON.parse(fs.readFileSync({json.dumps(str(artifact_path.resolve()))}, 'utf8')));\n"
            f"const rows = JSON.parse(fs.readFileSync({json.dumps(str(inp_p))}, 'utf8'));\n"
            f"const raw_logits = [];\n"
            f"const probs = [];\n"
            f"const shaps = [];\n"
            f"const bases = [];\n"
            f"for (const r of rows) {{\n"
            f"  const vec = r.map(v => v === null ? Number.NaN : v);\n"
            f"  const p = predict(art, vec);\n"
            f"  raw_logits.push(p.raw_logit);\n"
            f"  probs.push(p.prob_calibrated);\n"
            f"  if ({'true' if with_shap else 'false'}) {{\n"
            f"    bases.push(p.expected_value);\n"
            f"    shaps.push(p.contribs);\n"
            f"  }}\n"
            f"}}\n"
            f"fs.writeFileSync({json.dumps(str(out_p))}, JSON.stringify({{ raw_logits, probs, bases, shaps, node_version: process.version }}));\n",
            encoding="utf-8",
        )
        res = subprocess.run([node_bin, str(scr_p)], capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Node scorer failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
        return json.loads(out_p.read_text(encoding="utf-8"))


def compute_phash64_uint64(img_path: Path) -> int:
    with Image.open(img_path) as im:
        gray = im.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
        px = np.asarray(gray, dtype=np.float64)
    idx = np.arange(32)
    M = np.cos(np.pi * (2 * idx[:, None] + 1) * idx[None, :] / 64.0)
    M[0] *= math.sqrt(1.0 / 32.0)
    M[1:] *= math.sqrt(2.0 / 32.0)
    dct = (M @ px @ M.T)[:8, :8]
    dct_ac = np.roll(np.roll(dct, -1, 0), -1, 1)
    bits = (dct_ac > dct_ac.mean()).ravel()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def cluster_paw_duplicates_exhaustive(
    paw_ids: np.ndarray, paw_img_dir: Path, max_hamming: int = 6
) -> tuple[np.ndarray, dict[str, int]]:
    """100% EXHAUSTIVE all-pairs Hamming <= max_hamming clustering via Union-Find.

    Fixes Audit #4 & #5:
      - Tracks valid_mask explicitly: missing images NEVER receive hash=0 and NEVER merge with anything.
      - Evaluates EVERY pair (i < j) among all valid images with exact 64-bit Hamming distance <= 6.
    """
    n = len(paw_ids)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    hashes = np.zeros(n, dtype=np.uint64)
    valid_mask = np.zeros(n, dtype=bool)
    for i, pid in enumerate(paw_ids):
        fp = paw_img_dir / f"{pid}.jpg"
        if fp.exists():
            hashes[i] = np.uint64(compute_phash64_uint64(fp))
            valid_mask[i] = True

    valid_idx = np.where(valid_mask)[0]
    n_valid = len(valid_idx)
    n_missing = int(n - n_valid)
    v_bytes = hashes[valid_idx].view(np.uint8).reshape(n_valid, 8)

    n_pairs = 0
    chunk = 256
    for i0 in range(0, n_valid, chunk):
        i1 = min(i0 + chunk, n_valid)
        # Compare rows [i0:i1] against rows [i0:n_valid] (upper triangle only)
        xor = v_bytes[i0:i1, None, :] ^ v_bytes[None, i0:n_valid, :]
        dist = POPCOUNT_U8[xor].sum(axis=2)
        rows_loc, cols_loc = np.where(dist <= max_hamming)
        for rl, cl in zip(rows_loc.tolist(), cols_loc.tolist()):
            ga = i0 + rl
            gb = i0 + cl
            if ga < gb:
                n_pairs += 1
                union(int(valid_idx[ga]), int(valid_idx[gb]))

    groups = np.array([find(i) for i in range(n)], dtype=np.int32)
    n_clusters = int(len(np.unique(groups)))
    stats = {
        "n_total": int(n),
        "n_valid_images": int(n_valid),
        "n_missing_images": n_missing,
        "max_hamming_exhaustive": int(max_hamming),
        "n_pairs_le_threshold": int(n_pairs),
        "n_unique_groups": n_clusters,
        "n_duplicate_links_grouped": int(n - n_clusters),
    }
    return groups, stats


def run_pawpularity_v2_nested(root: Path, emb_dir: Path, overlap_ids_path: Path) -> dict[str, Any]:
    """STRICT nested alpha selection + EXHAUSTIVE pHash Hamming<=6 duplicate-grouped StratifiedGroupKFold(5)."""
    paw_dir = root / "petfinder-pawpularity-score"
    paw = pd.read_csv(paw_dir / "train.csv")
    y = paw["Pawpularity"].values.astype(np.float64)
    ids = paw["Id"].values
    overlap_set = set(json.loads(overlap_ids_path.read_text(encoding="utf-8")))
    is_overlap = np.array([str(i) in overlap_set for i in ids], dtype=bool)
    meta_cols = ["Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory", "Group", "Collage", "Human", "Occlusion", "Info", "Blur"]
    X_meta = paw[meta_cols].values.astype(np.float32)

    groups, dup_stats = cluster_paw_duplicates_exhaustive(ids, paw_dir / "train", max_hamming=6)
    print(
        f"  [Paw] EXHAUSTIVE Hamming<=6 clustering: {dup_stats['n_valid_images']}/{dup_stats['n_total']} valid "
        f"(missing={dup_stats['n_missing_images']}) -> {dup_stats['n_unique_groups']} groups "
        f"({dup_stats['n_pairs_le_threshold']} pairs <=6, {dup_stats['n_duplicate_links_grouped']} links protected)",
        flush=True,
    )

    emb_cn = load_npz_aligned(emb_dir / "paw_convnext_small.npz", ids)
    emb_sw = load_npz_aligned(emb_dir / "paw_swin_s.npz", ids)
    emb_mn = load_npz_aligned(emb_dir / "paw_mobilenet_v3_small.npz", ids)
    emb_dv = load_npz_aligned(emb_dir / "paw_dinov2_base.npz", ids)
    emb_sg = load_npz_aligned(emb_dir / "paw_siglip_base.npz", ids)
    can12_raw = load_npz_aligned(emb_dir / "paw_canvas12.npz", ids, key="features").astype(np.float64)

    bins = pd.qcut(y, q=10, labels=False, duplicates="drop")
    sgkf = StratifiedGroupKFold(n_splits=5)
    folds = np.zeros(len(ids), dtype=np.int32)
    for f, (tr, va) in enumerate(sgkf.split(X_meta, bins, groups)):
        assert len(set(groups[tr]).intersection(set(groups[va]))) == 0, "PAW DUPLICATE LEAKAGE!"
        folds[va] = f

    baseline_rmse = float(np.sqrt(mean_squared_error(y, np.full_like(y, y.mean()))))

    def nested_ridge_oof(X: np.ndarray, alphas=(10.0, 25.0, 60.0, 150.0, 400.0)) -> tuple[np.ndarray, list[float]]:
        oof = np.zeros(len(y), dtype=np.float64)
        chosen_alphas: list[float] = []
        for f in range(5):
            tr, va = folds != f, folds == f
            tr_idx = np.where(tr)[0]
            igkf = StratifiedGroupKFold(n_splits=3)
            inner_splits = list(igkf.split(tr_idx, bins[tr_idx], groups[tr_idx]))
            best_a, best_r = alphas[0], 1e9
            for a in alphas:
                ioof = np.zeros(len(tr_idx), dtype=np.float64)
                for itr, iva in inner_splits:
                    m = Ridge(alpha=a)
                    m.fit(X[tr_idx[itr]], y[tr_idx[itr]])
                    ioof[iva] = np.clip(m.predict(X[tr_idx[iva]]), 1.0, 100.0)
                r = float(np.sqrt(mean_squared_error(y[tr_idx], ioof)))
                if r < best_r:
                    best_r, best_a = r, a
            chosen_alphas.append(float(best_a))
            m_full = Ridge(alpha=best_a)
            m_full.fit(X[tr], y[tr])
            oof[va] = np.clip(m_full.predict(X[va]), 1.0, 100.0)
        return oof, chosen_alphas

    configs = {
        "metadata_12_only_ridge": X_meta,
        "browser_canvas12_only_gbdt": "CANVAS12_GBDT",
        "student_mobilenet_v3_small_ridge": np.hstack([emb_mn, X_meta]),
        "teacher_convnext_s_ridge": np.hstack([emb_cn, X_meta]),
        "teacher_swin_s_ridge": np.hstack([emb_sw, X_meta]),
        "teacher_dinov2_base_ridge": np.hstack([emb_dv, X_meta]),
        "teacher_siglip_base_ridge": np.hstack([emb_sg, X_meta]),
    }

    out = {
        "eval_tag": "REAL",
        "nested_hyperparameter_cv": True,
        "phash_duplicate_groups_protected": True,
        "phash_exhaustive_all_pairs": True,
        "phash_hamming_threshold": 6,
        "duplicate_clustering_stats": dup_stats,
        "n_duplicate_links_grouped": dup_stats["n_duplicate_links_grouped"],
        "n_total": int(len(y)),
        "n_overlap_2019_le6": int(is_overlap.sum()),
        "n_no_overlap_2019": int((~is_overlap).sum()),
        "baseline_mean_rmse": round(baseline_rmse, 4),
        "models": {},
    }

    for name, X in configs.items():
        if isinstance(X, str) and X == "CANVAS12_GBDT":
            oof = np.zeros(len(y), dtype=np.float64)
            for f in range(5):
                tr, va = folds != f, folds == f
                c_tr, c_va, _ = impute_canvas_pair(can12_raw, tr, va)
                g = GradientBoostingRegressor(n_estimators=100, max_depth=3, learning_rate=0.04, subsample=0.8, random_state=42)
                g.fit(c_tr, y[tr])
                oof[va] = np.clip(g.predict(c_va), 1.0, 100.0)
            calphas = None
        else:
            oof, calphas = nested_ridge_oof(X)
        r_all = float(np.sqrt(mean_squared_error(y, oof)))
        r_no = float(np.sqrt(mean_squared_error(y[~is_overlap], oof[~is_overlap])))
        r_ov = float(np.sqrt(mean_squared_error(y[is_overlap], oof[is_overlap])))
        sp_no = float(spearmanr(y[~is_overlap], oof[~is_overlap]).statistic)
        out["models"][name] = {
            "rmse_all": round(r_all, 4),
            "rmse_no_overlap_2019": round(r_no, 4),
            "rmse_overlap_2019": round(r_ov, 4),
            "spearman_unseen": round(sp_no, 4),
            "gain_vs_baseline": round(baseline_rmse - r_all, 4),
            "nested_fold_alphas": calphas,
        }
        print(f"  [Paw-Nested/{name}] RMSE all={r_all:.3f} | unseen={r_no:.3f} | overlap={r_ov:.3f} | rho={sp_no:.3f}", flush=True)

    X4 = [
        np.hstack([emb_cn, X_meta]),
        np.hstack([emb_sw, X_meta]),
        np.hstack([emb_dv, X_meta]),
        np.hstack([emb_sg, X_meta]),
    ]
    oof_stacked = np.zeros(len(y), dtype=np.float64)
    for f in range(5):
        tr, va = folds != f, folds == f
        tr_idx = np.where(tr)[0]
        va_idx = np.where(va)[0]
        igkf = StratifiedGroupKFold(n_splits=3)
        inner_splits = list(igkf.split(tr_idx, bins[tr_idx], groups[tr_idx]))
        M_tr = np.zeros((len(tr_idx), 4), dtype=np.float64)
        M_va = np.zeros((len(va_idx), 4), dtype=np.float64)
        for bi, Xb in enumerate(X4):
            for itr, iva in inner_splits:
                m = Ridge(alpha=40.0).fit(Xb[tr_idx[itr]], y[tr_idx[itr]])
                M_tr[iva, bi] = np.clip(m.predict(Xb[tr_idx[iva]]), 1.0, 100.0)
            m_full = Ridge(alpha=40.0).fit(Xb[tr_idx], y[tr_idx])
            M_va[:, bi] = np.clip(m_full.predict(Xb[va_idx]), 1.0, 100.0)
        meta = Ridge(alpha=50.0).fit(M_tr, y[tr_idx])
        oof_stacked[va_idx] = np.clip(meta.predict(M_va), 1.0, 100.0)

    r_all = float(np.sqrt(mean_squared_error(y, oof_stacked)))
    r_no = float(np.sqrt(mean_squared_error(y[~is_overlap], oof_stacked[~is_overlap])))
    r_ov = float(np.sqrt(mean_squared_error(y[is_overlap], oof_stacked[is_overlap])))
    sp_no = float(spearmanr(y[~is_overlap], oof_stacked[~is_overlap]).statistic)
    out["models"]["teacher_4backbone_stacked_ridge"] = {
        "rmse_all": round(r_all, 4),
        "rmse_no_overlap_2019": round(r_no, 4),
        "rmse_overlap_2019": round(r_ov, 4),
        "spearman_unseen": round(sp_no, 4),
        "gain_vs_baseline": round(baseline_rmse - r_all, 4),
    }
    print(f"  [Paw-Nested/4backbone_stacked] RMSE all={r_all:.3f} | unseen={r_no:.3f} | overlap={r_ov:.3f} | rho={sp_no:.3f}", flush=True)
    return out


def compute_malaysia_discoveries(df: pd.DataFrame, browser_df: pd.DataFrame, y_bin: np.ndarray, p_student: np.ndarray, dosm_csv: Path) -> dict[str, Any]:
    def rate_ci(mask: np.ndarray) -> dict[str, Any]:
        n = int(mask.sum())
        if n == 0:
            return {"n": 0, "rate_over_100d": None, "ci95": [None, None]}
        r = float(y_bin[mask].mean())
        se = math.sqrt(max(r * (1.0 - r), 1e-9) / n)
        return {"n": n, "rate_over_100d": round(r, 4), "ci95": [round(max(0.0, r - 1.96 * se), 4), round(min(1.0, r + 1.96 * se), 4)]}

    is_cat = df["Type"].values == 2
    is_dog = df["Type"].values == 1

    photo_buckets = [
        ("0 photos", browser_df["photo_amt"].values == 0),
        ("1 photo", browser_df["photo_amt"].values == 1),
        ("2 photos", browser_df["photo_amt"].values == 2),
        ("3 photos", browser_df["photo_amt"].values == 3),
        ("4-5 photos", (browser_df["photo_amt"].values >= 4) & (browser_df["photo_amt"].values <= 5)),
        ("6+ photos", browser_df["photo_amt"].values >= 6),
    ]
    photo_curve = [{"bucket": lbl, "all": rate_ci(m), "cats": rate_ci(m & is_cat), "dogs": rate_ci(m & is_dog)} for lbl, m in photo_buckets]

    med_sum = (browser_df["vaccinated"].values + browser_df["dewormed"].values + browser_df["is_neutered"].values).astype(int)
    medical_curve = [
        {"procedures_done": k, "label": ["0 (None)", "1 (Partial)", "2 (Vacc+Deworm)", "3 (Full: Vacc+Deworm+Sterilized)"][k], "all": rate_ci(med_sum == k), "cats": rate_ci((med_sum == k) & is_cat), "dogs": rate_ci((med_sum == k) & is_dog)}
        for k in range(4)
    ]

    fee = browser_df["fee_rm"].values
    fee_curve = [
        {"bucket": lbl, "all": rate_ci(m), "cats": rate_ci(m & is_cat), "dogs": rate_ci(m & is_dog)}
        for lbl, m in [("RM 0 (Free)", fee == 0), ("RM 1-50", (fee > 0) & (fee <= 50)), ("RM 51-150", (fee > 50) & (fee <= 150)), ("RM 151+", fee > 150)]
    ]

    is_black = df["Color1"].values == 1
    is_mixed = (df["Breed1"].values == 307) | (df["Breed2"].values > 0)
    bias_audit = {
        "black_coat_primary": {"all": rate_ci(is_black), "cats": rate_ci(is_black & is_cat), "dogs": rate_ci(is_black & is_dog)},
        "non_black_primary": {"all": rate_ci(~is_black), "cats": rate_ci(~is_black & is_cat), "dogs": rate_ci(~is_black & is_dog)},
        "mixed_kampung_breed": {"all": rate_ci(is_mixed), "cats": rate_ci(is_mixed & is_cat), "dogs": rate_ci(is_mixed & is_dog)},
        "named_single_breed": {"all": rate_ci(~is_mixed), "cats": rate_ci(~is_mixed & is_cat), "dogs": rate_ci(~is_mixed & is_dog)},
    }

    dosm = pd.read_csv(dosm_csv)
    state_rows = []
    total_n = len(df)
    for _, srow in dosm.iterrows():
        sname = str(srow["state_name"])
        m = df["state_name"].values == sname
        cnt = int(m.sum())
        pop_k = float(srow["population_thousands"])
        inc_rm = float(srow["income_median_rm"])
        state_rows.append({
            "state_name": sname,
            "listings": cnt,
            "pct_of_listings": round(100.0 * cnt / total_n, 2),
            "listings_per_100k_pop": round(100.0 * cnt / max(pop_k, 1.0), 2),
            "rate_over_100d": round(float(y_bin[m].mean()), 4) if cnt >= 10 else None,
            "pct_cats": round(100.0 * float(is_cat[m].mean()), 1) if cnt >= 10 else None,
            "income_median_rm": round(inc_rm, 0),
            "population_thousands": round(pop_k, 1),
        })
    state_rows.sort(key=lambda r: r["listings"], reverse=True)

    age_y = browser_df["age_years"].values
    in_kv = df["state_name"].isin(["Selangor", "Kuala Lumpur"]).values
    subgroups = [
        ("Species: Cat", is_cat),
        ("Species: Dog", is_dog),
        ("Age: Kitten/Puppy (<6m)", age_y < 0.5),
        ("Age: Young (6m-2y)", (age_y >= 0.5) & (age_y < 2.0)),
        ("Age: Adult/Senior (2y+)", age_y >= 2.0),
        ("Fee: Free (RM 0)", fee == 0),
        ("Fee: Paid (>RM 0)", fee > 0),
        ("Geo: Klang Valley (Selangor/KL)", in_kv),
        ("Geo: Outside Klang Valley", ~in_kv),
    ]
    fairness = []
    for name, m in subgroups:
        yt, yp = y_bin[m], p_student[m]
        ece_s, _ = compute_ece15(yt, yp)
        fairness.append({
            "subgroup": name,
            "n": int(m.sum()),
            "base_rate_over_100d": round(float(yt.mean()), 4),
            "auc": round(float(roc_auc_score(yt, yp)), 4),
            "brier": round(float(brier_score_loss(yt, yp)), 4),
            "ece15": round(float(ece_s), 4),
        })

    return {
        "eval_tag": "REAL",
        "nested_validation": True,
        "n_total": int(len(df)),
        "photo_saturation_curve": photo_curve,
        "medical_readiness_curve": medical_curve,
        "fee_cliff_curve": fee_curve,
        "coat_and_breed_bias": bias_audit,
        "malaysia_state_equity": state_rows,
        "subgroup_fairness_audit": fairness,
    }


def main() -> None:
    t0 = time.time()
    repo_root = Path(__file__).resolve().parents[1]
    base = Path.home() / "petfinder-vetdana"
    root = base / "data/raw/extracted"
    emb_dir = base / "data/embeddings"
    dosm_csv = repo_root / "data/external/malaysia_state_context.csv"
    scorer_mjs = repo_root / "web_engine/vetdana_scorer.mjs"
    win_path = repo_root / "web_engine/artifacts/risk_model_v2_real.json"
    rep_dir = repo_root / "reports"
    parity_dir = rep_dir / "parity"
    rep_dir.mkdir(parents=True, exist_ok=True)
    parity_dir.mkdir(parents=True, exist_ok=True)
    win_path.parent.mkdir(parents=True, exist_ok=True)

    overlap_ids_path = emb_dir / "paw_overlap_ids_le6.json"
    if not overlap_ids_path.exists():
        overlap_ids_path = base / "reports/paw_overlap_ids_le6.json"
    assert overlap_ids_path.exists(), f"Missing {overlap_ids_path}"

    print("=== [1/7] Loading Adoption + OpenDOSM + Raw Canvas12 (Fold-Isolated) + JSON metadata ===", flush=True)
    df, browser_df, canvas12_raw, extra_df = parse_adoption_full(root, dosm_csv, emb_dir)
    y_bin = (df["AdoptionSpeed"].values == 4).astype(np.int32)
    y_ord = df["AdoptionSpeed"].values.astype(np.int32)
    groups = df["RescuerID"].values
    pet_ids = df["PetID"].values
    desc_texts = df["Description"].fillna("").values

    sgkf = StratifiedGroupKFold(n_splits=5)
    folds = np.zeros(len(df), dtype=np.int32)
    for f, (tr, va) in enumerate(sgkf.split(browser_df, y_ord, groups)):
        assert len(set(groups[tr]).intersection(set(groups[va]))) == 0, "RESCUER_ID LEAKAGE!"
        folds[va] = f
    print(f"Verified 5-fold outer StratifiedGroupKFold: {len(df)} pets, {len(np.unique(groups))} rescuers, 0 overlap.", flush=True)

    print("=== [2/7] Loading 4 GPU Vision Backbones + Multilingual E5 ===", flush=True)
    emb_cn = load_npz_aligned(emb_dir / "adopt_convnext_small.npz", pet_ids)
    emb_sw = load_npz_aligned(emb_dir / "adopt_swin_s.npz", pet_ids)
    emb_dv = load_npz_aligned(emb_dir / "adopt_dinov2_base.npz", pet_ids)
    emb_sg = load_npz_aligned(emb_dir / "adopt_siglip_base.npz", pet_ids)
    emb_e5 = load_npz_aligned(emb_dir / "adopt_e5_multilingual.npz", pet_ids)

    X_b16 = browser_df[BROWSER_16].values.astype(np.float64)
    X_extra = extra_df.values.astype(np.float64)
    teacher_seeds = [42, 101, 2026]

    def score_oof(name: str, raw_oof: np.ndarray, extra: dict[str, Any] | None = None):
        cal_p, cal_obj, brier_c, ece_c, rel_c, cal_name = fit_single_best_calibrator_oof(raw_oof, y_bin, folds)
        auc = float(roc_auc_score(y_bin, cal_p))
        pr = float(average_precision_score(y_bin, cal_p))
        ci = bootstrap_ci(y_bin, cal_p, roc_auc_score, n_boot=1000, seed=42)
        row = {
            "variant": name,
            "eval_tag": "REAL",
            "nested_validation": True,
            "auc_class4": round(auc, 5),
            "auc_95ci": ci,
            "pr_auc_class4": round(pr, 5),
            "brier_calibrated": round(brier_c, 5),
            "ece15_calibrated": round(ece_c, 5),
            "calibrator_chosen": cal_name,
        }
        if extra:
            row.update(extra)
        print(f"  [{name}] AUC={auc:.4f} {ci} | PR-AUC={pr:.4f} | Brier={brier_c:.4f} | ECE15={ece_c:.4f} | cal={cal_name}", flush=True)
        return row, cal_obj, rel_c, cal_p

    print("=== [3/7] Outer 5-Fold 4-Family Teacher Tournament + STRICT INNER-NESTED Distillation Targets ===", flush=True)
    oof_t = {k: np.zeros(len(df), dtype=np.float64) for k in ("lgb", "xgb", "cat", "mlp")}
    strict_inner_targets: dict[int, np.ndarray] = {}
    oof_ord = np.zeros(len(df), dtype=np.float64)

    for f in range(5):
        tf0 = time.time()
        tr, va = folds != f, folds == f
        print(f"  --- Outer Fold {f+1}/5 (tr={tr.sum()}, va={va.sum()}) ---", flush=True)
        Xtr_f, Xva_f = build_fold_multimodal_features(
            tr, va, X_b16, canvas12_raw, X_extra,
            y_bin, y_ord, groups, desc_texts, emb_cn, emb_sw, emb_dv, emb_sg, emb_e5, seed=42 + f
        )
        for sd in teacher_seeds:
            preds = fit_4family_teachers(Xtr_f, y_bin[tr], Xva_f, seed=sd)
            for k in oof_t:
                oof_t[k][va] += preds[k] / len(teacher_seeds)

        m1 = lgb.LGBMRegressor(n_estimators=450, learning_rate=0.025, num_leaves=31, subsample=0.8, colsample_bytree=0.55, min_child_samples=35, reg_lambda=4.0, random_state=42, n_jobs=8, verbose=-1)
        m1.fit(Xtr_f, y_ord[tr])
        m2 = xgb.XGBRegressor(n_estimators=450, learning_rate=0.025, max_depth=5, subsample=0.8, colsample_bytree=0.5, min_child_weight=25, reg_lambda=5.0, tree_method="hist", random_state=42, n_jobs=8)
        m2.fit(Xtr_f, y_ord[tr])
        oof_ord[va] = 0.5 * m1.predict(Xva_f) + 0.5 * m2.predict(Xva_f)

        strict_inner_targets[f] = compute_strict_inner_teacher_targets(
            tr, X_b16, canvas12_raw, X_extra,
            y_bin, y_ord, groups, desc_texts, emb_cn, emb_sw, emb_dv, emb_sg, emb_e5, seed=100 + f * 17
        )
        inner_auc = float(roc_auc_score(y_bin[tr], strict_inner_targets[f]))
        print(f"    Fold {f+1} done in {time.time()-tf0:.1f}s | strict inner-nested teacher AUC on tr={inner_auc:.4f}", flush=True)

    tournament_rows = []
    r_lgb, _, _, _ = score_oof("T1_LightGBM_Multimodal_v2", oof_t["lgb"])
    r_xgb, _, _, _ = score_oof("T2_XGBoost_Multimodal_v2", oof_t["xgb"])
    r_cat, _, _, _ = score_oof("T3_CatBoost_Multimodal_v2", oof_t["cat"])
    r_mlp, _, _, _ = score_oof("T4_NeuralMLP_Multimodal_v2", oof_t["mlp"])
    tournament_rows.extend([r_lgb, r_xgb, r_cat, r_mlp])

    stack_M = np.column_stack([oof_t["lgb"], oof_t["xgb"], oof_t["cat"], oof_t["mlp"]])
    oof_super = np.zeros(len(df), dtype=np.float64)
    meta_weights = []
    for f in range(5):
        tr, va = folds != f, folds == f
        meta = LogisticRegression(C=0.5).fit(stack_M[tr], y_bin[tr])
        meta_weights.append(meta.coef_[0].tolist())
        oof_super[va] = meta.decision_function(stack_M[va])
    r_super, _, _, _ = score_oof(
        "T5_SuperTeacher_4Family_Ensemble",
        oof_super,
        {"meta_weights_lgb_xgb_cat_mlp": [round(float(w), 4) for w in np.mean(meta_weights, axis=0)]},
    )
    pred_ord = np.zeros(len(df), dtype=np.int32)
    for f in range(5):
        tr, va = folds != f, folds == f
        cum = np.cumsum(np.bincount(y_ord[tr], minlength=5) / tr.sum())[:-1]
        pred_ord[va] = np.digitize(oof_ord[va], np.quantile(oof_ord[tr], cum))
    qwk_v2 = float(cohen_kappa_score(y_ord, pred_ord, weights="quadratic"))
    r_super["qwk_5class_train_hist"] = round(qwk_v2, 5)
    tournament_rows.append(r_super)
    print(f"  [SuperTeacher 5-class QWK] {qwk_v2:.4f}", flush=True)

    print("=== [4/7] STRICTLY NESTED 5-Fold Knowledge Distillation Pareto Frontier (Single-Seed Exact Parity) ===", flush=True)
    oof_dir_16 = np.zeros(len(df), dtype=np.float64)
    oof_dir_28 = np.zeros(len(df), dtype=np.float64)
    for f in range(5):
        tr, va = folds != f, folds == f
        c_tr, c_va, _ = impute_canvas_pair(canvas12_raw, tr, va)
        Xtr28 = np.hstack([X_b16[tr], c_tr])
        Xva28 = np.hstack([X_b16[va], c_va])
        m16 = GradientBoostingClassifier(n_estimators=140, max_depth=4, learning_rate=0.05, subsample=0.8, random_state=42)
        m16.fit(X_b16[tr], y_bin[tr])
        oof_dir_16[va] = m16.decision_function(X_b16[va])
        m28 = GradientBoostingClassifier(n_estimators=140, max_depth=4, learning_rate=0.05, subsample=0.8, random_state=42)
        m28.fit(Xtr28, y_bin[tr])
        oof_dir_28[va] = m28.decision_function(Xva28)

    r_dir16, _, _, p_dir16 = score_oof("S0_Direct_Browser_16f_140t", oof_dir_16, {"n_features": 16, "n_trees": 140, "distilled": False, "est_artifact_kb": 124.0})
    r_dir28, _, _, p_dir28 = score_oof("S1_Direct_Browser_28f_Canvas_140t", oof_dir_28, {"n_features": 28, "n_trees": 140, "distilled": False, "est_artifact_kb": 124.0})

    pareto_specs = [
        ("S2_Distilled_16f_140t", False, BROWSER_16, 140, 4, 0.045),
        ("S3_Distilled_16f_260t", False, BROWSER_16, 260, 4, 0.035),
        ("S4_Distilled_28f_Canvas_140t", True, BROWSER_28, 140, 4, 0.045),
        ("S5_Distilled_28f_Canvas_260t", True, BROWSER_28, 260, 4, 0.035),
        ("S6_Distilled_28f_Canvas_380t", True, BROWSER_28, 380, 4, 0.030),
    ]

    pareto_rows = [r_dir16, r_dir28]
    student_store: dict[str, tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], np.ndarray, tuple[Any, ...]]] = {}
    super_auc = float(roc_auc_score(y_bin, oof_super))

    for sname, use_c12, fnames, n_est, max_d, lr in pareto_specs:
        oof_s = np.zeros(len(df), dtype=np.float64)
        for f in range(5):
            tr, va = folds != f, folds == f
            if use_c12:
                c_tr, c_va, _ = impute_canvas_pair(canvas12_raw, tr, va)
                Xtr = np.hstack([X_b16[tr], c_tr])
                Xva = np.hstack([X_b16[va], c_va])
            else:
                Xtr, Xva = X_b16[tr], X_b16[va]
            st = GradientBoostingRegressor(
                n_estimators=n_est, max_depth=max_d, learning_rate=lr,
                subsample=0.8, min_samples_leaf=25, random_state=42,
            )
            st.fit(Xtr, strict_inner_targets[f])
            oof_s[va] = st.predict(Xva)
        retention = round(100.0 * float(roc_auc_score(y_bin, oof_s)) / super_auc, 2)
        est_kb = round(n_est * 1.18, 1)
        row_s, cal_s, rel_s, prob_s = score_oof(
            sname,
            oof_s,
            {"n_features": len(fnames), "n_trees": n_est, "distilled": True, "teacher_retention_pct": retention, "est_artifact_kb": est_kb},
        )
        pareto_rows.append(row_s)
        student_store[sname] = (row_s, cal_s, rel_s, prob_s, (use_c12, fnames, n_est, max_d, lr))

    print("=== [5/7] LOCKED 20% HOLDOUT DEPLOYED-ARTIFACT EVALUATION (Fold 0 NEVER Touched During Fit/Select/Calib!) ===", flush=True)
    # Dev = 80% (folds != 0), Locked Holdout Test = 20% (folds == 0)
    dev_mask = folds != 0
    ho_mask = folds == 0
    assert len(set(groups[dev_mask]).intersection(set(groups[ho_mask]))) == 0, "DEV/HOLDOUT RESCUER LEAKAGE!"
    dev_idx = np.where(dev_mask)[0]
    ho_idx = np.where(ho_mask)[0]
    n_dev_rescuers = int(len(np.unique(groups[dev_mask])))
    n_ho_rescuers = int(len(np.unique(groups[ho_mask])))
    print(f"  Dev={len(dev_idx)} pets ({n_dev_rescuers} rescuers) | Locked Holdout={len(ho_idx)} pets ({n_ho_rescuers} unseen rescuers)", flush=True)

    # Select winning student STRICTLY inside Dev (inner 4-fold StratifiedGroupKFold on dev_idx) — ZERO peeking at ho_mask!
    dev_igkf = StratifiedGroupKFold(n_splits=4)
    dev_inner_folds = np.zeros(len(dev_idx), dtype=np.int32)
    for inf, (itr, iva) in enumerate(dev_igkf.split(dev_idx, y_ord[dev_idx], groups[dev_idx])):
        assert len(set(groups[dev_idx[itr]]).intersection(set(groups[dev_idx[iva]]))) == 0, "DEV INNER LEAKAGE!"
        dev_inner_folds[iva] = inf

    dev_targets = strict_inner_targets[0]  # STRICTLY computed inside dev_mask (folds != 0) ONLY!
    dev_candidates = ["S2_Distilled_16f_140t", "S3_Distilled_16f_260t", "S4_Distilled_28f_Canvas_140t", "S5_Distilled_28f_Canvas_260t"]
    dev_selection_scores: dict[str, dict[str, Any]] = {}
    dev_inner_oof_raw: dict[str, np.ndarray] = {}
    for cname in dev_candidates:
        use_c12, fnames, n_est, max_d, lr = student_store[cname][4]
        ioof = np.zeros(len(dev_idx), dtype=np.float64)
        for inf in range(4):
            itr_loc = dev_inner_folds != inf
            iva_loc = dev_inner_folds == inf
            sub_tr_m = np.zeros(len(df), dtype=bool)
            sub_va_m = np.zeros(len(df), dtype=bool)
            sub_tr_m[dev_idx[itr_loc]] = True
            sub_va_m[dev_idx[iva_loc]] = True
            if use_c12:
                c_tr_i, c_va_i, _ = impute_canvas_pair(canvas12_raw, sub_tr_m, sub_va_m)
                Xtr_i = np.hstack([X_b16[sub_tr_m], c_tr_i])
                Xva_i = np.hstack([X_b16[sub_va_m], c_va_i])
            else:
                Xtr_i, Xva_i = X_b16[sub_tr_m], X_b16[sub_va_m]
            st_i = GradientBoostingRegressor(
                n_estimators=n_est, max_depth=max_d, learning_rate=lr,
                subsample=0.8, min_samples_leaf=25, random_state=42,
            )
            st_i.fit(Xtr_i, dev_targets[itr_loc])
            ioof[iva_loc] = st_i.predict(Xva_i)
        dev_inner_oof_raw[cname] = ioof
        auc_dev_in = float(roc_auc_score(y_bin[dev_idx], ioof))
        pr_dev_in = float(average_precision_score(y_bin[dev_idx], ioof))
        dev_selection_scores[cname] = {"dev_inner_4fold_auc": round(auc_dev_in, 5), "dev_inner_4fold_pr_auc": round(pr_dev_in, 5)}
        print(f"  [Dev-Inner-Select/{cname}] AUC={auc_dev_in:.4f} | PR-AUC={pr_dev_in:.4f}", flush=True)

    best_name = max(dev_candidates, key=lambda k: dev_selection_scores[k]["dev_inner_4fold_auc"])
    best_row, _, _, best_prob_5fold, (best_use_c12, best_fnames, best_n, best_d, best_lr) = student_store[best_name]
    print(f"  [Dev-Inner-Winner] {best_name} (selected strictly inside 80% Dev, 0 peeks at Holdout!)", flush=True)

    # Fit SINGLE calibrator STRICTLY on Dev inner OOF of best_name — ZERO access to Holdout!
    _, cal_dev, dev_brier, dev_ece, dev_rel, cal_dev_kind = fit_single_best_calibrator_oof(
        dev_inner_oof_raw[best_name], y_bin[dev_idx], dev_inner_folds
    )

    # Impute Canvas-12 using Dev-only medians, fit EXACT deployed student st_win strictly on Dev (80%)!
    c_dev, c_ho, canvas_medians_dev = impute_canvas_pair(canvas12_raw, dev_mask, ho_mask)
    if best_use_c12:
        X_dev_win = np.hstack([X_b16[dev_mask], c_dev])
        X_ho_win = np.hstack([X_b16[ho_mask], c_ho])
    else:
        X_dev_win = X_b16[dev_mask]
        X_ho_win = X_b16[ho_mask]

    st_win = GradientBoostingRegressor(
        n_estimators=best_n, max_depth=best_d, learning_rate=best_lr,
        subsample=0.8, min_samples_leaf=25, random_state=42,
    )
    st_win.fit(X_dev_win, dev_targets)

    # First export deployed artifact to run Node.js reloaded-JSON evaluation on ALL locked holdout pets!
    export_gbdt_artifact_full_precision(
        st_win,
        best_fnames,
        cal_dev,
        best_row,
        None,
        dev_rel,
        win_path,
        f"VetDana v2.2 EXACT Deployed Student ({best_name}) trained on 80% Dev with Dev-only {cal_dev_kind} calibrator, full IEEE-754 precision, node cover for exact Lundberg TreeSHAP, and directly evaluated by reloading this exact JSON in Node.js vetdana_scorer.mjs on the locked 20% unseen holdout ({len(ho_idx)} pets, {n_ho_rescuers} unseen rescuers).",
        canvas_medians=canvas_medians_dev.tolist() if best_use_c12 else None,
    )

    # RELOAD risk_model_v2_real.json via Node.js production scorer on ALL ~2,999 locked holdout pets!
    js_ho = run_node_scorer_batch(scorer_mjs, win_path, best_fnames, X_ho_win, with_shap=False)
    js_ho_raw = np.asarray(js_ho["raw_logits"], dtype=np.float64)
    js_ho_prob = np.asarray(js_ho["probs"], dtype=np.float64)
    py_ho_raw = st_win.predict(X_ho_win).astype(np.float64)
    py_ho_prob = apply_calibrator_py(py_ho_raw, cal_dev)

    max_raw_diff = float(np.max(np.abs(js_ho_raw - py_ho_raw)))
    max_prob_diff = float(np.max(np.abs(js_ho_prob - py_ho_prob)))
    assert max_raw_diff < 1e-11, f"JS vs sklearn raw_logit drift on holdout: {max_raw_diff}"
    assert max_prob_diff < 1e-12, f"JS vs sklearn prob drift on holdout: {max_prob_diff}"

    y_ho = y_bin[ho_mask]
    ho_auc = float(roc_auc_score(y_ho, js_ho_prob))
    ho_ci = bootstrap_ci(y_ho, js_ho_prob, roc_auc_score, n_boot=1000, seed=42)
    ho_pr = float(average_precision_score(y_ho, js_ho_prob))
    ho_brier = float(brier_score_loss(y_ho, js_ho_prob))
    ho_ece, ho_rel = compute_ece15(y_ho, js_ho_prob)

    # Apples-to-apples direct S0_16f baseline on the EXACT SAME Dev->Holdout split
    m16_dev = GradientBoostingClassifier(n_estimators=140, max_depth=4, learning_rate=0.05, subsample=0.8, random_state=42)
    m16_dev.fit(X_b16[dev_mask], y_bin[dev_mask])
    p_dir16_ho = m16_dev.predict_proba(X_b16[ho_mask])[:, 1]
    ho_dir16_auc = float(roc_auc_score(y_ho, p_dir16_ho))
    ho_dir16_pr = float(average_precision_score(y_ho, p_dir16_ho))
    ho_sig_vs_dir16 = paired_cluster_bootstrap_delta(y_ho, js_ho_prob, p_dir16_ho, groups[ho_mask], n_boot=1000, seed=42)

    deployed_holdout_metrics = {
        "eval_tag": "REAL",
        "evaluated_directly_from_reloaded_json_via_nodejs": True,
        "node_version": js_ho["node_version"],
        "holdout_split": "outer_fold_0_rescuer_grouped_20pct",
        "n_dev_train": int(len(dev_idx)),
        "n_dev_rescuers": n_dev_rescuers,
        "n_holdout_test": int(len(ho_idx)),
        "n_holdout_unseen_rescuers": n_ho_rescuers,
        "rescuer_overlap_dev_holdout": 0,
        "auc_class4": round(ho_auc, 5),
        "auc_95ci": ho_ci,
        "pr_auc_class4": round(ho_pr, 5),
        "brier_calibrated": round(ho_brier, 5),
        "ece15_calibrated": round(ho_ece, 5),
        "calibrator_chosen": cal_dev_kind,
        "direct_s0_16f_holdout_auc": round(ho_dir16_auc, 5),
        "direct_s0_16f_holdout_pr_auc": round(ho_dir16_pr, 5),
        "delta_vs_direct_s0_rescuer_clustered": ho_sig_vs_dir16,
        "max_abs_diff_js_vs_sklearn_raw_logit": max_raw_diff,
        "max_abs_diff_js_vs_sklearn_prob": max_prob_diff,
    }
    print(
        f"  [DEPLOYED JSON -> NODE.JS LOCKED HOLDOUT (n={len(ho_idx)})] "
        f"AUC={ho_auc:.4f} {ho_ci} | PR-AUC={ho_pr:.4f} | Brier={ho_brier:.4f} | ECE15={ho_ece:.4f} | "
        f"JS-vs-Py max diff={max_prob_diff:.2e}",
        flush=True,
    )

    # Re-write FINAL canonical risk_model_v2_real.json embedding exact holdout metrics & holdout reliability curve
    export_gbdt_artifact_full_precision(
        st_win,
        best_fnames,
        cal_dev,
        best_row,
        deployed_holdout_metrics,
        ho_rel,
        win_path,
        f"VetDana v2.2 EXACT Deployed Student ({best_name}) trained on 80% Dev ({len(dev_idx)} pets, {n_dev_rescuers} rescuers) with Dev-only {cal_dev_kind} calibrator, full IEEE-754 precision, node cover for exact Lundberg TreeSHAP, directly evaluated by reloading this exact JSON in Node.js vetdana_scorer.mjs on the locked 20% unseen holdout ({len(ho_idx)} pets, {n_ho_rescuers} unseen rescuers).",
        canvas_medians=canvas_medians_dev.tolist() if best_use_c12 else None,
    )
    win_kb = round(win_path.stat().st_size / 1024.0, 1)
    win_sha = sha256_file(win_path)
    best_row["actual_artifact_kb"] = win_kb
    best_row["artifact_sha256"] = win_sha

    # Compute VERSIONED DEPLOYED TreeSHAP PARITY EVIDENCE on the FINAL saved risk_model_v2_real.json (#2 & #14)
    print("  Computing versioned deployed shap.TreeExplainer evidence (25 real unseen holdout pets + 5 extreme/boundary vectors)...", flush=True)
    hi_i = int(np.argmax(py_ho_prob))
    lo_i = int(np.argmin(py_ho_prob))
    ev_vectors: list[tuple[str, str, np.ndarray]] = []
    for k in range(25):
        ev_vectors.append((f"holdout_real_{k:02d}", f"locked_holdout_pet_{pet_ids[ho_idx[k]]}", X_ho_win[k]))
    ev_vectors.append(("holdout_highest_risk", f"locked_holdout_pet_{pet_ids[ho_idx[hi_i]]}", X_ho_win[hi_i]))
    ev_vectors.append(("holdout_lowest_risk", f"locked_holdout_pet_{pet_ids[ho_idx[lo_i]]}", X_ho_win[lo_i]))
    ev_vectors.append(("boundary_dev_min", "synthetic_boundary_dev_min", np.min(X_dev_win, axis=0)))
    ev_vectors.append(("boundary_dev_median", "synthetic_boundary_dev_median", np.median(X_dev_win, axis=0)))
    ev_vectors.append(("boundary_dev_max", "synthetic_boundary_dev_max", np.max(X_dev_win, axis=0)))

    X_ev = np.vstack([v[2] for v in ev_vectors]).astype(np.float64)
    explainer = shap.TreeExplainer(st_win)
    py_ev_shap = np.asarray(explainer.shap_values(X_ev), dtype=np.float64)
    py_ev_base = float(np.asarray(explainer.expected_value).ravel()[0])
    py_ev_raw = st_win.predict(X_ev).astype(np.float64)
    py_ev_prob = apply_calibrator_py(py_ev_raw, cal_dev)

    js_ev = run_node_scorer_batch(scorer_mjs, win_path, best_fnames, X_ev, with_shap=True)
    js_ev_shap = np.asarray(js_ev["shaps"], dtype=np.float64)
    js_ev_base = np.asarray(js_ev["bases"], dtype=np.float64)
    js_ev_raw = np.asarray(js_ev["raw_logits"], dtype=np.float64)
    js_ev_prob = np.asarray(js_ev["probs"], dtype=np.float64)

    max_shap_diff = float(np.max(np.abs(js_ev_shap - py_ev_shap)))
    max_base_diff = float(np.max(np.abs(js_ev_base - py_ev_base)))
    max_ev_prob_diff = float(np.max(np.abs(js_ev_prob - py_ev_prob)))
    max_eff_err = float(np.max(np.abs((js_ev_base + js_ev_shap.sum(axis=1)) - js_ev_raw)))
    assert max_shap_diff < 1e-10, f"Deployed TreeSHAP mismatch: {max_shap_diff}"
    assert max_base_diff < 1e-10, f"Deployed TreeSHAP base_value mismatch: {max_base_diff}"
    assert max_ev_prob_diff < 1e-12, f"Deployed prob mismatch: {max_ev_prob_diff}"
    assert max_eff_err < 1e-10, f"Deployed TreeSHAP efficiency error: {max_eff_err}"

    ev_cases = []
    for idx_c, (cid, src_lbl, vec) in enumerate(ev_vectors):
        ev_cases.append({
            "case_id": cid,
            "source": src_lbl,
            "inputs": {fn: float(vec[j]) for j, fn in enumerate(best_fnames)},
            "py_raw_logit": float(py_ev_raw[idx_c]),
            "py_expected_value": py_ev_base,
            "py_platt_prob": float(py_ev_prob[idx_c]),
            "py_shap_values": [float(v) for v in py_ev_shap[idx_c]],
        })

    evidence_obj = {
        "schema_version": "vetdana-deployed-treeshap-evidence-v2.2",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "artifact_file": "web_engine/artifacts/risk_model_v2_real.json",
        "artifact_sha256": win_sha,
        "n_trees": int(best_n),
        "n_features": int(len(best_fnames)),
        "feature_names": best_fnames,
        "calibrator": cal_dev,
        "versions": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "shap": shap.__version__,
            "node": js_ev["node_version"],
        },
        "verified_parity": {
            "n_cases": len(ev_cases),
            "max_abs_shap_diff": max_shap_diff,
            "max_abs_expected_value_diff": max_base_diff,
            "max_abs_prob_diff": max_ev_prob_diff,
            "max_abs_efficiency_error": max_eff_err,
        },
        "cases": ev_cases,
    }
    ev_path = parity_dir / "deployed_treeshap_evidence.json"
    ev_path.write_text(json.dumps(evidence_obj, indent=2) + "\n", encoding="utf-8")
    print(
        f"  [DEPLOYED TreeSHAP VERIFIED] {len(ev_cases)} cases | max_shap_diff={max_shap_diff:.2e} | "
        f"max_prob_diff={max_ev_prob_diff:.2e} | saved {ev_path.name}",
        flush=True,
    )

    sig_vs_dir16 = paired_cluster_bootstrap_delta(y_bin, best_prob_5fold, p_dir16, groups, n_boot=1000, seed=42)
    sig_canvas_delta = paired_cluster_bootstrap_delta(
        y_bin,
        student_store["S4_Distilled_28f_Canvas_140t"][3],
        student_store["S2_Distilled_16f_140t"][3],
        groups,
        n_boot=1000,
        seed=42,
    )
    print(f"  [5-Fold Nested CV] {best_name}: AUC={best_row['auc_class4']:.4f} | delta vs S0={sig_vs_dir16['mean_delta_auc']:+.4f} (p={sig_vs_dir16['p_value_one_sided']})", flush=True)
    print(f"  [5-Fold Canvas-12] S4 vs S2: delta={sig_canvas_delta['mean_delta_auc']:+.4f} (p={sig_canvas_delta['p_value_one_sided']})", flush=True)

    print("=== [6/7] Pawpularity 2021 STRICT NESTED + EXHAUSTIVE Hamming<=6 Benchmark ===", flush=True)
    paw_res = run_pawpularity_v2_nested(root, emb_dir, overlap_ids_path)

    print("=== [7/7] Computing Malaysia Rescue Discoveries & Subgroup Fairness Audit (Strict Nested) ===", flush=True)
    discoveries = compute_malaysia_discoveries(df, browser_df, y_bin, best_prob_5fold, dosm_csv)
    disc_path = rep_dir / "v2_malaysia_discoveries.json"
    disc_path.write_text(json.dumps(discoveries, indent=2) + "\n", encoding="utf-8")

    embedding_hashes = {
        p.name: sha256_file(p)
        for p in sorted(emb_dir.glob("*.npz"))
    }

    report = {
        "eval_tag": "REAL",
        "protocol_version": "v2.2_strict_nested_plus_locked_holdout_reloaded_json",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.time() - t0, 1),
        "provenance": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "shap": shap.__version__,
            "lightgbm": lgb.__version__,
            "xgboost": xgb.__version__,
            "node": js_ev["node_version"],
            "adoption_train_csv_sha256": sha256_file(root / "petfinder-adoption-prediction/train/train.csv"),
            "pawpularity_train_csv_sha256": sha256_file(root / "petfinder-pawpularity-score/train.csv"),
            "opendosm_csv_sha256": sha256_file(dosm_csv),
            "script_sha256": sha256_file(Path(__file__)),
            "exported_model_sha256": win_sha,
            "deployed_treeshap_evidence_sha256": sha256_file(ev_path),
            "embedding_npz_sha256": embedding_hashes,
        },
        "dataset_summary": {
            "n_adoption_pets": int(len(df)),
            "n_unique_rescuers": int(len(np.unique(groups))),
            "rescuer_fold_overlap": 0,
            "nested_inner_folds_for_distillation": 4,
            "locked_holdout_pets": int(len(ho_idx)),
            "locked_holdout_unseen_rescuers": n_ho_rescuers,
            "class4_over_100d_rate": round(float(y_bin.mean()), 5),
        },
        "teacher_tournament": tournament_rows,
        "distillation_pareto_frontier": pareto_rows,
        "dev_inner_selection_no_holdout_peek": dev_selection_scores,
        "winning_browser_student": {
            "name": best_name,
            "artifact_file": "web_engine/artifacts/risk_model_v2_real.json",
            "artifact_kb": win_kb,
            "artifact_sha256": win_sha,
            "n_features": len(best_fnames),
            "n_trees": best_n,
            "precision": "ieee754_float64_full",
            "calibrator_active": cal_dev,
            "deployed_holdout_metrics_from_reloaded_json": deployed_holdout_metrics,
            "nested_5fold_cv_metrics": best_row,
            "deployed_treeshap_parity": evidence_obj["verified_parity"],
            "significance_vs_direct_16f_rescuer_clustered": sig_vs_dir16,
            "ablation_canvas12_vs_16f_rescuer_clustered": sig_canvas_delta,
        },
        "pawpularity_v2_benchmark": paw_res,
    }
    (rep_dir / "v2_tournament_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"=== ALL STRICTLY-NESTED + LOCKED-HOLDOUT V2.2 TRAINING COMPLETE IN {report['elapsed_seconds']}s ===", flush=True)


if __name__ == "__main__":
    main()
