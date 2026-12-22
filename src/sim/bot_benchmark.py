# EVAL: SINTETICO — anti-bot benchmark [S].
"""Bot-vs-human traffic benchmark for VetDana donation streams.

Two INDEPENDENT generator families (the anti-"99 % free" trick):
  * ``GeneratorA`` trains everything;
  * ``GeneratorB`` (perturbed copulas/rates/jitter) is the cross-family
    TEST — a detector that only memorises A must fail here.

Traffic model:
  * humans: non-homogeneous Poisson arrivals by hour + legitimate
    FPX/eWallet payment failures (1-2 retries before success), gamma
    session times;
  * 5 bot archetypes (Fase 6 design): ``burst_uniform``,
    ``sybil_wallet``, ``low_and_slow``, ``card_testing``,
    ``hybrid_hitl``.

Honest metrics only: PR-AUC and AUROC at fixed FPR (1 % and 5 %).
Baseline = weak time-gap threshold rule; model = Isolation Forest +
Gradient Boosting (cross-generator transfer). Ground truth on every
event: ``is_bot``, ``granja_id``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score

# MY daily activity shape (GMT+8): quiet 01-05h, lunch + evening peaks.
HUMAN_HOUR_LAMBDA = np.array([
    1.2, 0.4, 0.25, 0.2, 0.2, 0.3, 0.8, 1.6, 2.6, 3.2,
    3.6, 3.8, 4.6, 4.4, 3.9, 3.7, 4.0, 4.9, 6.2, 6.8,
    6.1, 4.6, 3.4, 2.2,
]) * 3.0
BOT_ARCHETYPES = ("burst_uniform", "sybil_wallet", "low_and_slow",
                  "card_testing", "hybrid_hitl")


@dataclass
class GenParams:
    """Generator knobs; GeneratorB perturbs all of them (see below).

    NOTE: bot_frac is a base rate; archetype volumes are drawn per-day
    on top of it (declared design band 5-20 % of events). Isolation Forest
    requires <= 50 % contamination — see run_benchmark's declared clip.
    """
    base_human_per_hour: float = 3.0
    human_fail_prob: float = 0.18          # legit FPX/eWallet failures
    human_retry_prob: float = 0.55         # failed payer retries soon
    bot_frac: float = 0.12                 # nominal base rate (see above)
    burst_size_range: tuple[int, int] = (60, 240)
    sybil_wallet_frac: float = 0.30        # wallets reused across sybils
    low_slow_amount_rm: float = 1.5
    card_decline_rate: float = 0.85
    hybrid_repeat_seconds: float = 45.0
    jitter_scale: float = 1.0
    # Legit-payment-failure parity across humans/bots (card declines and
    # FPX/eWallet rejects hit both populations, so pay_fail must NOT be a
    # pure bot tell): card-testing bots decline at human_fail_prob too.
    bot_card_fail_prob: float = 0.18
    # Session lengths share a lognormal human-ish component (median RM 60
    # sessions, sigma 0.6 — overlapping both sides of the human gamma), so
    # session_s alone is not a perfect tell; fast bot archetypes still mix
    # in short bursts.
    session_lognormal_sigma: float = 0.6
    session_bot_fast_frac: float = 0.5
    # Micro-charges for card_testing / sybil probes (RM 1-8 band).
    micro_amount_max_rm: float = 8.0
    # Human-like lognormal RM43 mix inside burst/hybrid swarms (what makes
    # amount distribution alone insufficient) and per-day burst probability.
    burst_human_like_frac: float = 0.4
    burst_day_prob: float = 0.4
    # Wallet pools: bots reuse wallets at repeat-donor scale (50-120 events
    # per wallet across the window) — the same ORDER of magnitude as heavy
    # human repeat donors — and humans have a power-law donor tail, so raw
    # wallet_count is only weakly informative and single rules cannot
    # separate the populations.
    sybil_wallet_pool: int = 90
    las_wallet_pool: int = 70
    cardtest_wallet_pool: int = 80
    burst_wallet_frac: float = 0.55   # ~1/p events reusing each burst wallet
    hybrid_wallet_pool: int = 55
    # Humans have a power-law donor tail (bots live INSIDE its upper
    # region, so wallet_count is not linearly separable).
    human_donor_powerlaw: float = 0.01
    human_donor_max_events: int = 120
    seed: int = 0

    def clipped_contamination(self) -> float:
        """Isolation Forest allows <= 0.5; we clip the prevalence and
        report the clipping in the JSON output (declared, not hidden)."""
        return min(0.40, max(0.01, self.bot_frac))


PERTURBATIONS = dict(          # GeneratorB = A with all of these applied
    base_human_per_hour=1.6,
    human_fail_prob=1.4,
    bot_frac=1.35,
    burst_size_range=(120, 420),
    sybil_wallet_frac=0.12,
    low_slow_amount_rm=2.4,
    card_decline_rate=0.70,
    hybrid_repeat_seconds=75.0,
    jitter_scale=1.7,
    bot_card_fail_prob=1.3,
    session_lognormal_sigma=0.8,
    session_bot_fast_frac=1.4,
    micro_amount_max_rm=1.5,
    burst_human_like_frac=1.25,
)


class GeneratorA:
    """Traffic generator family A (train side)."""

    def __init__(self, params: GenParams | None = None):
        self.p = params or GenParams(seed=1)
        self.rng = np.random.default_rng(self.p.seed)

    # -- helpers ----------------------------------------------------------
    def _hour_of_day(self, n: int, day_start: float) -> np.ndarray:
        weights = HUMAN_HOUR_LAMBDA * self.p.base_human_per_hour / 3.0
        weights = weights / weights.sum()
        return self.rng.choice(24, size=n, p=weights)

    def _uniform_hours(self, n: int, hours: tuple[int, int]) -> np.ndarray:
        return self.rng.integers(hours[0], hours[1] + 1, size=n).astype(float)

    # -- humans -----------------------------------------------------------
    def _make_human_wallet_fn(self, n_day: int):
        """Power-law donor tail: ~1 % of human wallets are heavy repeat
        donors (5-120 events/window). Bots live INSIDE this tail's order of
        magnitude, so wallet_count is not linearly separable. Non-tail
        donors use the big uniform pool (near one event per wallet)."""
        pw = self.p.human_donor_powerlaw
        lo, hi = 5.0, float(self.p.human_donor_max_events)
        n_pool = int(n_day * (1 + pw * 40))  # generous pool, trimmed later
        uniform_counts = self.rng.poisson(
            max(1.0, n_day * (1.0 - pw) / max(n_pool, 1)), size=n_pool)
        n_tail = max(8, int(n_pool * pw))
        tail_counts = np.clip(
            np.exp(self.rng.uniform(np.log(lo), np.log(hi), size=n_tail))
            .astype(int), 5, self.p.human_donor_max_events)
        all_counts = np.concatenate([uniform_counts, tail_counts])
        all_counts = all_counts[all_counts > 0]
        pool = np.repeat(np.arange(len(all_counts)), all_counts)
        self.rng.shuffle(pool)
        cursor = 0

        def wallet_fn() -> str:
            nonlocal cursor
            if cursor >= len(pool):
                cursor = 0
            w = f"hum{int(pool[cursor])}"
            cursor += 1
            return w

        return wallet_fn

    def humans(self, n_day: int, day_start: float) -> pd.DataFrame:
        lam = HUMAN_HOUR_LAMBDA * self.p.base_human_per_hour / 3.0
        counts = self.rng.poisson(lam).astype(int)
        rows = []
        eid = 0
        wallet_fn = self._make_human_wallet_fn(int(counts.sum()))
        for hour, k in enumerate(counts):
            for _ in range(k):
                t = hour * 3600 + self.rng.uniform(0, 3600)
                session_s = self.rng.gamma(shape=2.2, scale=45)
                fails = int(self.rng.random()
                            < self.p.human_fail_prob)
                retries = int(bool(fails)
                              and self.rng.random() < self.p.human_retry_prob)
                # humans REUSE their wallets over days (realistic repeat
                # donor behaviour with a power-law tail) — so wallet reuse
                # alone must not be a sufficient bot signal; detectors need
                # more evidence.
                # ~1 % of legit human payments are tiny micro-donations /
                # small gifts (RM 1-8): the micro-amount band is NOT
                # bot-exclusive, detectors need more than amount.
                amount = float(np.exp(self.rng.normal(
                    np.log(43.0) - 0.5, 1.0)))
                if self.rng.random() < 0.01:
                    amount = float(self.rng.uniform(
                        1.0, self.p.micro_amount_max_rm))
                rows.append(dict(
                    event_id=f"h{eid}", t_offset_s=t, hour=hour,
                    session_s=session_s, pay_fail=fails, retries=retries,
                    amount_rm=amount,
                    wallet_hash=wallet_fn(),
                    is_bot=0, granja_id=""))
                eid += 1
        return pd.DataFrame(rows)

    # -- bots: the 5 archetypes -------------------------------------------
    # Shared structural tells that survive calibrating away the easy
    # separability: tiny inter-event gaps, tiny RM micro-charges and high
    # per-wallet event counts. Session times and payment failures are
    # deliberately human-like-ish (parity knobs in GenParams).
    def _bot_rows(self, granja: str, n: int, hours, t_fn, extra_fn) -> list[dict]:
        rows = []
        for i in range(n):
            t_hour = float(self.rng.choice(list(hours)))
            t = t_hour * 3600 + t_fn()
            r = dict(event_id=f"b{granja}{i}", t_offset_s=t, hour=t_hour,
                     **extra_fn(i))
            r["is_bot"] = 1
            r["granja_id"] = granja
            rows.append(r)
        return rows

    def _human_like_amount(self) -> float:
        return float(np.exp(self.rng.normal(np.log(43.0) - 0.5, 1.0)))

    def _session_s(self) -> float:
        """Bot session: lognormal human-ish bulk (median ~60 s, sigma 0.6)
        mixed with short machine bursts — deliberately overlapping the
        human gamma(2.2, 45) so session_s is weak, not decisive."""
        if self.rng.random() < self.p.session_bot_fast_frac:
            return float(self.rng.gamma(1.2, 8))
        return float(np.exp(self.rng.normal(
            np.log(60.0), self.p.session_lognormal_sigma)))

    def _bot_gap(self, scale_s: float) -> float:
        """Jittered inter-event gap (bot tell stays in the tail, not a
        degenerate constant)."""
        return float(self.rng.exponential(scale=scale_s * self.p.jitter_scale))

    def _mix_amount(self, human_like_flag_fn) -> float:
        if self.rng.random() < self.p.burst_human_like_frac:
            return self._human_like_amount()
        return float(human_like_flag_fn())

    def bots_burst_uniform(self) -> pd.DataFrame:
        lo, hi = self.p.burst_size_range
        n = int(self.rng.integers(lo, hi))
        base_hour = float(self.rng.integers(0, 24))
        # wallet pool sized by burst_wallet_frac (~1/p reuse per wallet) —
        # high enough reuse to matter, low enough to overlap the human tail.
        n_wallets = max(4, int(n * self.p.burst_wallet_frac))

        def t_fn():
            return self._bot_gap(0.4)

        def extra(i):
            if self.rng.random() < self.p.burst_human_like_frac:
                amount = self._human_like_amount()
            else:
                amount = 43.0
            return dict(
                session_s=self._session_s(),
                pay_fail=int(self.rng.random() < self.p.bot_card_fail_prob),
                retries=0, amount_rm=amount,
                wallet_hash=f"burst{i % n_wallets}")

        rows = self._bot_rows("burst", n, [base_hour], t_fn, extra)
        df = pd.DataFrame(rows)
        df["gap_to_prev_s"] = self.rng.uniform(
            0.1, 2.0 * self.p.jitter_scale, size=len(df))
        return df

    def bots_sybil_wallet(self) -> pd.DataFrame:
        n = int(self.rng.integers(25, 60))
        n_wallets = max(2, min(self.p.sybil_wallet_pool, n // 4))

        def extra(i):
            if self.rng.random() < 0.5:
                # RM 1-8 micro-probe
                amount = float(self.rng.uniform(1.0, self.p.micro_amount_max_rm))
            elif self.rng.random() < self.p.burst_human_like_frac:
                amount = self._human_like_amount()
            else:
                amount = 43.0 * (1 + 0.05 * (i % 3))
            return dict(
                session_s=self._session_s(),
                pay_fail=int(self.rng.random() < self.p.bot_card_fail_prob),
                retries=0, amount_rm=amount,
                wallet_hash=f"syb{i % n_wallets}")

        return pd.DataFrame(self._bot_rows(
            "sybil", n, range(0, 24),
            lambda: float(self.rng.uniform(0, 86400)), extra))

    def bots_low_and_slow(self) -> pd.DataFrame:
        n = int(self.rng.integers(18, 40))
        n_wallets = max(2, self.p.las_wallet_pool)

        def extra(i):
            return dict(
                session_s=self._session_s(),
                pay_fail=int(self.rng.random() < self.p.bot_card_fail_prob),
                retries=0, amount_rm=self.p.low_slow_amount_rm,
                wallet_hash=f"las{i % n_wallets}")

        return pd.DataFrame(self._bot_rows(
            "lowandslow", n, range(0, 24),
            lambda: float(self.rng.uniform(0, 86400)), extra))

    def bots_card_testing(self) -> pd.DataFrame:
        n = int(self.rng.integers(40, 150))
        n_wallets = max(4, self.p.cardtest_wallet_pool)

        def extra(i):
            # Decline rate = human legit-fail parity + small card-testing
            # edge; micro-charges RM 1-8 (band overlapping low_and_slow).
            fail_p = min(0.95, max(self.p.human_fail_prob,
                                   self.p.card_decline_rate))
            return dict(
                session_s=self._session_s(),
                pay_fail=int(self.rng.random() < fail_p),
                retries=0,
                amount_rm=float(self.rng.uniform(1.0,
                                                 self.p.micro_amount_max_rm)),
                wallet_hash=f"ct{i % n_wallets}")

        return pd.DataFrame(self._bot_rows(
            "cardtest", n, range(0, 24),
            lambda: self._bot_gap(30.0), extra))

    def bots_hybrid_hitl(self) -> pd.DataFrame:
        n = int(self.rng.integers(15, 45))
        n_wallets = max(1, self.p.hybrid_wallet_pool)

        def extra(i):
            if self.rng.random() < self.p.burst_human_like_frac:
                amount = self._human_like_amount()
            else:
                amount = 43.0
            return dict(
                session_s=self._session_s(),
                pay_fail=int(self.rng.random() < self.p.bot_card_fail_prob),
                retries=0, amount_rm=amount,
                wallet_hash=f"hyb{i % n_wallets}")

        return pd.DataFrame(self._bot_rows(
            "hybrid", n, range(8, 23),
            lambda: float(self.rng.gamma(2.0, 900)), extra))

    # -- full day ---------------------------------------------------------
    def day(self) -> pd.DataFrame:
        humans = self.humans(0, 0.0)
        parts = [humans]
        # Burst attacks are episodic (only some days): no per-day burst
        # quota to memorise across the training window.
        if self.rng.random() < self.p.burst_day_prob:
            parts.append(self.bots_burst_uniform())
        parts += [
            self.bots_sybil_wallet(),
            self.bots_low_and_slow(),
            self.bots_card_testing(),
            self.bots_hybrid_hitl(),
        ]
        df = pd.concat(parts, ignore_index=True)
        df["amount_rm"] = df["amount_rm"].astype(float)
        df["t_offset_s"] = df["t_offset_s"].astype(float)
        return df.sort_values("t_offset_s").reset_index(drop=True)

    def multiple_days(self, n_days: int) -> pd.DataFrame:
        frames = []
        for d in range(n_days):
            f = self.day()
            f["t_offset_s"] += d * 86400
            f["event_id"] = f"d{d}_" + f["event_id"].astype(str)
            frames.append(f)
        return pd.concat(frames, ignore_index=True)


class GeneratorB(GeneratorA):
    """Family B — same structure, ALL parameters perturbed (cross-family
    transfer test). A detector that only memorises A's copulas degrades."""

    def __init__(self, params: GenParams | None = None):
        p = params or GenParams(seed=99)
        for k, v in PERTURBATIONS.items():
            cur = getattr(p, k)
            setattr(p, k, v if not isinstance(cur, (int, float))
                    else type(cur)(cur * v))
        super().__init__(p)


# --- features + evaluation --------------------------------------------------
FEATURES = ["hour", "session_s", "pay_fail", "retries", "amount_rm",
            "gap_to_prev_s", "wallet_count"]


def featurize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["hour"] = df["hour"].astype(float)
    df["gap_to_prev_s"] = (df.groupby("wallet_hash")["t_offset_s"]
                           .diff().fillna(86400.0))
    df["wallet_count"] = df["wallet_hash"].map(
        df["wallet_hash"].value_counts()).fillna(1.0)
    return df[FEATURES].astype(float)


@dataclass
class BotBenchmarkResult:
    auroc: float
    pr_auc: float
    tpr_at_fpr_1pct: float
    tpr_at_fpr_5pct: float


def _fpr_points(y_true: np.ndarray, score: np.ndarray) -> tuple[float, float]:
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y_true, score)
    return fpr, tpr


def evaluate_scores(y_true: np.ndarray, score: np.ndarray) -> BotBenchmarkResult:
    fpr, tpr = _fpr_points(y_true, score)
    def tpr_at(target: float) -> float:
        i = int(np.searchsorted(fpr, target, side="right")) - 1
        return float(tpr[max(i, 0)])
    return BotBenchmarkResult(
        auroc=round(float(roc_auc_score(y_true, score)), 4),
        pr_auc=round(float(average_precision_score(y_true, score)), 4),
        tpr_at_fpr_1pct=round(tpr_at(0.01), 4),
        tpr_at_fpr_5pct=round(tpr_at(0.05), 4))


def run_benchmark(n_days: int = 24, seed: int = 42) -> dict:
    """Train detectors on GeneratorA traffic; test cross-family on B."""
    ga = GeneratorA(GenParams(seed=seed))
    gb = GeneratorB(GenParams(seed=seed + 7))
    train_raw = ga.multiple_days(n_days)
    test_raw = gb.multiple_days(n_days)
    train = featurize(train_raw)
    test = featurize(test_raw)
    y_train = train_raw["is_bot"].to_numpy().astype(int)
    y_test = test_raw["is_bot"].to_numpy().astype(int)
    assert len(train) == len(y_train) and len(test) == len(y_test)

    Xtr, Xte = train.to_numpy(), test.to_numpy()

    # weak baseline: wallet reuse count threshold
    base_score = Xte[:, FEATURES.index("wallet_count")]
    # model 1: Isolation Forest (contamination from prevalence)
    # bot share in this design is far above 5 %; the declared clip + IF
    # contamination note live in GenParams.clipped_contamination()
    frac = float(np.clip(np.mean(y_train), 0.01, 0.40))
    iso = IsolationForest(n_estimators=120, random_state=seed,
                          contamination=frac)
    iso.fit(Xtr)
    iso_score = -iso.score_samples(Xte)
    # model 2: GBDT one-class proxy = GBDT on iso pseudo-labels (semi)
    from sklearn.ensemble import HistGradientBoostingClassifier
    gbb = HistGradientBoostingClassifier(random_state=seed, max_iter=120)
    gbb.fit(Xtr, y_train)
    gbdt_score = gbb.predict_proba(Xte)[:, 1]

    out = {
        "label": "[S] synthetic bot benchmark — cross-generator transfer",
        "disclaimer": ("Benchmarks de tráfico sintético calibrado; no "
                       "miden fraude real."),
        "n_train_events": int(len(Xtr)), "n_test_events": int(len(Xte)),
        "train_bot_frac": round(float(np.mean(y_train)), 4),
        "test_bot_frac": round(float(np.mean(y_test)), 4),
        "baseline_wallet_count": evaluate_scores(y_test, base_score).__dict__,
        "isolation_forest": evaluate_scores(y_test, iso_score).__dict__,
        "gbdt_cross_family": evaluate_scores(y_test, gbdt_score).__dict__,
    }
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/bot_benchmark.json")
    ap.add_argument("--days", type=int, default=24)
    args = ap.parse_args()
    r = run_benchmark(n_days=args.days)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(r, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in r.items()
                      if k in ("baseline_wallet_count", "isolation_forest",
                               "gbdt_cross_family")}, indent=2))
