"""
Who wins the NBA title, and does having the MVP matter beyond team strength?

1. Predict the champion among each season's playoff teams (1956-2015) using only
   regular-season information.
2. Compare models against simple baselines with two out-of-sample schemes:
     - leave-one-season-out (LOSO) cross-validation
     - rolling-origin (train only on past seasons, predict the next one)
3. Test whether "the MVP plays for this team" adds information once team strength
   is controlled for (likelihood-ratio test + season-block bootstrap).

Run:  python src/build_dataset.py && python src/run_analysis.py
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from model import ConditionalLogit

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
RNG = np.random.default_rng(42)

BASE = ["elo_end", "point_diff", "win_pct", "win_pct_last20", "opp_elo_avg", "prev_playoff_wins"]
WITH_MVP = BASE + ["has_mvp"]
L2 = 1.0
ROLLING_START = 1976  # first season predicted in the rolling-origin evaluation


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "data" / "team_seasons.csv")
    # League size, schedule length and scoring change a lot over 60 years, so each
    # continuous feature is standardised WITHIN its season (z-score among playoff teams).
    for c in BASE:
        g = df.groupby("season")[c]
        df[c] = (df[c] - g.transform("mean")) / g.transform("std").replace(0, 1)
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------
# Models: each returns P(champion) for every row of `test`, summing to 1 per season
# --------------------------------------------------------------------------
def renormalise(p, season):
    p = pd.Series(p)
    return (p / p.groupby(season.values).transform("sum")).values


def m_uniform(train, test):
    return 1 / test.groupby("season")["team"].transform("count").values


def m_best_record(train, test):
    best = test["win_pct"] == test.groupby("season")["win_pct"].transform("max")
    return renormalise(best.astype(float).values, test["season"])


def m_best_elo(train, test):
    best = test["elo_end"] == test.groupby("season")["elo_end"].transform("max")
    return renormalise(best.astype(float).values, test["season"])


def m_logistic(train, test, cols=BASE):
    clf = LogisticRegression(C=1.0, max_iter=1000).fit(train[cols], train["is_champion"])
    return renormalise(clf.predict_proba(test[cols])[:, 1], test["season"])


def m_forest(train, test, cols=BASE):
    clf = RandomForestClassifier(n_estimators=500, min_samples_leaf=5,
                                 random_state=42, n_jobs=-1)
    clf.fit(train[cols], train["is_champion"])
    return renormalise(clf.predict_proba(test[cols])[:, 1], test["season"])


def m_clogit(train, test, cols=BASE):
    m = ConditionalLogit(l2=L2).fit(train[cols], train["is_champion"], train["season"].values)
    return m.predict_proba(test[cols], test["season"].values)


MODELS = {
    "Uniform (random playoff team)": m_uniform,
    "Best regular-season record": m_best_record,
    "Highest end-of-season Elo": m_best_elo,
    "Logistic regression": m_logistic,
    "Random forest": m_forest,
    "Conditional logit (Elo only)": lambda tr, te: m_clogit(tr, te, ["elo_end"]),
    "Conditional logit": m_clogit,
    "Conditional logit + MVP": lambda tr, te: m_clogit(tr, te, WITH_MVP),
}
DETERMINISTIC = {"Best regular-season record", "Highest end-of-season Elo"}


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------
def out_of_sample(df, model, scheme):
    preds = pd.Series(np.nan, index=df.index)
    seasons = sorted(df["season"].unique())
    if scheme == "rolling":
        seasons = [s for s in seasons if s >= ROLLING_START]
    for s in seasons:
        test = df[df["season"] == s]
        train = df[df["season"] < s] if scheme == "rolling" else df[df["season"] != s]
        preds[test.index] = model(train, test)
    return preds


def score(df, p):
    d = df.assign(p=p).dropna(subset=["p"])
    champ = d[d["is_champion"] == 1]
    # Top-1 accuracy with random tie-breaking: if k teams share the max probability
    # and the champion is one of them, the season counts as 1/k.
    is_max = d["p"] >= d.groupby("season")["p"].transform("max") - 1e-12
    n_max = is_max.groupby(d["season"]).transform("sum")
    top1 = (is_max & (d["is_champion"] == 1)).div(n_max).groupby(d["season"]).sum()
    brier = d.assign(se=(d["p"] - d["is_champion"]) ** 2).groupby("season")["se"].sum()
    return {
        "seasons": int(d["season"].nunique()),
        "top1_accuracy": float(top1.mean()),
        "avg_p_champion": float(champ["p"].mean()),
        "log_loss": float(-np.log(champ["p"].clip(1e-12)).mean()),
        "brier": float(brier.mean()),
    }, -np.log(champ.set_index("season")["p"].clip(1e-12))


# --------------------------------------------------------------------------
# MVP effect
# --------------------------------------------------------------------------
def mvp_effect(df):
    out = {}
    # Descriptive
    mvp = df[df["has_mvp"] == 1]
    best = df[df["win_pct"] == df.groupby("season")["win_pct"].transform("max")]
    out["p_title_mvp_team"] = float(mvp["is_champion"].mean())
    out["n_mvp_team_seasons"] = int(len(mvp))
    out["p_title_best_record_team"] = float(best["is_champion"].mean())
    out["mvp_on_best_record_team"] = float(mvp.index.isin(best.index).mean())

    # Likelihood-ratio test (unpenalised MLE, nested models)
    s = df["season"].values
    m0 = ConditionalLogit(l2=0).fit(df[BASE], df["is_champion"], s)
    m1 = ConditionalLogit(l2=0).fit(df[WITH_MVP], df["is_champion"], s)
    lr = 2 * (m1.loglik_ - m0.loglik_)
    out["lr_stat"] = float(lr)
    out["lr_pvalue"] = float(stats.chi2.sf(lr, df=1))
    out["mvp_coef"] = float(m1.coef_[-1])
    out["mvp_odds_ratio"] = float(np.exp(m1.coef_[-1]))

    # Season-block bootstrap: resample whole seasons with replacement
    seasons = df["season"].unique()
    by_season = {k: g for k, g in df.groupby("season")}
    coefs = []
    for _ in range(1000):
        pick = RNG.choice(seasons, size=len(seasons), replace=True)
        boot = pd.concat([by_season[k].assign(season=i) for i, k in enumerate(pick)])
        m = ConditionalLogit(l2=0).fit(boot[WITH_MVP], boot["is_champion"], boot["season"].values)
        coefs.append(m.coef_)
    coefs = np.array(coefs)
    lo, hi = np.percentile(coefs, [2.5, 97.5], axis=0)
    out["coef_table"] = {c: {"coef": float(b), "ci_low": float(l), "ci_high": float(h)}
                         for c, b, l, h in zip(WITH_MVP, m1.coef_, lo, hi)}
    out["mvp_odds_ratio_ci"] = [float(np.exp(lo[-1])), float(np.exp(hi[-1]))]
    return out, coefs, m1


def paired_bootstrap(a, b, n=5000):
    """95% CI for mean(a - b) over seasons (per-season log-loss differences)."""
    d = (a - b).values
    means = [RNG.choice(d, size=len(d), replace=True).mean() for _ in range(n)]
    return float(d.mean()), [float(x) for x in np.percentile(means, [2.5, 97.5])]


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def plot_results(results, coef_table, df, p_clogit):
    # 1. Model comparison
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    names = list(results["loso"].keys())
    acc = [results["loso"][n]["top1_accuracy"] for n in names]
    ll = [results["loso"][n]["log_loss"] if n not in DETERMINISTIC else np.nan for n in names]
    colors = ["#9aa5b1"] * 3 + ["#5b8def"] * 2 + ["#e4572e"] * 3
    axes[0].barh(names, acc, color=colors)
    axes[0].set_xlabel("Top-1 accuracy (champion = highest predicted team)")
    axes[0].set_title("Leave-one-season-out, 1956–2015", fontweight="bold")
    for i, v in enumerate(acc):
        axes[0].text(v + 0.01, i, f"{v:.0%}", va="center")
    axes[0].set_xlim(0, 0.8)
    axes[1].barh(names, ll, color=colors)
    axes[1].set_xlabel("Log loss on the actual champion (lower is better)")
    axes[1].set_title("Probabilistic accuracy", fontweight="bold")
    for i, v in enumerate(ll):
        if not np.isnan(v):
            axes[1].text(v + 0.03, i, f"{v:.2f}", va="center")
        else:
            axes[1].text(0.05, i, "n/a (point prediction)", va="center", color="#666")
    axes[1].set_yticklabels([])
    plt.tight_layout()
    plt.savefig(FIG / "model_comparison.png", dpi=150)
    plt.close()

    # 2. Coefficients with bootstrap CIs
    rows = list(coef_table.items())
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for i, (name, r) in enumerate(rows):
        ax.errorbar(r["coef"], i, xerr=[[r["coef"] - r["ci_low"]], [r["ci_high"] - r["coef"]]],
                    fmt="o", color="#e4572e" if name == "has_mvp" else "#333", capsize=4)
    ax.axvline(0, color="#999", lw=1, ls="--")
    ax.set_yticks(range(len(rows)), [n for n, _ in rows])
    ax.set_xlabel("Conditional-logit coefficient (95% season-block bootstrap CI)")
    ax.set_title("What predicts a title, holding the rest fixed?", fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG / "coefficients.png", dpi=150)
    plt.close()

    # 3. Calibration
    d = df.assign(p=p_clogit)
    bins = [0, 0.05, 0.1, 0.2, 0.35, 0.5, 1.0]
    d["bin"] = pd.cut(d["p"], bins, include_lowest=True)
    cal = d.groupby("bin", observed=True).agg(pred=("p", "mean"), obs=("is_champion", "mean"),
                                              n=("p", "size"))
    fig, ax = plt.subplots(figsize=(5.2, 5))
    ax.plot([0, 0.7], [0, 0.7], ls="--", color="#999")
    ax.scatter(cal["pred"], cal["obs"], s=cal["n"] * 2, color="#e4572e", alpha=0.8)
    for _, r in cal.iterrows():
        ax.annotate(f"n={int(r['n'])}", (r["pred"], r["obs"]), textcoords="offset points",
                    xytext=(6, -10), fontsize=8)
    ax.set_xlabel("Predicted title probability")
    ax.set_ylabel("Observed title frequency")
    ax.set_title("Calibration (LOSO, conditional logit)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG / "calibration.png", dpi=150)
    plt.close()


# --------------------------------------------------------------------------
def main():
    df = load()
    results = {"loso": {}, "rolling": {}}
    per_season_ll = {}
    preds = {}
    for name, model in MODELS.items():
        for scheme in ("loso", "rolling"):
            p = out_of_sample(df, model, scheme)
            res, ll = score(df, p)
            if name in DETERMINISTIC:
                res["log_loss"] = None
                res["brier"] = None
            results[scheme][name] = res
            per_season_ll[(name, scheme)] = ll
            preds[(name, scheme)] = p

    mvp, _, _ = mvp_effect(df)
    for scheme in ("loso", "rolling"):
        diff, ci = paired_bootstrap(per_season_ll[("Conditional logit + MVP", scheme)],
                                    per_season_ll[("Conditional logit", scheme)])
        mvp[f"logloss_change_with_mvp_{scheme}"] = {"mean": diff, "ci95": ci}
    results["mvp"] = mvp

    plot_results(results, mvp["coef_table"], df, preds[("Conditional logit", "loso")].values)
    with open(ROOT / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    # ---- Console report ----
    for scheme, title in [("loso", "Leave-one-season-out (60 seasons)"),
                          ("rolling", f"Rolling origin ({ROLLING_START}-2015, past data only)")]:
        print(f"\n=== {title} ===")
        t = pd.DataFrame(results[scheme]).T[["top1_accuracy", "avg_p_champion", "log_loss", "brier"]]
        print(t.to_string(float_format=lambda x: f"{x:.3f}"))
    print("\n=== Does the MVP matter? ===")
    print(f"MVP's team won the title: {mvp['p_title_mvp_team']:.1%} "
          f"({mvp['n_mvp_team_seasons']} playoff seasons)")
    print(f"Best-record team won the title: {mvp['p_title_best_record_team']:.1%}")
    print(f"MVP played on the best-record team: {mvp['mvp_on_best_record_team']:.1%}")
    print(f"Odds ratio for has_mvp, controlling for team strength: {mvp['mvp_odds_ratio']:.2f} "
          f"(95% CI {mvp['mvp_odds_ratio_ci'][0]:.2f}-{mvp['mvp_odds_ratio_ci'][1]:.2f})")
    print(f"Likelihood-ratio test: chi2(1) = {mvp['lr_stat']:.2f}, p = {mvp['lr_pvalue']:.3f}")
    for scheme in ("loso", "rolling"):
        r = mvp[f"logloss_change_with_mvp_{scheme}"]
        print(f"Out-of-sample log-loss change from adding MVP ({scheme}): {r['mean']:+.3f} "
              f"(95% CI {r['ci95'][0]:+.3f} to {r['ci95'][1]:+.3f})")


if __name__ == "__main__":
    main()
