"""
ORGANIC SOCIAL: what content works, and when to post.

Method (explainable, no black box needed for the main answers):
  1. Engagement rate  ER = (likes + comments + shares + saves) / reach
  2. Content effects  : OLS on log(ER) with format, topic, caption length, hashtags, CTA, followers  -> % uplift + 95% CI
  3. Best time        : take the residual after removing content effects (so a Reel at 9pm is not credited for being a Reel),
                        average it per weekday x time-block, bootstrap the uncertainty, shrink thin cells.
  4. Prediction model : gradient boosting on a TIME-ORDERED split (train past, test future) vs a simple baseline.
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
BLOCKS = ["06-10", "10-14", "14-18", "18-22", "22-24"]


def load():
    p = pd.read_csv("data/raw/social_posts.csv", parse_dates=["posted_at"])
    p["engagements"] = p.likes + p.comments + p.shares + p.saves
    p["er"] = p.engagements / p.reach
    p["log_er"] = np.log(p.er)
    p["weekday"] = p.posted_at.dt.dayofweek.map(dict(enumerate(DAYS)))
    p["hour"] = p.posted_at.dt.hour
    p["block"] = pd.cut(p.hour, [5, 9, 13, 17, 21, 24], labels=BLOCKS)
    p["log_followers"] = np.log(p.followers_at_post)
    p["clicks_per_1k"] = p.site_clicks / p.reach * 1000
    return p


CONTENT = "C(format) + C(topic) + caption_len + I(caption_len**2) + hashtags + I(hashtags**2) + has_cta + log_followers"


def content_effects(p: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for plat, g in p.groupby("platform"):
        m = smf.ols(f"log_er ~ {CONTENT}", g).fit(cov_type="HC1")
        ci = m.conf_int()
        for term in m.params.index:
            if term.startswith("C(format)") or term.startswith("C(topic)") or term == "has_cta":
                rows.append({"platform": plat, "term": term.replace("C(format)[T.", "Format: ").replace("C(topic)[T.", "Topic: ").replace("]", "") + (" (vs Carousel)" if "format" in term and plat == "Instagram" else " (vs Long Video)" if "format" in term else " (vs Behind the Scenes)" if "topic" in term else ""),
                             "uplift_pct": (np.exp(m.params[term]) - 1) * 100, "ci_low": (np.exp(ci.loc[term, 0]) - 1) * 100,
                             "ci_high": (np.exp(ci.loc[term, 1]) - 1) * 100, "p_value": m.pvalues[term]})
    out = pd.DataFrame(rows)
    out["significant"] = np.where(out.p_value < 0.05, "Yes", "No")
    return out.round(3)


def best_time(p: pd.DataFrame, n_boot=1000, shrink_k=8, seed=1):
    """Content-adjusted engagement uplift per weekday x time-block, with bootstrap CI and shrinkage."""
    rng = np.random.default_rng(seed)
    res = []
    for plat, g in p.groupby("platform"):
        g = g.copy()
        m = smf.ols(f"log_er ~ {CONTENT}", g).fit()
        g["resid"] = m.resid
        cells = g.groupby(["weekday", "block"], observed=True).resid.agg(["mean", "count"]).reset_index()
        # shrinkage: thin cells are pulled towards 0 (the overall mean) so one lucky post cannot crown a time slot
        cells["adj_uplift_pct"] = (np.exp(cells["mean"] * cells["count"] / (cells["count"] + shrink_k)) - 1) * 100
        lo, hi = [], []
        for w, b in zip(cells.weekday, cells.block):
            x = g.loc[(g.weekday == w) & (g.block == b), "resid"].to_numpy()
            bs = [rng.choice(x, len(x)).mean() * len(x) / (len(x) + shrink_k) for _ in range(n_boot)]
            lo.append((np.exp(np.percentile(bs, 2.5)) - 1) * 100); hi.append((np.exp(np.percentile(bs, 97.5)) - 1) * 100)
        cells["ci_low"], cells["ci_high"] = lo, hi
        cells["platform"] = plat
        res.append(cells)
    cells = pd.concat(res, ignore_index=True)
    cells["reliable"] = cells["count"] >= 8
    cells["confident_win"] = (cells.ci_low > 0) & cells.reliable
    return cells.round(2)


def prediction_model(p: pd.DataFrame):
    """Time-ordered split: learn from the past, predict the most recent 20% of posts."""
    feats = ["platform", "format", "topic", "weekday", "hour", "caption_len", "hashtags", "has_cta", "log_followers"]
    d = p.sort_values("posted_at").reset_index(drop=True)
    X = pd.get_dummies(d[feats], columns=["platform", "format", "topic", "weekday"], dtype=float)
    cut = int(len(d) * 0.8)
    Xtr, Xte, ytr, yte = X.iloc[:cut], X.iloc[cut:], d.log_er.iloc[:cut], d.log_er.iloc[cut:]
    gb = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=300, random_state=0).fit(Xtr, ytr)
    base = d.iloc[:cut].groupby(["platform", "format"]).log_er.mean()
    base_pred = d.iloc[cut:].apply(lambda r: base[(r.platform, r.format)], axis=1)
    mean_pred = np.full(len(yte), ytr.mean())
    pred = gb.predict(Xte)
    metrics = pd.DataFrame({
        "model": ["Overall average", "Average by platform+format", "Gradient boosting"],
        "r2_future_posts": [r2_score(yte, mean_pred), r2_score(yte, base_pred), r2_score(yte, pred)],
        "mae_er_pct_points": [np.abs(np.exp(yte) - np.exp(mean_pred)).mean() * 100, np.abs(np.exp(yte) - np.exp(base_pred)).mean() * 100,
                              np.abs(np.exp(yte) - np.exp(pred)).mean() * 100]}).round(3)
    pi = permutation_importance(gb, Xte, yte, n_repeats=10, random_state=0)
    imp = pd.Series(pi.importances_mean, index=X.columns)
    groups = {"format": "format_", "topic": "topic_", "weekday": "weekday_", "platform": "platform_"}
    agg = {k: imp[[c for c in X.columns if c.startswith(v)]].sum() for k, v in groups.items()}
    for c in ["hour", "caption_len", "hashtags", "has_cta", "log_followers"]:
        agg[c] = imp[c]
    importance = pd.Series(agg).sort_values(ascending=False).rename("importance").reset_index().rename(columns={"index": "feature"})
    return metrics, importance.round(4)


def scorecard(p: pd.DataFrame) -> pd.DataFrame:
    g = p.groupby(["platform", "format", "topic"]).agg(posts=("post_id", "count"), median_er_pct=("er", lambda s: s.median() * 100),
                                                      median_reach=("reach", "median"), clicks_per_1k=("clicks_per_1k", "median")).reset_index()
    g = g[g.posts >= 5].copy()
    for plat, idx in g.groupby("platform").groups.items():
        sub = g.loc[idx]
        er_cut, ck_cut = sub.median_er_pct.median(), sub.clicks_per_1k.median()
        g.loc[idx, "play"] = np.select(
            [(sub.median_er_pct >= er_cut) & (sub.clicks_per_1k >= ck_cut), (sub.median_er_pct >= er_cut), (sub.clicks_per_1k >= ck_cut)],
            ["Star: engages AND sells", "Community builder (engages, few clicks)", "Sales driver (clicks, lower engagement)"], "Rethink / reduce")
    return g.round(3).sort_values(["platform", "median_er_pct"], ascending=[True, False])


def viral(p: pd.DataFrame):
    g = p.copy()
    lr = np.log(g.reach)
    g["z"] = 0.6745 * (lr - g.groupby("platform").reach.transform(lambda s: np.log(s).median())) / \
             lr.groupby(g.platform).transform(lambda s: (s - s.median()).abs().median())
    g["viral"] = g.z > 2.5
    return g
