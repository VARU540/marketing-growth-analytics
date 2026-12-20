"""
PAID MEDIA: ROI per campaign -> response curves (diminishing returns) -> marginal ROAS -> budget optimizer.

Key idea for interviews:
  Average ROAS says where money WAS efficient. Marginal ROAS says what the NEXT rupee will earn.
  Revenue_i = k_i * spend_i ^ b_i   (b<1 = diminishing returns)   =>   marginal ROAS = b * average ROAS
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.optimize import minimize

from common import BREAK_EVEN_ROAS, CONTRIBUTION_MARGIN, get_db, run_sql


def load_daily():
    d = pd.read_csv("data/raw/campaigns_daily.csv", parse_dates=["date"])
    d["month"] = d.date.dt.month.astype(str)
    d["dow"] = d.date.dt.dayofweek.astype(str)
    return d


def fit_response_curves(d: pd.DataFrame) -> pd.DataFrame:
    """Per campaign: log(revenue) = a + b*log(spend) + month + weekday  ->  elasticity b with 95% CI."""
    rows = []
    for cid, g in d.groupby("campaign_id"):
        g = g[(g.revenue > 0) & (g.spend > 0)].copy()
        g["ls"], g["lr"] = np.log(g.spend), np.log(g.revenue)
        m = smf.ols("lr ~ ls + C(month) + C(dow)", g).fit(cov_type="HC1")
        b = float(m.params["ls"]); lo, hi = m.conf_int().loc["ls"]
        k = g.revenue.sum() / (g.spend ** b).sum()                     # curve passes through observed totals
        recent = g[g.date >= g.date.max() - pd.Timedelta(days=90)]
        s_now = recent.spend.mean()
        avg_roas = k * s_now ** (b - 1)
        rows.append({"campaign_id": cid, "platform": g.platform.iloc[0], "campaign_name": g.campaign_name.iloc[0],
                     "elasticity_b": round(b, 3), "b_ci_low": round(lo, 3), "b_ci_high": round(hi, 3), "k": k,
                     "current_daily_spend": round(s_now), "avg_roas_now": round(avg_roas, 2),
                     "marginal_roas_now": round(b * avg_roas, 2), "r2": round(m.rsquared, 3)})
    c = pd.DataFrame(rows)
    c["verdict"] = np.select([c.marginal_roas_now >= BREAK_EVEN_ROAS * 1.10, c.marginal_roas_now < BREAK_EVEN_ROAS],
                             ["SCALE UP", "CUT BACK"], "HOLD")
    return c


def revenue_at(k, b, s):
    return k * np.power(s, b)


def optimize_budget(c: pd.DataFrame, lo=0.30, hi=2.0, budget=None):
    """Same total budget, redistributed across campaigns to maximise revenue (SLSQP, bounds = 0.3x..2x current)."""
    s0 = c.current_daily_spend.to_numpy(float)
    k, b = c.k.to_numpy(), c.elasticity_b.to_numpy()
    budget = s0.sum() if budget is None else budget
    scale = revenue_at(k, b, s0).sum()
    # optimise multipliers x (spend = x * current) so all variables are ~1 -> numerically stable
    res = minimize(lambda x: -revenue_at(k, b, x * s0).sum() / scale, np.ones(len(s0)), method="SLSQP",
                   bounds=[(lo, hi)] * len(s0), constraints=[{"type": "eq", "fun": lambda x: (x * s0).sum() / budget - 1}],
                   options={"maxiter": 500, "ftol": 1e-10})
    s1 = res.x * s0
    out = c[["campaign_id", "platform", "campaign_name"]].copy()
    out["current_daily_spend"] = s0.round(); out["optimal_daily_spend"] = s1.round()
    out["change_pct"] = ((s1 / s0 - 1) * 100).round(0)
    out["revenue_now"] = revenue_at(k, b, s0).round(); out["revenue_optimal"] = revenue_at(k, b, s1).round()
    return out, res


def profit_max_spend(c: pd.DataFrame, lo=0.2, hi=2.0):
    """Spend each campaign up to the point where marginal ROAS = break-even ROAS (profit-maximising)."""
    s0 = c.current_daily_spend.to_numpy(float); k, b = c.k.to_numpy(), c.elasticity_b.to_numpy()
    s_star = (b * k * CONTRIBUTION_MARGIN) ** (1 / (1 - b))
    s_star = np.clip(s_star, lo * s0, hi * s0)
    prof = lambda s: CONTRIBUTION_MARGIN * revenue_at(k, b, s) - s
    return s0, s_star, prof(s0).sum(), prof(s_star).sum()


def total_spend_scale_curve(c, scales=np.linspace(0.4, 1.8, 15)):
    s0 = c.current_daily_spend.to_numpy(float); k, b = c.k.to_numpy(), c.elasticity_b.to_numpy()
    return pd.DataFrame({"spend_multiplier": scales,
                         "daily_spend": [s0.sum() * x for x in scales],
                         "daily_revenue": [revenue_at(k, b, s0 * x).sum() for x in scales]}).assign(
        daily_profit=lambda t: CONTRIBUTION_MARGIN * t.daily_revenue - t.daily_spend)
