"""Run everything:  python src/run_all.py   -> outputs/*.csv, reports/figures/*.png, outputs/summary.json, powerbi/data/*.csv"""
import json
import shutil
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import attribution as at
import paid_roi as pr
import social as so
from common import *

plt = style()


def paid_module(con, S):
    for name in ["campaign_kpis", "channel_kpis", "monthly_trend", "spend_bands_roas"]:
        run_sql(con, "01_paid.sql", name).to_csv(OUT / f"{name}.csv", index=False)
    kpi, ch = pd.read_csv(OUT / "campaign_kpis.csv"), pd.read_csv(OUT / "channel_kpis.csv")
    d = pr.load_daily()
    c = pr.fit_response_curves(d)
    c.to_csv(OUT / "response_curves.csv", index=False)
    opt, res = pr.optimize_budget(c)
    opt.to_csv(OUT / "budget_optimizer.csv", index=False)
    s0, s1, p0, p1 = pr.profit_max_spend(c)
    pm = c[["campaign_id", "platform", "campaign_name", "verdict"]].copy()
    pm["current_daily_spend"], pm["profit_max_daily_spend"] = s0.round(), s1.round()
    pm.to_csv(OUT / "profit_max_spend.csv", index=False)
    pr.total_spend_scale_curve(c).to_csv(OUT / "spend_scale_curve.csv", index=False)

    tot_sp, tot_rev = kpi.spend.sum(), kpi.revenue.sum()
    cut = c[c.verdict == "CUT BACK"]
    S["paid"] = {
        "total_spend_cr": round(tot_sp / 1e7, 2), "total_revenue_cr": round(tot_rev / 1e7, 2), "overall_roas": round(tot_rev / tot_sp, 2),
        "profit_after_ads_cr": round((tot_rev * CONTRIBUTION_MARGIN - tot_sp) / 1e7, 2), "break_even_roas": round(BREAK_EVEN_ROAS, 2),
        "campaigns_below_break_even_marginal": int(len(cut)), "campaigns_total": int(len(c)),
        "spend_share_in_cut_back_pct": round(kpi[kpi.campaign_id.isin(cut.campaign_id)].spend.sum() / tot_sp * 100, 1),
        "youtube_roas": float(ch.set_index("platform").loc["YouTube Ads", "roas"]),
        "optimizer_success": bool(res.success),
        "same_budget_revenue_uplift_pct": round((opt.revenue_optimal.sum() / opt.revenue_now.sum() - 1) * 100, 1),
        "same_budget_extra_revenue_cr_per_year": round((opt.revenue_optimal.sum() - opt.revenue_now.sum()) * 365 / 1e7, 2),
        "same_budget_extra_profit_cr_per_year": round((opt.revenue_optimal.sum() - opt.revenue_now.sum()) * 365 * CONTRIBUTION_MARGIN / 1e7, 2),
        "profit_max_extra_profit_cr_per_year": round((p1 - p0) * 365 / 1e7, 2),
        "profit_max_daily_spend_change_pct": round((s1.sum() / s0.sum() - 1) * 100, 1),
    }
    # ---- charts
    x = np.arange(len(c)); fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.bar(x - .2, c.avg_roas_now, .4, color=NAVY, label="Average ROAS (what dashboards show)")
    ax.bar(x + .2, c.marginal_roas_now, .4, color=np.where(c.marginal_roas_now < BREAK_EVEN_ROAS, RED, TEAL), label="Marginal ROAS (what the NEXT rupee earns)")
    ax.axhline(BREAK_EVEN_ROAS, color="black", ls="--"); ax.text(len(c) - .5, BREAK_EVEN_ROAS + .15, "break-even 1.82", ha="right")
    ax.set_xticks(x); ax.set_xticklabels(c.campaign_name, rotation=40, ha="right"); ax.legend(loc="upper right"); ax.set_title("Average vs marginal ROAS per campaign (red = losing money at the margin)")
    save_fig(fig, "01_avg_vs_marginal_roas")

    fig, axs = plt.subplots(2, 3, figsize=(12, 6.5))
    for a, cid in zip(axs.ravel(), ["C01", "C05", "C06", "C10", "C13", "C02"]):
        r = c[c.campaign_id == cid].iloc[0]; g = d[d.campaign_id == cid]
        ss = np.linspace(g.spend.min() * .8, g.spend.max() * 1.1, 80)
        a.scatter(g.spend, g.revenue, s=6, color=GREY, alpha=.35)
        a.plot(ss, pr.revenue_at(r.k, r.elasticity_b, ss), color=NAVY, lw=2.2)
        a.scatter([r.current_daily_spend], [pr.revenue_at(r.k, r.elasticity_b, r.current_daily_spend)], color=RED, s=60, zorder=5)
        a.set_title(f"{r.campaign_name}\nb={r.elasticity_b:.2f}, marginal ROAS {r.marginal_roas_now:.1f}", fontsize=9)
        a.set_xlabel("daily spend"); a.set_ylabel("daily revenue")
    fig.suptitle("Response curves: each extra rupee earns less than the last (red dot = today)", fontweight="bold")
    save_fig(fig, "02_response_curves")

    o = opt.sort_values("change_pct"); fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.barh(o.campaign_name, o.change_pct, color=np.where(o.change_pct > 0, TEAL, RED)); ax.axvline(0, color="black", lw=1)
    ax.set_title(f"Same total budget, smarter split: +{S['paid']['same_budget_revenue_uplift_pct']}% revenue"); ax.set_xlabel("% change in daily spend")
    save_fig(fig, "03_budget_reallocation")
    return c, opt


def attribution_module(S):
    j = at.parse_paths(pd.read_csv(RAW / "journeys.csv"))
    spend = pd.read_csv(RAW / "campaigns_daily.csv").groupby("platform").spend.sum()
    out, paid, base = at.compare(j, spend)
    out.round(4).to_csv(OUT / "attribution_compare.csv"); paid.round(3).to_csv(OUT / "attribution_paid_efficiency.csv")
    sh = out[["last_click_share", "first_click_share", "linear_share", "markov_revenue_share"]]
    S["attribution"] = {"journeys": int(len(j)), "conversion_rate_pct": round(j.converted.mean() * 100, 1),
                        "search_last_click_share_pct": round(sh.loc["Google Search", "last_click_share"] * 100, 1),
                        "search_markov_share_pct": round(sh.loc["Google Search", "markov_revenue_share"] * 100, 1),
                        "retargeting_last_click_share_pct": round(sh.loc["Meta Retargeting", "last_click_share"] * 100, 1),
                        "retargeting_markov_share_pct": round(sh.loc["Meta Retargeting", "markov_revenue_share"] * 100, 1),
                        "awareness_last_click_share_pct": round(sh.loc[["YouTube Ads", "Instagram Influencer", "Meta Prospecting"], "last_click_share"].sum() * 100, 1),
                        "awareness_markov_share_pct": round(sh.loc[["YouTube Ads", "Instagram Influencer", "Meta Prospecting"], "markov_revenue_share"].sum() * 100, 1),
                        "organic_social_markov_share_pct": round(sh.loc["Organic Social", "markov_revenue_share"] * 100, 1)}
    fig, ax = plt.subplots(figsize=(10, 4.8)); w = .2; x = np.arange(len(sh))
    for i, (col, lab, colr) in enumerate([("last_click_share", "Last-click", RED), ("first_click_share", "First-click", AMBER),
                                          ("linear_share", "Linear", GREY), ("markov_revenue_share", "Markov (removal effect)", TEAL)]):
        ax.bar(x + (i - 1.5) * w, sh[col] * 100, w, label=lab, color=colr)
    ax.set_xticks(x); ax.set_xticklabels(sh.index, rotation=20); ax.set_ylabel("% of revenue credit"); ax.legend(); ax.set_title("Who gets credit depends on the attribution model")
    save_fig(fig, "04_attribution_models")
    return out, paid


def social_module(S):
    p = so.load()
    eff = so.content_effects(p); eff.to_csv(OUT / "content_effects.csv", index=False)
    cells = so.best_time(p); cells.to_csv(OUT / "best_time_cells.csv", index=False)
    top = (cells[cells.reliable].sort_values(["platform", "adj_uplift_pct"], ascending=[True, False]).groupby("platform").head(3))
    top.to_csv(OUT / "best_time_top.csv", index=False)
    met, imp = so.prediction_model(p); met.to_csv(OUT / "prediction_metrics.csv", index=False); imp.to_csv(OUT / "feature_importance.csv", index=False)
    sc = so.scorecard(p); sc.to_csv(OUT / "content_scorecard.csv", index=False)
    v = so.viral(p); v[v.viral].sort_values("reach", ascending=False).head(40)[["post_id", "platform", "format", "topic", "posted_at", "reach", "er"]].to_csv(OUT / "viral_posts.csv", index=False)

    ig = eff[eff.platform == "Instagram"]; g = lambda t: float(ig[ig.term.str.startswith(t)].uplift_pct.iloc[0])
    fm = p[p.platform == "Instagram"].groupby("format").agg(er=("er", "median"), reach=("reach", "median"))
    S["social"] = {"posts": int(len(p)), "ig_reel_reach_vs_carousel_x": round(fm.loc["Reel", "reach"] / fm.loc["Carousel", "reach"], 1),
                   "ig_carousel_er_vs_reel_pct": round((fm.loc["Carousel", "er"] / fm.loc["Reel", "er"] - 1) * 100, 0),
                   "topic_customer_review_uplift_pct": round(g("Topic: Customer Review"), 0), "topic_offer_uplift_pct": round(g("Topic: Offer / Sale"), 0),
                   "cta_er_effect_pct": round(g("has_cta"), 1),
                   "model_r2_gb": float(met.set_index("model").loc["Gradient boosting", "r2_future_posts"]),
                   "model_r2_baseline": float(met.set_index("model").loc["Average by platform+format", "r2_future_posts"]),
                   "top_slots": {pl: [f"{r.weekday} {r.block} (+{r.adj_uplift_pct:.1f}%)" for r in gg.itertuples()] for pl, gg in top.groupby("platform")},
                   "importance_top3": imp.feature.head(3).tolist(), "viral_posts": int(v.viral.sum())}
    # ---- charts
    for plat in ["Instagram", "YouTube"]:
        c = cells[cells.platform == plat]
        grid = c.pivot(index="weekday", columns="block", values="adj_uplift_pct").reindex(index=so.DAYS, columns=so.BLOCKS)
        cnt = c.pivot(index="weekday", columns="block", values="count").reindex(index=so.DAYS, columns=so.BLOCKS)
        win = c.pivot(index="weekday", columns="block", values="confident_win").reindex(index=so.DAYS, columns=so.BLOCKS)
        fig, ax = plt.subplots(figsize=(7.5, 4.6)); im = ax.imshow(grid.values.astype(float), cmap="RdYlGn", vmin=-12, vmax=12, aspect="auto")
        for i in range(7):
            for k in range(5):
                v_ = grid.values[i, k]; n_ = cnt.values[i, k]
                if pd.notna(v_):
                    ax.text(k, i, f"{v_:+.0f}%{'*' if win.values[i, k] is True or win.values[i, k] == True else ''}\nn={int(n_)}", ha="center", va="center", fontsize=8)
        ax.set_xticks(range(5)); ax.set_xticklabels(so.BLOCKS); ax.set_yticks(range(7)); ax.set_yticklabels(so.DAYS); ax.grid(False)
        ax.set_title(f"{plat}: engagement uplift by posting slot (content-adjusted)\n* = confident win (95% CI above 0, n>=8)", fontsize=10)
        fig.colorbar(im, ax=ax, shrink=.8); save_fig(fig, f"05_best_time_{plat.lower()}")
    e2 = ig[ig.term.str.startswith(("Topic", "Format"))].sort_values("uplift_pct")
    fig, ax = plt.subplots(figsize=(9, 4.5)); yy = np.arange(len(e2))
    ax.barh(yy, e2.uplift_pct, color=np.where(e2.uplift_pct > 0, TEAL, RED), xerr=[e2.uplift_pct - e2.ci_low, e2.ci_high - e2.uplift_pct], ecolor=GREY)
    ax.set_yticks(yy); ax.set_yticklabels(e2.term); ax.axvline(0, color="black", lw=1); ax.set_xlabel("% change in engagement rate (95% CI)")
    ax.set_title("Instagram: what moves engagement rate (controlling for everything else)"); save_fig(fig, "06_content_effects")
    s2 = sc[sc.platform == "Instagram"]; fig, ax = plt.subplots(figsize=(9, 5)); cmap = {"Reel": NAVY, "Carousel": TEAL, "Static Image": AMBER}
    for f, gg in s2.groupby("format"):
        ax.scatter(gg.median_er_pct, gg.clicks_per_1k, s=gg.median_reach / 250, color=cmap[f], alpha=.7, label=f)
        for r in gg.itertuples(): ax.annotate(r.topic, (r.median_er_pct, r.clicks_per_1k), fontsize=7)
    ax.set_xlabel("median engagement rate %"); ax.set_ylabel("site clicks per 1,000 reach"); ax.legend(title="format (bubble = reach)"); ax.set_title("Instagram content scorecard")
    save_fig(fig, "07_content_scorecard")
    return p


def main():
    ensure_dirs(); con = get_db(); S = {}
    paid_module(con, S); attribution_module(S); social_module(S)
    (OUT / "summary.json").write_text(json.dumps(S, indent=2, default=str))
    print(json.dumps(S, indent=2, default=str))
    # ---- Power BI tables
    pb = ROOT / "powerbi" / "data"
    for f in OUT.glob("*.csv"):
        shutil.copy(f, pb / f.name)
    for n in ["campaigns_daily", "social_posts"]:
        shutil.copy(RAW / f"{n}.csv", pb / f"{n}.csv")


if __name__ == "__main__":
    main()
