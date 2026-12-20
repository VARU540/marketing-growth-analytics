"""GlowLeaf Marketing Growth Analytics - live demo app.   Run:  streamlit run app/streamlit_app.py"""
import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
MARGIN, BE = 0.55, 1 / 0.55
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
BLOCKS = ["06-10", "10-14", "14-18", "18-22", "22-24"]

st.set_page_config(page_title="GlowLeaf Marketing Analytics", page_icon="📈", layout="wide")


@st.cache_data
def load():
    S = json.loads((OUT / "summary.json").read_text())
    r = {n: pd.read_csv(OUT / f"{n}.csv") for n in ["response_curves", "campaign_kpis", "attribution_compare", "attribution_paid_efficiency",
                                                     "best_time_cells", "content_effects", "content_scorecard", "prediction_metrics", "spend_scale_curve"]}
    return S, r


S, R = load()
st.title("GlowLeaf: where should the next marketing rupee go?")
st.caption("Synthetic D2C skincare brand, Jan 2025 - Nov 2026. Paid ads, customer journeys and 1,100 Instagram/YouTube posts.")
t1, t2, t3, t4 = st.tabs(["Summary", "Paid ROI & budget simulator", "Attribution", "Social: what & when"])

with t1:
    p, a, s = S["paid"], S["attribution"], S["social"]
    c = st.columns(4)
    c[0].metric("Ad spend", f"Rs {p['total_spend_cr']} Cr"); c[1].metric("Revenue (platform-reported)", f"Rs {p['total_revenue_cr']} Cr")
    c[2].metric("Overall ROAS", p["overall_roas"], help="Break-even ROAS is 1.82 at 55% contribution margin"); c[3].metric("Profit after ads", f"Rs {p['profit_after_ads_cr']} Cr")
    st.subheader("Four findings")
    st.markdown(f"""
1. **{p['campaigns_below_break_even_marginal']} of {p['campaigns_total']} campaigns are past break-even at the margin**, and they absorb **{p['spend_share_in_cut_back_pct']}%** of spend. Average ROAS hides this.
2. **Same budget, smarter split:** +{p['same_budget_revenue_uplift_pct']}% revenue, about **Rs {p['same_budget_extra_profit_cr_per_year']} Cr extra profit per year** (model-based, within 0.3x-2x of today's spend).
3. **Last-click over-credits harvesting channels:** Search + Retargeting get {a['search_last_click_share_pct'] + a['retargeting_last_click_share_pct']:.0f}% of credit under last-click but {a['search_markov_share_pct'] + a['retargeting_markov_share_pct']:.0f}% under Markov attribution; awareness channels go from {a['awareness_last_click_share_pct']}% to {a['awareness_markov_share_pct']}%.
4. **Content beats timing:** format and topic drive engagement far more than posting hour. Customer-review posts get **+{s['topic_customer_review_uplift_pct']:.0f}%** engagement; offer posts **{s['topic_offer_uplift_pct']:.0f}%**. Carousels engage {s['ig_carousel_er_vs_reel_pct']:.0f}% more, but Reels reach {s['ig_reel_reach_vs_carousel_x']}x more people.
""")

with t2:
    st.subheader("Average ROAS vs marginal ROAS")
    rc = R["response_curves"].merge(R["campaign_kpis"][["campaign_id", "spend", "revenue", "roas"]], on="campaign_id")
    view = rc[["campaign_name", "platform", "current_daily_spend", "avg_roas_now", "marginal_roas_now", "elasticity_b", "verdict"]].rename(columns={
        "campaign_name": "Campaign", "platform": "Platform", "current_daily_spend": "Daily spend (Rs)", "avg_roas_now": "Avg ROAS",
        "marginal_roas_now": "Marginal ROAS", "elasticity_b": "Elasticity b", "verdict": "Verdict"})
    st.dataframe(view.style.map(lambda v: "color:#D1495B;font-weight:bold" if v == "CUT BACK" else ("color:#2A9D8F;font-weight:bold" if v == "SCALE UP" else ""), subset=["Verdict"]),
                 hide_index=True, width="stretch")
    st.info("Marginal ROAS = what the NEXT rupee returns. Break-even is 1.82. Below it, spending more loses money even if average ROAS looks great.")
    st.subheader("Budget simulator")
    st.caption("Scale each platform's daily spend and see model-implied revenue and profit. Curves: revenue = k x spend^b, fitted per campaign.")
    cols = st.columns(5); mult = {}
    for col, plat in zip(cols, sorted(rc.platform.unique())):
        mult[plat] = col.slider(plat, 0.3, 2.0, 1.0, 0.05)
    s0 = rc.current_daily_spend.to_numpy(float); m = rc.platform.map(mult).to_numpy(float)
    rev0 = (rc.k * s0 ** rc.elasticity_b).sum(); rev1 = (rc.k * (s0 * m) ** rc.elasticity_b).sum()
    sp0, sp1 = s0.sum(), (s0 * m).sum(); pr0, pr1 = MARGIN * rev0 - sp0, MARGIN * rev1 - sp1
    k = st.columns(3)
    k[0].metric("Daily spend", f"Rs {sp1:,.0f}", f"{sp1 - sp0:+,.0f}"); k[1].metric("Daily revenue", f"Rs {rev1:,.0f}", f"{rev1 - rev0:+,.0f}")
    k[2].metric("Daily profit after ads", f"Rs {pr1:,.0f}", f"{pr1 - pr0:+,.0f}")
    st.caption(f"Per year at this setting: profit change about Rs {(pr1 - pr0) * 365 / 1e7:+.2f} Cr.")
    sc = R["spend_scale_curve"]
    ch = alt.Chart(sc).mark_line(color="#1F3A5F").encode(x=alt.X("spend_multiplier", title="Total spend vs today (1.0 = today)"), y=alt.Y("daily_profit", title="Daily profit after ads (Rs)"))
    st.altair_chart(ch, width="stretch")

with t3:
    st.subheader("Who gets credit depends on the model")
    a = R["attribution_compare"].rename(columns={"Unnamed: 0": "channel"})
    long = a.melt(id_vars="channel", value_vars=["last_click_share", "first_click_share", "linear_share", "markov_revenue_share"], var_name="model", value_name="share")
    long["model"] = long.model.map({"last_click_share": "Last-click", "first_click_share": "First-click", "linear_share": "Linear", "markov_revenue_share": "Markov"})
    st.altair_chart(alt.Chart(long).mark_bar().encode(x=alt.X("model:N", title=None), y=alt.Y("share:Q", axis=alt.Axis(format="%"), title="Share of revenue credit"),
                    color="model:N", column=alt.Column("channel:N", title=None)).properties(width=95), width="content")
    st.markdown("**Reading it:** last-click hands most of the credit to Google Search and Retargeting, the channels closest to the purchase. "
                "Markov attribution asks what would be lost if a channel disappeared, and moves credit toward awareness channels. "
                "Even then, search and retargeting still look efficient, so this is a correction of size, not a reversal.")
    st.dataframe(R["attribution_paid_efficiency"].rename(columns={"Unnamed: 0": "channel"})[["channel", "spend_share", "last_click_efficiency", "markov_revenue_efficiency"]], hide_index=True)

with t4:
    plat = st.radio("Platform", ["Instagram", "YouTube"], horizontal=True)
    c = R["best_time_cells"]; c = c[c.platform == plat]
    st.subheader(f"Best time to post on {plat}")
    c = c.assign(label=c.adj_uplift_pct.round(0).astype(int).astype(str) + "%")
    base = alt.Chart(c).encode(x=alt.X("block:N", sort=BLOCKS, title="Time block (IST)"), y=alt.Y("weekday:N", sort=DAYS, title=None))
    heat = base.mark_rect().encode(color=alt.Color("adj_uplift_pct:Q", scale=alt.Scale(scheme="redyellowgreen", domain=[-12, 12]), title="Uplift %"))
    txt = base.mark_text(fontSize=11).encode(text="label:N")
    st.altair_chart(heat + txt, width="stretch")
    top = c[c.reliable].sort_values("adj_uplift_pct", ascending=False).head(3)
    st.markdown("**Top slots:** " + ", ".join(f"{r.weekday} {r.block} (+{r.adj_uplift_pct:.1f}%{' confident' if r.confident_win else ', directional'})" for r in top.itertuples()))
    st.caption("Uplift is measured after removing the effect of format, topic, caption length, hashtags and CTA, so a slot is not credited for the content posted in it.")
    st.subheader("What content works")
    e = R["content_effects"]; e = e[(e.platform == plat) & e.term.str.contains("Topic|Format")].sort_values("uplift_pct")
    st.altair_chart(alt.Chart(e).mark_bar().encode(x=alt.X("uplift_pct:Q", title="% change in engagement rate"), y=alt.Y("term:N", sort=None, title=None),
                    color=alt.condition("datum.uplift_pct > 0", alt.value("#2A9D8F"), alt.value("#D1495B"))), width="stretch")
    st.dataframe(R["content_scorecard"].query("platform == @plat")[["format", "topic", "posts", "median_er_pct", "median_reach", "clicks_per_1k", "play"]], hide_index=True, width="stretch")
    st.caption(f"Prediction model on future posts: R-squared {S['social']['model_r2_gb']:.2f} vs {S['social']['model_r2_baseline']:.2f} for a format-average baseline.")
