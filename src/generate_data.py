"""
Synthetic marketing data for GLOWLEAF (an Indian D2C skincare brand), Jan-2025 .. Nov-2026.

  data/raw/campaigns_daily.csv  paid ads, 1 row = 1 campaign x 1 day (platform-reported numbers)
  data/raw/journeys.csv         customer journeys across channels (for multi-touch attribution)
  data/raw/social_posts.csv     Instagram + YouTube organic posts with their results

Hidden truths we planted (so analysis has something real to discover):
  * every campaign has diminishing returns (revenue ~ spend^b); some are far past the point where an extra rupee pays back
  * platform ROAS flatters retargeting/brand-search (they harvest demand that awareness channels created)
  * posting time and content format/topic change engagement in a measurable way
"""
from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(2026)
OUT = Path(__file__).resolve().parents[1] / "data" / "raw"
OUT.mkdir(parents=True, exist_ok=True)
START, END = pd.Timestamp("2025-01-01"), pd.Timestamp("2026-11-30")
DAYS = pd.date_range(START, END)

# --------------------------------------------------------------------------- 1. PAID CAMPAIGNS
# id, channel, name, objective, base daily spend, target ROAS at that spend, elasticity b, aov, cvr, ctr, start
C = [
 ("C01", "Google Search", "Brand Keywords",        "Capture demand", 9000, 9.0, 0.18, 820, .060, .120, "2025-01-01"),
 ("C02", "Google Search", "Generic Skincare",      "Prospecting",    14000, 3.2, 0.70, 860, .022, .045, "2025-01-01"),
 ("C03", "Google Search", "Competitor Keywords",   "Prospecting",    6000, 1.5, 0.60, 880, .015, .040, "2025-02-15"),
 ("C04", "Meta Retargeting", "Cart Abandoners",    "Retargeting",    5000, 7.0, 0.50, 840, .060, .030, "2025-01-01"),
 ("C05", "Meta Retargeting", "Site Visitors 30d",  "Retargeting",    8000, 4.0, 0.30, 830, .045, .028, "2025-01-01"),
 ("C06", "Meta Prospecting", "Lookalike 1%",       "Prospecting",    18000, 2.6, 0.85, 850, .018, .012, "2025-01-01"),
 ("C07", "Meta Prospecting", "Interest: Skincare", "Prospecting",    15000, 2.4, 0.85, 850, .017, .011, "2025-01-01"),
 ("C08", "Meta Prospecting", "Broad (Advantage+)", "Prospecting",    12000, 2.8, 0.88, 860, .019, .012, "2025-03-01"),
 ("C09", "Meta Prospecting", "Reels Creative Test","Prospecting",    7000, 1.6, 0.90, 840, .014, .010, "2025-09-01"),
 ("C10", "YouTube Ads", "In-stream Skippable",     "Awareness",      16000, 1.3, 0.90, 870, .006, .004, "2025-01-01"),
 ("C11", "YouTube Ads", "Shorts Ads",              "Awareness",      9000, 2.0, 0.95, 850, .009, .007, "2025-04-01"),
 ("C12", "YouTube Ads", "Discovery",               "Awareness",      6000, 1.4, 0.90, 860, .007, .005, "2025-01-01"),
 ("C13", "Instagram Influencer", "Micro-influencers", "Awareness",   10000, 3.0, 0.90, 840, .012, .015, "2025-02-01"),
 ("C14", "Instagram Influencer", "Mid-tier creators", "Awareness",   12000, 2.0, 0.85, 850, .011, .014, "2025-02-01"),
 ("C15", "Instagram Influencer", "Giveaway collabs",  "Awareness",   5000, 1.2, 0.80, 800, .010, .018, "2025-06-01"),
]
season_m = {1: .95, 2: .92, 3: 1.0, 4: .98, 5: .95, 6: .92, 7: .95, 8: 1.02, 9: 1.05, 10: 1.30, 11: 1.25, 12: 1.10}
dow_m = np.array([.97, .98, 1.0, 1.0, 1.04, 1.06, 1.05])
rows = []
for cid, ch, name, obj, sp0, roas0, b, aov, cvr, ctr, start in C:
    d = DAYS[DAYS >= pd.Timestamp(start)]
    n = len(d)
    # weekly "pacing" swings + sale-event boosts give us the spend variation needed to learn response curves
    week_f = np.exp(rng.normal(0, 0.38, (n + 6) // 7 + 1))
    pace = np.repeat(week_f, 7)[:n] * np.exp(rng.normal(0, 0.12, n))
    event = np.where(((d.month == 10) & (d.day >= 15)) | ((d.month == 11) & (d.day <= 15)), 1.35, 1.0)
    spend = sp0 * pace * event
    season = np.array([season_m[m] for m in d.month]) * dow_m[d.dayofweek]
    k = sp0 * roas0 / aov / (sp0 ** b)                          # orders = k * spend^b * season
    mu = k * spend ** b * season
    orders = rng.poisson(mu * np.exp(rng.normal(0, 0.10, n)))
    revenue = orders * aov * rng.normal(1, 0.04, n)
    clicks = np.maximum(orders, np.round(orders / cvr * rng.normal(1, 0.06, n))).astype(int)
    impressions = np.round(clicks / ctr * rng.normal(1, 0.05, n)).astype(int)
    rows.append(pd.DataFrame({"date": d, "campaign_id": cid, "platform": ch, "campaign_name": name, "objective": obj,
                              "spend": spend.round(0), "impressions": impressions, "clicks": clicks,
                              "orders": orders, "revenue": revenue.round(0)}))
camp = pd.concat(rows, ignore_index=True)
camp["date"] = camp.date.dt.date
camp.to_csv(OUT / "campaigns_daily.csv", index=False)

# --------------------------------------------------------------------------- 2. CUSTOMER JOURNEYS (attribution)
CH = ["Organic Social", "Instagram Influencer", "YouTube Ads", "Meta Prospecting", "Google Search", "Meta Retargeting"]
first_p = np.array([.22, .18, .20, .25, .15, .0]); first_p /= first_p.sum()
mid_p = np.array([.18, .10, .10, .20, .22, .20]); mid_p /= mid_p.sum()
last_p = np.array([.10, .06, .05, .12, .37, .30]); last_p /= last_p.sum()
lift = {"Organic Social": .35, "Instagram Influencer": .70, "YouTube Ads": .60, "Meta Prospecting": .40, "Google Search": .35, "Meta Retargeting": .20}
J = []
N_J = 60000
lengths = np.clip(1 + rng.poisson(1.3, N_J), 1, 6)
for i in range(N_J):
    L = lengths[i]
    if L == 1:
        path = [rng.choice(CH, p=(first_p + last_p) / (first_p + last_p).sum())]
    else:
        path = [rng.choice(CH, p=first_p)] + [rng.choice(CH, p=mid_p) for _ in range(L - 2)] + [rng.choice(CH, p=last_p)]
    uniq = set(path)
    logit = -3.55 + sum(lift[c] for c in uniq) + 0.30 * (len(uniq) >= 3)
    if {"YouTube Ads", "Instagram Influencer"} & uniq and "Google Search" in uniq:
        logit += 0.35                                              # awareness + search synergy
    conv = rng.random() < 1 / (1 + np.exp(-logit))
    J.append((f"J{i+1:06d}", " > ".join(path), len(path), int(conv),
              round(float(rng.lognormal(6.7, 0.35)), 0) if conv else 0.0))
pd.DataFrame(J, columns=["journey_id", "path", "n_touches", "converted", "revenue"]).to_csv(OUT / "journeys.csv", index=False)

# --------------------------------------------------------------------------- 3. ORGANIC SOCIAL POSTS
def post_dates(n):
    d = START + pd.to_timedelta(rng.integers(0, (END - START).days, n), unit="D")
    hr = rng.choice(np.arange(7, 24), n, p=(lambda a: a / a.sum())(np.array([2, 3, 4, 5, 6, 6, 6, 5, 5, 5, 6, 7, 7, 6, 5, 4, 3], dtype=float)))
    mi = rng.integers(0, 60, n)
    return pd.to_datetime(d.normalize()) + pd.to_timedelta(hr, unit="h") + pd.to_timedelta(mi, unit="m")

topics = {  # reach multiplier, engagement multiplier, save mult, click mult
    "Customer Review":      (1.00, 1.20, 1.0, 1.4), "Product Demo": (1.05, 1.10, 1.1, 1.3),
    "Skincare Routine":     (1.20, 1.15, 1.4, 1.0), "Ingredient Education": (.95, 1.05, 1.8, .8),
    "Behind the Scenes":    (.85, .90, .6, .5), "Offer / Sale": (.80, .70, .5, 1.8), "Founder Story": (.90, 1.00, .8, .6)}
tnames = list(topics)
tprob = np.array([.15, .17, .20, .17, .12, .11, .08]); tprob /= tprob.sum()
IG_FMT = {"Reel": (.55, .045, 1.0), "Carousel": (.22, .060, 2.0), "Static Image": (.18, .035, .8)}      # reach rate, ER, save mult
YT_FMT = {"Short": (1.40, .035, 1.0), "Long Video": (.45, .050, 1.0)}
IG_WD = np.array([1.00, 1.03, 1.05, 1.08, 1.00, .95, 1.10])
YT_WD = np.array([.95, .95, .97, 1.0, 1.05, 1.18, 1.20])

def hour_mult(h, platform):
    if platform == "Instagram":
        return np.interp(h, [7, 9, 12, 14, 17, 19, 21, 23], [.80, .85, 1.10, 1.05, .95, 1.20, 1.28, .85])
    return np.interp(h, [7, 10, 12, 15, 18, 20, 22, 23], [.85, 1.15, 1.20, .95, 1.00, 1.18, 1.05, .80])

def make(platform, n):
    ts = post_dates(n)
    fm = IG_FMT if platform == "Instagram" else YT_FMT
    fnames = list(fm)
    fmt = rng.choice(fnames, n, p=[.45, .30, .25] if platform == "Instagram" else [.60, .40])
    topic = rng.choice(tnames, n, p=tprob)
    cap = np.clip(rng.normal(150, 70, n), 10, 400).round().astype(int)
    tags = np.clip(rng.poisson(7, n), 0, 20)
    cta = (rng.random(n) < .45).astype(int)
    days = (ts - START).days.to_numpy()
    followers = (40000 + 80000 * (1 - np.exp(-days / 400)) if platform == "Instagram" else 12000 + 38000 * (1 - np.exp(-days / 450))).round()
    wd = ts.dayofweek.to_numpy(); hr = ts.hour.to_numpy()
    tm = (IG_WD if platform == "Instagram" else YT_WD)[wd] * hour_mult(hr, platform)
    reach_rate = np.array([fm[f][0] for f in fmt]); er0 = np.array([fm[f][1] for f in fmt]); save_m = np.array([fm[f][2] for f in fmt])
    t_reach = np.array([topics[t][0] for t in topic]); t_er = np.array([topics[t][1] for t in topic])
    t_save = np.array([topics[t][2] for t in topic]); t_click = np.array([topics[t][3] for t in topic])
    cap_eff = np.exp(-((cap - 150) / 160) ** 2 * 0.35)
    tag_eff = np.exp(-((tags - 7) / 9) ** 2 * 0.30)
    viral = np.where(rng.random(n) < 0.04, rng.uniform(4, 9, n), 1.0)
    noise = np.exp(rng.normal(0, 0.33, n))
    reach = (followers * reach_rate * t_reach * tm * viral * noise).round().astype(int)
    er = er0 * t_er * np.sqrt(tm) * cap_eff * tag_eff * np.where(cta == 1, .94, 1.0) * np.exp(rng.normal(0, 0.12, n)) / np.sqrt(viral)
    eng = reach * er
    likes = rng.poisson(eng * .70); comments = rng.poisson(eng * .04); shares = rng.poisson(eng * .08 * (1 + .3 * (fmt == "Reel")))
    saves = rng.poisson(eng * .18 * save_m * t_save / 1.0 * .6)
    clicks = rng.poisson(reach * .004 * t_click * np.where(cta == 1, 1.45, 1.0))
    gained = rng.poisson(reach * .0035 * (t_er) * np.where(np.isin(fmt, ["Reel", "Short"]), 1.6, 1.0))
    df = pd.DataFrame({"post_id": [f"{platform[:2].upper()}{i+1:04d}" for i in range(n)], "platform": platform,
                       "posted_at": ts, "format": fmt, "topic": topic, "caption_len": cap, "hashtags": tags, "has_cta": cta,
                       "followers_at_post": followers.astype(int), "reach": reach,
                       "impressions": (reach * rng.uniform(1.15, 1.45, n)).round().astype(int),
                       "likes": likes, "comments": comments, "shares": shares, "saves": saves,
                       "site_clicks": clicks, "followers_gained": gained})
    is_vid = np.isin(fmt, ["Reel", "Short", "Long Video"])
    df["video_views"] = np.where(is_vid, (reach * rng.uniform(.85, 1.1, n)).round(), 0).astype(int)
    wp = np.where(fmt == "Long Video", rng.normal(.42, .08, n), np.where(is_vid, rng.normal(.82, .07, n), np.nan))
    df["avg_watch_pct"] = np.clip(wp, .1, 1.0).round(3)
    return df

posts = pd.concat([make("Instagram", 840), make("YouTube", 260)], ignore_index=True).sort_values("posted_at")
posts.to_csv(OUT / "social_posts.csv", index=False)
print(f"campaign rows={len(camp):,}  spend=Rs {camp.spend.sum()/1e7:.2f} Cr  revenue=Rs {camp.revenue.sum()/1e7:.2f} Cr  "
      f"journeys={N_J:,} (conv {pd.read_csv(OUT/'journeys.csv').converted.mean():.1%})  posts={len(posts)}")
