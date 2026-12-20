"""Builds and executes notebooks/01_paid_roi_attribution.ipynb and notebooks/02_social_analytics.ipynb"""
from pathlib import Path
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "notebooks").mkdir(exist_ok=True)
SETUP = """import sys, warnings; warnings.filterwarnings('ignore')
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
import os; os.chdir(ROOT); sys.path.insert(0, str(ROOT / 'src'))
import numpy as np, pandas as pd
from IPython.display import Image, display
from common import *
pd.options.display.float_format = '{:,.2f}'.format
con = get_db()"""


def build(cells, name):
    n = nbf.v4.new_notebook()
    n.cells = [nbf.v4.new_markdown_cell(c) if k == "md" else nbf.v4.new_code_cell(c) for k, c in cells]
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(n, {"metadata": {"path": str(ROOT / "notebooks")}})
    nbf.write(n, ROOT / "notebooks" / name); print("wrote", name)


build([
("md", """# 1. Paid media: which campaigns make money, and where should the next rupee go?
**Brand:** GlowLeaf (synthetic D2C skincare, India). **Spend:** Rs 11.2 Cr across 15 campaigns on 5 platforms, Jan 2025 - Nov 2026.
**Questions:** (a) which campaigns are profitable *at the margin*, (b) how should the same budget be split, (c) who really deserves credit for sales?

**Key terms.** ROAS = revenue / ad spend. Contribution margin is 55%, so **break-even ROAS = 1 / 0.55 = 1.82**."""),
("code", SETUP + "\nkpi = run_sql(con, '01_paid.sql', 'campaign_kpis'); kpi"),
("code", "run_sql(con, '01_paid.sql', 'channel_kpis')"),
("md", "## Evidence of diminishing returns (plain SQL)\nSame campaigns, split into quartiles of daily spend. ROAS falls as spend rises."),
("code", "run_sql(con, '01_paid.sql', 'spend_bands_roas')"),
("md", """## Response curves
For each campaign we fit `log(revenue) = a + b*log(spend) + month + weekday`. The coefficient **b** is the elasticity: b=0.2 means doubling spend lifts revenue only ~15%.
For a curve revenue = k * spend^b, the **marginal ROAS = b x average ROAS**."""),
("code", """import paid_roi as pr
d = pr.load_daily(); c = pr.fit_response_curves(d)
c[['campaign_name','elasticity_b','b_ci_low','b_ci_high','current_daily_spend','avg_roas_now','marginal_roas_now','verdict']]"""),
("code", "Image(str(FIGS/'01_avg_vs_marginal_roas.png'))"),
("code", "Image(str(FIGS/'02_response_curves.png'))"),
("md", """## Budget optimizer
Maximise total revenue subject to: total budget unchanged, each campaign between 0.3x and 2x of today (we do not trust the curves far outside the range we observed)."""),
("code", """opt, res = pr.optimize_budget(c)
print('converged:', res.success, '| revenue uplift at same budget: %.1f%%' % ((opt.revenue_optimal.sum()/opt.revenue_now.sum()-1)*100))
opt[['campaign_name','current_daily_spend','optimal_daily_spend','change_pct']]"""),
("code", "Image(str(FIGS/'03_budget_reallocation.png'))"),
("md", """## Attribution: who really gets the credit?
60,000 customer journeys. Models compared: last-click, first-click, linear, and **Markov chain removal effect** (remove a channel, see how much conversion probability drops)."""),
("code", """import attribution as at
j = at.parse_paths(pd.read_csv('data/raw/journeys.csv'))
spend = pd.read_csv('data/raw/campaigns_daily.csv').groupby('platform').spend.sum()
out, paid, base = at.compare(j, spend)
out[['last_click_share','first_click_share','linear_share','markov_revenue_share','removal_effect']]"""),
("code", "Image(str(FIGS/'04_attribution_models.png'))\n"),
("code", "paid[['spend_share','last_click_efficiency','markov_revenue_efficiency']]"),
("md", """## Findings
1. **Average ROAS hides waste.** 8 of 15 campaigns earn less than break-even on the next rupee, and they take ~44% of spend. Brand Keywords has the best average ROAS (8.6) but marginal ROAS is only ~1.7 because it mostly captures people who would buy anyway.
2. **Reallocating the same budget lifts revenue ~10%** (about Rs 1.8 Cr per year, Rs 1 Cr of profit). Spend moves out of brand and competitor search, site-visitor retargeting, most YouTube campaigns, mid-tier and giveaway influencers, and into Broad/Lookalike prospecting, cart abandoners, generic search and micro-influencers. Note: with a *fixed* budget the optimizer equalises marginal ROAS, so even a campaign above break-even (like Shorts Ads) can be trimmed if a better home exists.
3. **Last-click over-credits the last step.** Search + Retargeting hold 62% of credit under last-click but ~41% under Markov. Awareness channels rise from 28% to 44%. Search and Retargeting still look efficient, so this is a size correction, not a reversal.

**Caveats.** Curves are fitted on observed spend ranges (0.5x to 2x), platform revenue is self-reported and overlaps, and Markov (first-order) ignores timing. The real proof is a geo or holdout experiment on the campaigns we recommend cutting."""),
], "01_paid_roi_attribution.ipynb")

build([
("md", """# 2. Organic social: what content works and when to post
1,100 posts (840 Instagram, 260 YouTube). **Engagement rate (ER)** = (likes + comments + shares + saves) / reach.
Plan: describe -> measure content effects -> find best time *after removing content effects* -> test a prediction model on future posts."""),
("code", SETUP + "\nimport social as so\np = so.load(); p.groupby(['platform','format']).agg(posts=('er','size'), median_er=('er','median'), median_reach=('reach','median'))"),
("code", "run_sql(con, '02_social.sql', 'format_topic_summary').head(10)"),
("md", "## 1. Content effects (regression on log ER)\nEach number is the % change in ER versus the reference group, holding everything else fixed."),
("code", "eff = so.content_effects(p); eff[eff.platform=='Instagram'][['term','uplift_pct','ci_low','ci_high','significant']]"),
("code", "Image(str(FIGS/'06_content_effects.png'))"),
("md", """**Trade-off to know:** Reels have a *lower* engagement rate than carousels but about 2.4x the reach. Engagement rate is not the only goal: Reels for discovery, carousels for saves and community."""),
("md", "## 2. Best time to post\nStep 1: remove content effects (so a great Reel at 9pm does not make 9pm look good). Step 2: average the leftover by weekday x time block. Step 3: shrink thin cells and bootstrap a 95% interval."),
("code", "cells = so.best_time(p); cells[(cells.platform=='Instagram') & cells.reliable].sort_values('adj_uplift_pct', ascending=False).head(6)"),
("code", "Image(str(FIGS/'05_best_time_instagram.png'))"),
("code", "cells[(cells.platform=='YouTube') & cells.reliable].sort_values('adj_uplift_pct', ascending=False).head(5)"),
("md", "YouTube has only 260 posts, so most slots hold fewer than 15 posts. Treat YouTube timing as *directional*."),
("md", "## 3. Can we predict engagement for FUTURE posts?\nTrain on the oldest 80% of posts, test on the newest 20% (no peeking at the future)."),
("code", "met, imp = so.prediction_model(p); display(met); imp"),
("md", "Gradient boosting reaches R-squared ~0.65 on unseen future posts versus ~0.37 for a format-average baseline. Permutation importance says **format and topic matter most; hour and weekday matter little**."),
("md", "## 4. Content scorecard (engagement vs clicks)"),
("code", "sc = so.scorecard(p); sc[sc.platform=='Instagram'][['format','topic','posts','median_er_pct','median_reach','clicks_per_1k','play']]"),
("code", "Image(str(FIGS/'07_content_scorecard.png'))"),
("md", """## Findings & plan
1. **Content beats clock.** Customer reviews (+44%), skincare routines (+43%), ingredient education (+38%) and product demos (+35%) beat behind-the-scenes content; offer/sale posts are -21%. Best slot is worth only +5-10%.
2. **Post when it is worth it:** Instagram Sun 18-22, Wed 18-22, Thu 10-14 are confident winners. YouTube: Sun evening and Mon afternoon (directional).
3. **Mix:** Reels for reach, carousels for saves, reviews + demos for clicks. CTA lowers engagement ~6% but lifts site clicks ~40%, so use CTAs on posts built to sell, not on community posts.
4. **Next step:** A/B test the same creative at two slots, since observational timing effects can still hide confounders."""),
], "02_social_analytics.ipynb")
