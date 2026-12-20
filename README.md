# GlowLeaf Marketing Growth Analytics
**Where should the next marketing rupee go, which content works, and when should we post?**
An end-to-end project on paid media ROI, multi-touch attribution and Instagram/YouTube analytics for a (synthetic) Indian D2C skincare brand.
Stack: SQL, Python (pandas, statsmodels, scipy, scikit-learn), Streamlit app, Power BI.

## Business context
GlowLeaf spent **Rs 11.2 Cr** on ads across Google, Meta, YouTube and influencers (Jan 2025 - Nov 2026) and posts on Instagram and YouTube.
The CMO asks: *"Which campaigns actually make money? Who deserves credit for sales? What should we post, and when?"*

## Data (data/raw, synthetic)
| File | 1 row = | Size |
|---|---|---|
| `campaigns_daily.csv` | one campaign on one day (spend, impressions, clicks, orders, revenue) | 9,835 |
| `journeys.csv` | one customer journey (channel path, converted, revenue) | 60,000 |
| `social_posts.csv` | one Instagram/YouTube post with results | 1,100 |

Assumption: contribution margin 55%, so **break-even ROAS = 1.82**.

## What is inside (3 modules)
1. **Paid ROI** (`src/paid_roi.py`): KPIs in SQL, then per-campaign **response curves** `revenue = k x spend^b` (diminishing returns), **marginal ROAS** = b x average ROAS, and a **budget optimizer** (SLSQP).
2. **Attribution** (`src/attribution.py`): last-click, first-click, linear and **Markov-chain removal effect** on 60,000 journeys.
3. **Social analytics** (`src/social.py`): regression for content effects, **content-adjusted best-time heatmap** with bootstrap CIs and shrinkage, a gradient-boosting model tested on **future posts**, a content scorecard.

## Results
| Question | Answer |
|---|---|
| Are all campaigns profitable at the margin? | **No.** 8 of 15 earn less than break-even on the next rupee and take **44% of spend**. Brand Keywords has ROAS 8.6 but marginal ROAS 1.7. |
| Same budget, better split? | **+10.1% revenue** (about Rs 1.8 Cr/yr, Rs 1.0 Cr profit). Profit-max spending adds about Rs 1.2 Cr/yr profit but needs +28% budget. |
| Who gets credit? | Search + Retargeting: 62% under last-click vs **41% under Markov**. Awareness channels: 28% vs **44%**. |
| What content works? | Customer review **+44%**, routine **+43%**, ingredient education **+38%**, demo **+35%** engagement; offer posts **-21%**. Carousels engage 52% more, Reels reach 2.4x more. |
| When to post? | Instagram: Sun 18-22 (+10%), Wed 18-22 (+8%), Thu 10-14 (+6%), all with 95% CI above 0. YouTube is directional (260 posts). Timing is worth +5-10%, content far more. |
| Can we predict engagement? | R-squared **0.65** on the newest 20% of posts vs 0.37 for a format-average baseline. |

## Run
```bash
pip install -r requirements.txt
python src/generate_data.py      # makes data/raw/*.csv
python src/run_all.py            # outputs/*.csv, reports/figures/*.png, outputs/summary.json, powerbi/data
python src/make_notebooks.py     # executes the 2 notebooks
streamlit run app/streamlit_app.py
```
**Deploy the app (free):** push to GitHub -> share.streamlit.io -> New app -> repo, branch `main`, file `app/streamlit_app.py`. Commit the `outputs/` folder so the app can read it.

## Repository map
```
data/raw/        3 CSVs            sql/   01_paid.sql, 02_social.sql
src/             generate_data, common, paid_roi, attribution, social, run_all, make_notebooks
app/             streamlit_app.py  notebooks/  01_paid_roi_attribution, 02_social_analytics
outputs/         result tables     reports/figures/  8 charts      powerbi/  guide + data
INTERVIEW_GUIDE.md   how to explain this project to HR and to technical interviewers
```

## Limitations (say them first in an interview)
- **Synthetic data.** It proves the method, not facts about a real brand.
- Platform-reported revenue overlaps across platforms and is self-reported; curves are fitted only within the observed spend range (about 0.5x to 2x), so the optimizer is capped at 0.3x-2x.
- Fixed budget means the optimizer equalises marginal ROAS, so a campaign above break-even can still be trimmed if a better home exists.
- Markov attribution is first-order and ignores timing; social timing effects are observational. **Next step: geo or holdout experiment on the campaigns recommended for a cut, and an A/B test of the same creative at two time slots.**
