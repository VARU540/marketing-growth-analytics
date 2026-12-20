# Interview guide - GlowLeaf Marketing Growth Analytics

## 30-second pitch (HR / non-technical)
"I analysed Rs 11 Cr of ad spend and 1,100 social posts for a D2C brand. I found that almost half the ad budget was going to campaigns that lose money on the next rupee, even though their dashboard ROAS looked fine. Moving the same budget around lifts revenue by about 10%, roughly Rs 1 Cr extra profit a year. I also showed which content and posting slots work, and built a live app where a marketer can try budget changes. The data is synthetic, but the method is what I would use on real data."

## 2-minute story (flow)
1. **Problem:** the CMO trusts ROAS. ROAS is an average, decisions are about the next rupee.
2. **Method:** per campaign I fitted a response curve with diminishing returns, so marginal ROAS = b x average ROAS. Break-even ROAS is 1/margin = 1.82.
3. **Finding:** 8 of 15 campaigns are below break-even at the margin, 44% of spend.
4. **Action:** optimizer moves the same budget to scalable prospecting and cart abandoners: +10% revenue.
5. **Credit:** last-click gives search and retargeting 62% credit. Markov attribution says ~41%, awareness channels deserve 44%, not 28%.
6. **Content:** engagement depends on format and topic far more than posting time. I give a confidence-interval-backed posting calendar.
7. **Honesty:** synthetic data, so next step would be a holdout experiment.

## Technical deep dives (be ready)
- **Why log-log regression?** `log(revenue) = a + b log(spend)` makes b the elasticity. I control for month and weekday so seasonality is not mistaken for spend response. Robust (HC1) standard errors.
- **Why marginal ROAS = b x average ROAS?** For R = k s^b, dR/ds = b k s^(b-1) = b R/s.
- **How does the optimizer work?** Maximise sum k_i s_i^b_i with sum s_i fixed, bounds 0.3x-2x, SLSQP on multipliers. Concave problem when b<1, so the optimum is global. Bounds stop extrapolating beyond observed spend.
- **Markov attribution:** states = channels + START/CONV/NULL, transition matrix from paths, removal effect = 1 - P(conv without channel) / P(conv). Absorbing chain solved with (I-Q)^-1 R.
- **Best time without confounding:** regress ER on content features, take residuals, average per weekday x block, shrink small cells toward 0 (k=8), bootstrap 1,000 times. Only slots with n>=8 and CI above 0 are called confident wins.
- **Why time-ordered split?** Random splits leak the future. Trained on oldest 80%, tested on newest 20%: R2 0.65 vs 0.37 baseline.
- **Why is ER lower for Reels?** Reach is much larger, so the denominator grows. Hence look at reach and clicks too (scorecard).

## 12 likely questions
1. *Why is average ROAS misleading?* It averages old, cheap conversions with the last, expensive ones. Marginal ROAS tells the next rupee's return.
2. *What is break-even ROAS?* 1 / contribution margin. With 55% margin it is 1.82.
3. *Brand search has ROAS 8.6, why cut it?* Elasticity is 0.2: doubling spend adds ~15% revenue. Most of that demand would convert anyway.
4. *How sure are you about b?* 95% CIs are in `response_curves.csv`, typically +-0.05. Brand b is 0.17-0.22.
5. *What if the curve shape is wrong?* Power law is a simple, standard choice. I would compare with a Hill/saturation curve and validate by a holdout test.
6. *Why not trust platform-reported revenue?* Platforms count the same order, and self-attribution overstates. Markov uses journey data instead.
7. *Does Markov prove incrementality?* No. It is a better model of contribution, not causal proof. A geo experiment is the real test.
8. *How do you know timing effects are real?* Content-adjusted, shrunk and bootstrapped. Still observational, so I recommend an A/B test.
9. *Which metric for content?* Several: ER, reach, clicks per 1,000 reach. Reels give reach, carousels give saves, reviews and demos give clicks.
10. *How would you deploy this?* Daily job refreshes tables, Streamlit app reads them, Power BI for leadership.
11. *Biggest limitation?* Synthetic data and observational effects.
12. *What would you do in week 1 at a real company?* Reconcile platform data with orders from the store, define one margin, then run the marginal-ROAS table and propose one holdout test.

## What to say about the numbers
Always say "model-implied" for the Rs 1.8 Cr / Rs 1 Cr claims, and "synthetic data" in the first minute.
