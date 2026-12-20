# Power BI (optional, 3 pages, about 30 minutes)
Load CSVs from `powerbi/data/`: `campaign_kpis`, `response_curves`, `budget_optimizer`, `channel_kpis`, `monthly_trend`, `attribution_compare`, `best_time_cells`, `content_effects`, `content_scorecard`, `campaigns_daily`, `social_posts`.

**Page 1 - Paid ROI:** cards (Spend, Revenue, ROAS, Profit after ads); clustered bar of `avg_roas_now` vs `marginal_roas_now` by campaign with a constant line at 1.82; table with `verdict` conditional colours; line of `monthly_trend` ROAS.
**Page 2 - Budget & attribution:** bar of `change_pct` from `budget_optimizer`; clustered column of the four share columns from `attribution_compare` by channel.
**Page 3 - Social:** matrix `best_time_cells` (rows weekday, columns block, values adj_uplift_pct) with a red-green colour scale; bar chart of `content_effects` uplift_pct; table `content_scorecard` (filter platform).

DAX:
```
Spend = SUM(campaigns_daily[spend])
Revenue = SUM(campaigns_daily[revenue])
ROAS = DIVIDE([Revenue], [Spend])
Break-even ROAS = 1 / 0.55
Profit After Ads = [Revenue] * 0.55 - [Spend]
ER % = DIVIDE(SUM(social_posts[likes]) + SUM(social_posts[comments]) + SUM(social_posts[shares]) + SUM(social_posts[saves]), SUM(social_posts[reach]))
```
