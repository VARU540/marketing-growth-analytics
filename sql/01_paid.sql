-- =====================================================================
-- GLOWLEAF - paid marketing queries (SQLite)
-- Break-even ROAS = 1 / 0.55 contribution margin = 1.82
-- =====================================================================

-- name: campaign_kpis
SELECT campaign_id, platform, campaign_name, objective,
       ROUND(SUM(spend), 0)                                   AS spend,
       SUM(orders)                                            AS orders,
       ROUND(SUM(revenue), 0)                                 AS revenue,
       ROUND(SUM(revenue) / SUM(spend), 2)                    AS roas,
       ROUND(SUM(spend) / SUM(orders), 0)                     AS cpa,
       ROUND(100.0 * SUM(clicks) / SUM(impressions), 2)       AS ctr_pct,
       ROUND(100.0 * SUM(orders) / SUM(clicks), 2)            AS cvr_pct,
       ROUND(SUM(revenue) / SUM(orders), 0)                   AS aov,
       ROUND(SUM(revenue) * 0.55 - SUM(spend), 0)             AS profit_after_ads
FROM campaigns_daily
GROUP BY campaign_id, platform, campaign_name, objective
ORDER BY roas DESC;

-- name: channel_kpis
SELECT platform,
       ROUND(SUM(spend), 0)                                   AS spend,
       ROUND(100.0 * SUM(spend) / (SELECT SUM(spend) FROM campaigns_daily), 1) AS spend_share_pct,
       ROUND(SUM(revenue), 0)                                 AS revenue,
       ROUND(SUM(revenue) / SUM(spend), 2)                    AS roas,
       ROUND(SUM(revenue) * 0.55 - SUM(spend), 0)             AS profit_after_ads
FROM campaigns_daily GROUP BY platform ORDER BY spend DESC;

-- name: monthly_trend
SELECT substr(date, 1, 7) AS month, ROUND(SUM(spend), 0) AS spend, ROUND(SUM(revenue), 0) AS revenue,
       ROUND(SUM(revenue) / SUM(spend), 2) AS roas
FROM campaigns_daily GROUP BY substr(date, 1, 7) ORDER BY month;

-- name: spend_bands_roas
-- Simple evidence of diminishing returns: ROAS on low vs high spend days of the SAME campaign
WITH ranked AS (
  SELECT campaign_id, platform, spend, revenue,
         NTILE(4) OVER (PARTITION BY campaign_id ORDER BY spend) AS spend_quartile
  FROM campaigns_daily
)
SELECT platform, spend_quartile, ROUND(SUM(revenue) / SUM(spend), 2) AS roas
FROM ranked GROUP BY platform, spend_quartile ORDER BY platform, spend_quartile;
