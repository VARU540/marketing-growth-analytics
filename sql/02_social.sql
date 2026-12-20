-- =====================================================================
-- GLOWLEAF - organic social queries (SQLite)
-- Engagement rate (ER) = (likes + comments + shares + saves) / reach
-- =====================================================================

-- name: format_topic_summary
SELECT platform, format, topic, COUNT(*) AS posts,
       ROUND(AVG(1.0 * (likes + comments + shares + saves) / reach) * 100, 2)  AS avg_er_pct,
       ROUND(AVG(reach), 0)                                                      AS avg_reach,
       ROUND(1000.0 * SUM(site_clicks) / SUM(reach), 2)                          AS clicks_per_1k_reach
FROM social_posts GROUP BY platform, format, topic ORDER BY platform, avg_er_pct DESC;

-- name: weekday_summary
SELECT platform, CAST(strftime('%w', posted_at) AS INT) AS weekday_sun0, COUNT(*) AS posts,
       ROUND(AVG(1.0 * (likes + comments + shares + saves) / reach) * 100, 2) AS avg_er_pct
FROM social_posts GROUP BY platform, weekday_sun0 ORDER BY platform, weekday_sun0;

-- name: hour_summary
SELECT platform, CAST(strftime('%H', posted_at) AS INT) AS hour, COUNT(*) AS posts,
       ROUND(AVG(1.0 * (likes + comments + shares + saves) / reach) * 100, 2) AS avg_er_pct,
       ROUND(AVG(reach), 0) AS avg_reach
FROM social_posts GROUP BY platform, hour ORDER BY platform, hour;

-- name: top_posts
SELECT post_id, platform, format, topic, posted_at, reach,
       ROUND(100.0 * (likes + comments + shares + saves) / reach, 2) AS er_pct
FROM social_posts ORDER BY reach DESC LIMIT 15;
