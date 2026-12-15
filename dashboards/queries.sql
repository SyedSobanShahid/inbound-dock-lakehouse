-- AI/BI dashboard datasets. Replace `workspace` with your workspace catalog if it has a different name.
-- Dashboards → Create dashboard → Data → "Create from SQL" → paste one query per dataset.

-- 1. Daily KPIs (line chart: avg_wait_min and long_wait_rate by visit_date)
SELECT visit_date, appointments, no_shows, avg_wait_min, p90_wait_min, long_wait_rate, on_time_rate
FROM workspace.inbound_ops.gold_daily_kpis
ORDER BY visit_date;

-- 2. When does waiting happen? (heatmap: weekday x hour, color = avg_wait_min)
SELECT weekday, day_of_week, sched_hour, trucks, avg_wait_min, long_wait_rate
FROM workspace.inbound_ops.gold_hourly_congestion
ORDER BY day_of_week, sched_hour;

-- 3. Carrier scorecard (table, sorted by on-time rate)
SELECT carrier_name, appointments, on_time_rate, avg_late_min, avg_wait_min, no_show_rate, exceptions_per_load
FROM workspace.inbound_ops.gold_carrier_scorecard
WHERE appointments >= 20
ORDER BY on_time_rate DESC;

-- 4. Door utilization (bar: average utilization by door, colored by zone)
SELECT door_id, zone, ROUND(AVG(utilization), 3) AS avg_utilization, SUM(trucks) AS trucks
FROM workspace.inbound_ops.gold_door_utilization
GROUP BY door_id, zone
ORDER BY door_id;

-- 5. Zone workload balance (stacked bar: task_minutes by zone per day; counter: average imbalance_index)
SELECT task_date, zone, task_minutes, share_of_day, imbalance_index
FROM workspace.inbound_ops.gold_zone_workload
ORDER BY task_date, zone;

-- 6. Tomorrow: riskiest bookings (table)
SELECT appointment_id, carrier_name, zone, door_id, scheduled_ts, pallet_count, load_type, risk
FROM workspace.inbound_ops.gold_tomorrow_risk
ORDER BY risk DESC;

-- 7. Suggested moves waiting for planner approval (table)
SELECT appointment_id, carrier_name, current_slot, current_door, suggested_slot, suggested_door,
       risk_before, risk_after, status
FROM workspace.inbound_ops.gold_slot_recommendations
ORDER BY risk_before DESC;

-- 8. What-if check (table or counters)
SELECT metric, as_booked, with_suggested_moves, improvement, improvement_95ci_low, improvement_95ci_high, trials
FROM workspace.inbound_ops.gold_whatif_summary;

-- 9. Model card (counter: test_roc_auc, test_capture_top20pct)
SELECT model_name, version, algorithm, test_pr_auc, test_roc_auc, test_capture_top20pct, test_base_rate, trained_at
FROM workspace.inbound_ops.gold_model_card
ORDER BY trained_at DESC
LIMIT 1;

-- Genie space: add the gold_* tables and try questions like
--   "Which carriers cause the most waiting on Monday mornings?"
--   "What was the average wait last week compared with the week before?"
--   "Which zone had the most put-away work yesterday?"
