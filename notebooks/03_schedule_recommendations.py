# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · Tomorrow's schedule: find risky bookings, suggest better slots, test the plan
# MAGIC
# MAGIC 1. Score every booking for tomorrow with the `champion` model from Unity Catalog.
# MAGIC 2. **Recommend moves**: for the riskiest bookings, search other slots and doors in the same zone
# MAGIC    (within ±3 hours, so carriers can realistically accept) and keep a move only if it lowers the
# MAGIC    expected number of long waits for the *whole day*, not just that truck.
# MAGIC 3. **Test the plan independently** with a Monte Carlo simulation of the dock queue, using carrier lateness
# MAGIC    and unload speeds estimated from history. The model proposes, the simulation checks, a planner approves.

# COMMAND ----------

# MAGIC %run ./00_setup

# COMMAND ----------

import mlflow
import mlflow.sklearn

if ON_DATABRICKS:
    mlflow.set_registry_uri("databricks-uc")
else:
    mlflow.set_tracking_uri(os.environ["LOCAL_MLFLOW_URI"])

MODEL_NAME = T("wait_risk_model")
model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")

visits = spark.table(T("silver_visits"))
arrived = visits.filter("arrived_ts IS NOT NULL")
carrier_now = (arrived.groupBy("carrier_id")
               .agg(F.count("*").alias("carrier_hist_visits"), F.avg("on_time").alias("carrier_hist_ontime_rate"),
                    F.avg("late_min").alias("carrier_hist_avg_late"))).toPandas()
global_ontime = float(arrived.agg(F.avg("on_time")).first()[0])

plan_spark = schedule_features_spark(spark.table(T("silver_future_appointments")))
plan = plan_spark.toPandas().merge(carrier_now, on="carrier_id", how="left")
plan = plan.fillna({"carrier_hist_visits": 0, "carrier_hist_ontime_rate": global_ontime, "carrier_hist_avg_late": 0.0})

# Parity check: the pandas feature code used for what-if search must match the Spark code used in training
check = schedule_features_pd(plan[["appointment_id", "door_id", "zone", "scheduled_ts", "pallet_count"]])
for c in ["sched_hour", "day_of_week", "zone_hour_bookings", "door_prev2h_bookings", "door_prev2h_pallets"]:
    assert np.allclose(check[c].astype(float).values, plan[c].astype(float).values), f"feature drift in {c}"
print(f"{len(plan)} bookings for {plan['scheduled_ts'].min():%A %d %b %Y}; Spark and pandas features match")

plan["risk"] = model.predict_proba(model_frame(plan))[:, 1]

# COMMAND ----------

# MAGIC %md
# MAGIC ## Recommend slot changes (greedy search, whole-day objective)

# COMMAND ----------

RISK_THRESHOLD = 0.35        # review bookings at or above this risk
MAX_SHIFT_H = 3              # carriers accept moves of up to 3 hours
MIN_GAIN = 0.10              # a move must cut expected long waits for the day by at least 0.10 trucks
MAX_MOVES = 10

KEEP = ["appointment_id", "carrier_id", "carrier_name", "door_id", "zone", "load_type", "pallet_count",
        "temp_controlled", "scheduled_ts", "carrier_hist_visits", "carrier_hist_ontime_rate", "carrier_hist_avg_late"]


def day_risk(sched):
    f = schedule_features_pd(sched)
    return model.predict_proba(model_frame(f))[:, 1]


current = plan[KEEP].copy()
current["scheduled_ts"] = pd.to_datetime(current["scheduled_ts"])
base_risk = day_risk(current)
day = current["scheduled_ts"].min().normalize()
slots = [day + pd.Timedelta(hours=h, minutes=m) for h in range(FIRST_HOUR, LAST_HOUR + 1) for m in (0, 30)]

moves = []
risk_now = base_risk.copy()
for idx in np.argsort(-base_risk):
    if risk_now[idx] < RISK_THRESHOLD or len(moves) >= MAX_MOVES:
        continue
    row = current.iloc[idx]
    best = (risk_now.sum(), None, None, None)
    for slot in slots:
        if abs((slot - row["scheduled_ts"]).total_seconds()) > MAX_SHIFT_H * 3600 or slot == row["scheduled_ts"]:
            continue
        for door in ZONE_DOORS[row["zone"]]:
            taken = ((current["door_id"] == door) & (current["scheduled_ts"] == slot)).any()
            if taken:
                continue
            trial = current.copy()
            trial.iloc[idx, trial.columns.get_loc("scheduled_ts")] = slot
            trial.iloc[idx, trial.columns.get_loc("door_id")] = door
            r = day_risk(trial)
            if r.sum() < best[0]:
                best = (r.sum(), slot, door, r)
    if best[1] is not None and risk_now.sum() - best[0] >= MIN_GAIN:
        moves.append({"appointment_id": row["appointment_id"], "carrier_name": row["carrier_name"], "zone": row["zone"],
                      "current_slot": row["scheduled_ts"], "current_door": row["door_id"],
                      "risk_before": round(float(risk_now[idx]), 3),
                      "suggested_slot": best[1], "suggested_door": best[2],
                      "risk_after": round(float(best[3][idx]), 3),
                      "day_expected_long_waits_saved": round(float(risk_now.sum() - best[0]), 2),
                      "status": "PENDING_PLANNER_APPROVAL"})
        current.iloc[idx, current.columns.get_loc("scheduled_ts")] = best[1]
        current.iloc[idx, current.columns.get_loc("door_id")] = best[2]
        risk_now = best[3]

recs = pd.DataFrame(moves)
print(f"Expected long waits tomorrow (model): {base_risk.sum():.1f} as booked -> {risk_now.sum():.1f} with "
      f"{len(recs)} suggested moves")
if len(recs):
    spark.createDataFrame(recs).write.format("delta").mode("overwrite").option("overwriteSchema", "true") \
        .saveAsTable(T("gold_slot_recommendations"))
    display(spark.table(T("gold_slot_recommendations")))

scored = plan[KEEP].assign(risk=base_risk.round(3))
spark.createDataFrame(scored).write.format("delta").mode("overwrite").option("overwriteSchema", "true") \
    .saveAsTable(T("gold_tomorrow_risk"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Check the plan with a Monte Carlo simulation
# MAGIC The model never sees the simulator. Lateness per carrier and unload speed per load type are estimated from
# MAGIC history (silver), then tomorrow is replayed 1,000 times as booked and with the suggested moves.

# COMMAND ----------

hist = arrived.select("carrier_id", "late_min", "no_show", "load_type", "pallet_count", "temp_controlled",
                      "unload_min").toPandas()
all_v = visits.select("carrier_id", "no_show").toPandas()
g_mu, g_sd = hist["late_min"].mean(), hist["late_min"].std()
cs = hist.groupby("carrier_id")["late_min"].agg(["mean", "std", "count"])
k = 10   # shrink small carriers toward the overall average
late_mu = ((cs["mean"] * cs["count"] + g_mu * k) / (cs["count"] + k)).to_dict()
late_sd = cs["std"].fillna(g_sd).clip(lower=3).to_dict()
no_show_p = all_v.groupby("carrier_id")["no_show"].mean().to_dict()

# unload time = base + rate[load type] * pallets + temp extra (least squares), with multiplicative noise from residuals
Xs = np.column_stack([np.ones(len(hist))] + [(hist["load_type"] == lt) * hist["pallet_count"] for lt in LOAD_TYPES]
                     + [hist["temp_controlled"]])
coef, *_ = np.linalg.lstsq(Xs.astype(float), hist["unload_min"].values, rcond=None)
svc_params = (coef[0], dict(zip(LOAD_TYPES, coef[1:4])), coef[4])
resid = np.log(hist["unload_min"].values / (Xs.astype(float) @ coef))
svc_noise = float(np.std(resid))
print(f"unload model: base {coef[0]:.1f} min, per pallet {dict((k_, round(v, 2)) for k_, v in svc_params[1].items())}, "
      f"temp +{coef[4]:.1f} min, noise sd {svc_noise:.2f}")


def simulate(sched, trials=1000, seed=SEED):
    rng = np.random.default_rng(seed)       # same random draws for both plans: a fair, paired comparison
    s = sched.reset_index(drop=True)
    mins = (s["scheduled_ts"] - day).dt.total_seconds().values / 60
    mu = s["carrier_id"].map(late_mu).fillna(g_mu).values
    sd = s["carrier_id"].map(late_sd).fillna(g_sd).values
    ns = s["carrier_id"].map(no_show_p).fillna(0.02).values
    out = []
    for _ in range(trials):
        arrive = mins + rng.normal(mu, sd)
        live = rng.random(len(s)) >= ns
        svc = service_minutes(s["pallet_count"].values, s["load_type"].values, s["temp_controlled"].values, rng,
                              noise=svc_noise, params=svc_params)
        _, wait = queue_waits(arrive[live], svc[live], s["door_id"].values[live])
        out.append((wait.mean(), np.percentile(wait, 90), (wait > LONG_WAIT_MIN).sum()))
    return np.array(out)


original = plan[KEEP].copy()
original["scheduled_ts"] = pd.to_datetime(original["scheduled_ts"])
sim_before, sim_after = simulate(original), simulate(current)
diff = sim_before - sim_after
summary = pd.DataFrame({
    "metric": ["avg wait (min)", "p90 wait (min)", "trucks waiting > 30 min"],
    "as_booked": sim_before.mean(axis=0).round(1),
    "with_suggested_moves": sim_after.mean(axis=0).round(1),
    "improvement": diff.mean(axis=0).round(1),
    "improvement_95ci_low": np.percentile(diff, 2.5, axis=0).round(1),
    "improvement_95ci_high": np.percentile(diff, 97.5, axis=0).round(1),
    "moves": len(recs), "trials": len(diff)})
spark.createDataFrame(summary).write.format("delta").mode("overwrite").saveAsTable(T("gold_whatif_summary"))
display(spark.table(T("gold_whatif_summary")))
