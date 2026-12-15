# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Gold tables and the wait-risk model
# MAGIC
# MAGIC **Gold** turns clean visits into the tables an operations manager (or a dashboard, or Genie) reads:
# MAGIC daily KPIs, an hour-by-weekday congestion map, a carrier scorecard, door utilization and zone workload balance.
# MAGIC
# MAGIC **Model**: predict, *at booking time*, the chance a truck will wait more than 30 minutes.
# MAGIC Tracked with MLflow (two candidates, time-based validation) and registered in Unity Catalog
# MAGIC with a `champion` alias so notebook 03 always loads the approved version.

# COMMAND ----------

# MAGIC %run ./00_setup

# COMMAND ----------

# MAGIC %md
# MAGIC ## Gold tables

# COMMAND ----------

visits = spark.table(T("silver_visits"))
arrived = visits.filter("arrived_ts IS NOT NULL")

(visits.groupBy("visit_date")
 .agg(F.count("*").alias("appointments"), F.sum("no_show").alias("no_shows"),
      F.round(F.avg("wait_min"), 1).alias("avg_wait_min"),
      F.round(F.percentile_approx("wait_min", 0.9), 1).alias("p90_wait_min"),
      F.round(F.avg("long_wait"), 3).alias("long_wait_rate"),
      F.round(F.avg("on_time"), 3).alias("on_time_rate"),
      F.round(F.avg("dwell_min"), 1).alias("avg_dwell_min"))
 .orderBy("visit_date")
 .write.format("delta").mode("overwrite").saveAsTable(T("gold_daily_kpis")))

(arrived
 .withColumn("weekday", F.date_format("scheduled_ts", "E"))
 .withColumn("day_of_week", F.dayofweek("scheduled_ts"))
 .withColumn("sched_hour", F.hour("scheduled_ts"))
 .groupBy("day_of_week", "weekday", "sched_hour")
 .agg(F.count("*").alias("trucks"), F.round(F.avg("wait_min"), 1).alias("avg_wait_min"),
      F.round(F.avg("long_wait"), 3).alias("long_wait_rate"))
 .write.format("delta").mode("overwrite").saveAsTable(T("gold_hourly_congestion")))

exc_by_appt = spark.table(T("silver_exceptions")).groupBy("appointment_id").agg(F.count("*").alias("exceptions"))
(visits.join(exc_by_appt, "appointment_id", "left")
 .groupBy("carrier_id", "carrier_name")
 .agg(F.count("*").alias("appointments"),
      F.round(F.avg("no_show"), 3).alias("no_show_rate"),
      F.round(F.avg("on_time"), 3).alias("on_time_rate"),
      F.round(F.avg("late_min"), 1).alias("avg_late_min"),
      F.round(F.avg("wait_min"), 1).alias("avg_wait_min"),
      F.round(F.sum(F.coalesce("exceptions", F.lit(0))) / F.count("*"), 3).alias("exceptions_per_load"))
 .withColumn("on_time_rank", F.dense_rank().over(Window.orderBy(F.desc("on_time_rate"))))
 .write.format("delta").mode("overwrite").saveAsTable(T("gold_carrier_scorecard")))

RECEIVING_MIN_PER_DAY = (LAST_HOUR - FIRST_HOUR + 1) * 60
(arrived.groupBy("visit_date", "door_id", "zone")
 .agg(F.count("*").alias("trucks"), F.round(F.sum("unload_min"), 1).alias("busy_min"))
 .withColumn("utilization", F.round(F.col("busy_min") / RECEIVING_MIN_PER_DAY, 3))
 .write.format("delta").mode("overwrite").saveAsTable(T("gold_door_utilization")))

zone_day = (spark.table(T("silver_putaway_tasks"))
            .withColumn("task_date", F.to_date("created_ts"))
            .groupBy("task_date", "zone").agg(F.round(F.sum("task_minutes"), 1).alias("task_minutes")))
per_day = Window.partitionBy("task_date")
(zone_day
 .withColumn("share_of_day", F.round(F.col("task_minutes") / F.sum("task_minutes").over(per_day), 3))
 .withColumn("imbalance_index",   # (busiest zone - quietest zone) / average zone; 0 = perfectly balanced
             F.round((F.max("task_minutes").over(per_day) - F.min("task_minutes").over(per_day))
                     / F.avg("task_minutes").over(per_day), 3))
 .write.format("delta").mode("overwrite").saveAsTable(T("gold_zone_workload")))

display(spark.table(T("gold_hourly_congestion")).orderBy(F.desc("avg_wait_min")).limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Features for the model
# MAGIC Carrier history uses only visits scheduled at least 24 hours earlier, so the model never learns from the future.

# COMMAND ----------

appts = spark.table(T("silver_appointments"))
feat = schedule_features_spark(appts)                                    # bookings incl. later no-shows: all known at booking time

hist = (visits.filter("arrived_ts IS NOT NULL")
        .select("carrier_id", F.unix_timestamp("scheduled_ts").alias("_e"), "on_time", "late_min"))
carrier_past = Window.partitionBy("carrier_id").orderBy("_e").rangeBetween(Window.unboundedPreceding, -86400)
appt_e = feat.select("appointment_id", "carrier_id", F.unix_timestamp("scheduled_ts").alias("_e"))
# history as of each appointment: union the appointment as a marker row, then aggregate everything >= 1 day before it
marked = (hist.withColumn("appointment_id", F.lit(None).cast("string"))
          .unionByName(appt_e.withColumn("on_time", F.lit(None).cast("int")).withColumn("late_min", F.lit(None).cast("double"))))
carrier_hist = (marked
                .withColumn("carrier_hist_visits", F.count("on_time").over(carrier_past))
                .withColumn("carrier_hist_ontime_rate", F.avg("on_time").over(carrier_past))
                .withColumn("carrier_hist_avg_late", F.avg("late_min").over(carrier_past))
                .filter("appointment_id IS NOT NULL")
                .select("appointment_id", "carrier_hist_visits", "carrier_hist_ontime_rate", "carrier_hist_avg_late"))

global_ontime = arrived.agg(F.avg("on_time")).first()[0]
training = (feat.join(carrier_hist, "appointment_id", "left")
            .join(visits.select("appointment_id", "long_wait", "wait_min"), "appointment_id")
            .filter("long_wait IS NOT NULL")
            .fillna({"carrier_hist_visits": 0, "carrier_hist_ontime_rate": global_ontime, "carrier_hist_avg_late": 0.0}))
training.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(T("ml_training_set"))
print(f"training rows: {spark.table(T('ml_training_set')).count():,}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Train and track with MLflow
# MAGIC Time-based split: the last 3 weeks are held out, the way the model would be used (train on the past, predict the future).

# COMMAND ----------

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

if ON_DATABRICKS:
    mlflow.set_registry_uri("databricks-uc")
else:
    mlflow.set_tracking_uri(os.environ["LOCAL_MLFLOW_URI"])
    mlflow.set_experiment("inbound_wait_risk")
mlflow.autolog(disable=True)      # we log exactly what we want; avoids a second auto-logged model per run
print(f"MLflow {mlflow.__version__}")


def log_sklearn(pipe, signature, example):
    try:                                               # MLflow 3
        return mlflow.sklearn.log_model(pipe, name="model", signature=signature, input_example=example)
    except TypeError:                                  # MLflow 2
        return mlflow.sklearn.log_model(pipe, artifact_path="model", signature=signature, input_example=example)

pdf = spark.table(T("ml_training_set")).toPandas().sort_values("scheduled_ts")
cutoff = pd.Timestamp(pdf["scheduled_ts"].max()).normalize() - pd.Timedelta(days=21)
train, test = pdf[pdf["scheduled_ts"] < cutoff], pdf[pdf["scheduled_ts"] >= cutoff]
X_train, y_train, X_test, y_test = model_frame(train), train["long_wait"].astype(int), model_frame(test), test["long_wait"].astype(int)
print(f"train {len(train):,} rows (long-wait rate {y_train.mean():.1%}) | test {len(test):,} rows ({y_test.mean():.1%})")


def capture_at_top(y, p, share=0.2):
    """Share of all long waits found in the riskiest 20% of bookings: what a planner reviewing 1 in 5 trucks would catch."""
    k = max(1, int(len(p) * share))
    top = np.argsort(-p)[:k]
    return float(np.asarray(y)[top].sum() / max(1, np.asarray(y).sum()))


candidates = {
    "logistic_regression": Pipeline([
        ("prep", ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
                                    ("num", StandardScaler(), NUM_FEATURES)])),
        ("clf", LogisticRegression(max_iter=2000))]),
    "gradient_boosting": Pipeline([
        ("prep", ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
                                    ("num", "passthrough", NUM_FEATURES)])),
        ("clf", HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                               l2_regularization=1.0, random_state=SEED))]),
}

results = []
for name, pipe in candidates.items():
    with mlflow.start_run(run_name=name) as run:
        pipe.fit(X_train, y_train)
        p = pipe.predict_proba(X_test)[:, 1]
        metrics = {"test_pr_auc": average_precision_score(y_test, p), "test_roc_auc": roc_auc_score(y_test, p),
                   "test_capture_top20pct": capture_at_top(y_test, p), "test_base_rate": float(y_test.mean())}
        mlflow.log_params({"model": name, "features": ",".join(FEATURES), "train_rows": len(train),
                           "test_rows": len(test), "split_cutoff": str(cutoff.date()), "long_wait_min": LONG_WAIT_MIN})
        mlflow.log_metrics(metrics)
        signature = infer_signature(X_train, pipe.predict_proba(X_train)[:, 1])
        info = log_sklearn(pipe, signature, X_train.head(3))
        results.append({"run_name": name, "run_id": run.info.run_id, "model_uri": info.model_uri, **metrics})

leaderboard = pd.DataFrame(results).sort_values("test_pr_auc", ascending=False)
display(spark.createDataFrame(leaderboard.drop(columns=["model_uri"])))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Register the winner in Unity Catalog
# MAGIC The best model by PR-AUC (the right metric when long waits are the minority) gets the `champion` alias.

# COMMAND ----------

best = leaderboard.iloc[0]
MODEL_NAME = T("wait_risk_model")
mv = mlflow.register_model(best["model_uri"], MODEL_NAME)
MlflowClient().set_registered_model_alias(MODEL_NAME, "champion", mv.version)

spark.createDataFrame(pd.DataFrame([{
    "model_name": MODEL_NAME, "version": int(mv.version), "alias": "champion", "algorithm": best["run_name"],
    "test_pr_auc": round(best["test_pr_auc"], 3), "test_roc_auc": round(best["test_roc_auc"], 3),
    "test_capture_top20pct": round(best["test_capture_top20pct"], 3), "test_base_rate": round(best["test_base_rate"], 3),
    "trained_at": pd.Timestamp.now(tz="UTC").tz_localize(None)}])) \
    .write.format("delta").mode("append").option("mergeSchema", "true").saveAsTable(T("gold_model_card"))

print(f"Registered {MODEL_NAME} v{mv.version} ({best['run_name']}): PR-AUC {best['test_pr_auc']:.3f}, "
      f"ROC-AUC {best['test_roc_auc']:.3f}, top-20% of bookings catch {best['test_capture_top20pct']:.0%} of long waits "
      f"(base rate {best['test_base_rate']:.0%})")
