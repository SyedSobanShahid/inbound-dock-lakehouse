# Databricks notebook source
# MAGIC %md
# MAGIC # 00 · Setup and shared code
# MAGIC
# MAGIC Configuration, table names and helper functions used by every other notebook.
# MAGIC Other notebooks load this with `%run ./00_setup`; you never need to run it on its own.
# MAGIC
# MAGIC **What lives here**
# MAGIC - where the data goes (a Unity Catalog schema and a Volume for raw files)
# MAGIC - the warehouse layout (12 dock doors in 4 storage zones)
# MAGIC - the dock queue simulator, used twice: to generate realistic history, and later to test schedule changes
# MAGIC - booking-time features, written once in Spark (for training) and once in pandas (for what-if search),
# MAGIC   with a parity check in notebook 03 so the two can never drift apart

# COMMAND ----------

import os
import shutil

import numpy as np
import pandas as pd
from pyspark.sql import functions as F
from pyspark.sql import Window

ON_DATABRICKS = "DATABRICKS_RUNTIME_VERSION" in os.environ or os.path.isdir("/Workspace")

# Set to True and run RUN_ALL (or 01) to wipe the schema (tables, model, raw files) and start clean.
# The wipe happens at the top of notebook 01 only, so later notebooks never drop what 01 just built.
RESET_DEMO = False

SCHEMA = "inbound_ops"


def ensure_schema():
    if ON_DATABRICKS:
        spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")
        spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.{SCHEMA}.raw")
    else:
        spark.sql(f"CREATE DATABASE IF NOT EXISTS {SCHEMA}")


def reset_demo():
    if ON_DATABRICKS:
        spark.sql(f"DROP SCHEMA IF EXISTS {CATALOG}.{SCHEMA} CASCADE")
    else:
        spark.sql(f"DROP DATABASE IF EXISTS {SCHEMA} CASCADE")
        if os.path.isdir(RAW):
            shutil.rmtree(RAW)
    ensure_schema()


if ON_DATABRICKS:
    CATALOG = spark.sql("SELECT current_catalog()").first()[0]   # Free Edition: the workspace catalog
    RAW = f"/Volumes/{CATALOG}/{SCHEMA}/raw"
else:  # local test run (see tests/run_local.py)
    CATALOG = "spark_catalog"
    RAW = os.environ.get("LOCAL_RAW_DIR", "/tmp/inbound_ops_raw")
ensure_schema()


def T(name):
    """Fully qualified table name, e.g. workspace.inbound_ops.silver_visits."""
    return f"{CATALOG}.{SCHEMA}.{name}"


print(f"Catalog: {CATALOG} | schema: {SCHEMA} | raw files: {RAW}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Warehouse layout and constants

# COMMAND ----------

SEED = 42
START_DATE = pd.Timestamp("2026-08-03")      # a Monday
HISTORY_DAYS = 91                             # 13 weeks of history
PLAN_DATE = START_DATE + pd.Timedelta(days=HISTORY_DAYS)   # the "tomorrow" we schedule in notebook 03
LONG_WAIT_MIN = 30                            # a truck waiting more than 30 min at the gate counts as a long wait
ON_TIME_TOLERANCE_MIN = 15
FIRST_HOUR, LAST_HOUR = 5, 19                 # receiving window 05:00 to 19:30

ZONES = {"A": "grocery", "B": "frozen", "C": "general_merchandise", "D": "bulky"}
DOOR_ZONE = {f"D{i:02d}": zone for i, zone in enumerate("AAABBBCCCDDD", start=1)}
ZONE_DOORS = {z: [d for d, zz in DOOR_ZONE.items() if zz == z] for z in ZONES}
LOAD_TYPES = ["palletized", "mixed", "floor_loaded"]

CAT_FEATURES = ["zone", "load_type"]
NUM_FEATURES = ["sched_hour", "day_of_week", "pallet_count", "temp_controlled",
                "zone_hour_bookings", "door_prev2h_bookings", "door_prev2h_pallets",
                "carrier_hist_visits", "carrier_hist_ontime_rate", "carrier_hist_avg_late"]
FEATURES = CAT_FEATURES + NUM_FEATURES

# COMMAND ----------

# MAGIC %md
# MAGIC ## Dock queue simulator
# MAGIC Each door serves one truck at a time, first come first served. A truck waits if its door is still busy
# MAGIC with the truck before it. `wait = dock start - arrival`.

# COMMAND ----------


def service_minutes(pallets, load_type, temp_controlled, rng, noise=0.15, params=None):
    """Unload time. params = (base, {load_type: minutes per pallet}, temp_extra); defaults are the ground truth."""
    base, per_pallet, temp_extra = params or (18.0, {"palletized": 1.1, "mixed": 1.8, "floor_loaded": 3.0}, 8.0)
    rate = np.array([per_pallet[lt] for lt in load_type])
    mean = base + np.asarray(pallets) * rate + temp_extra * np.asarray(temp_controlled)
    return mean * rng.lognormal(0.0, noise, size=len(mean))


def queue_waits(arrival_min, service_min, door_ids):
    """Single-server queue per door. Inputs are arrays (minutes from midnight). Returns (dock_start, wait)."""
    arrival_min = np.asarray(arrival_min, dtype=float)
    service_min = np.asarray(service_min, dtype=float)
    door_ids = np.asarray(door_ids)
    start = np.empty_like(arrival_min)
    door_free = {}
    for i in np.lexsort((arrival_min, door_ids)):
        d = door_ids[i]
        s = max(arrival_min[i], door_free.get(d, -np.inf))
        start[i] = s
        door_free[d] = s + service_min[i]
    return start, start - arrival_min


# COMMAND ----------

# MAGIC %md
# MAGIC ## Booking-time features
# MAGIC Everything the model sees is known when the appointment is booked (no leakage from the actual visit):
# MAGIC the slot, the load, how crowded the zone is that hour, how much work is booked on the same door in the
# MAGIC two hours before, and the carrier's track record up to the day before.

# COMMAND ----------


def schedule_features_spark(appts):
    """appts: Spark DF with appointment_id, door_id, zone, scheduled_ts, pallet_count, ... ."""
    a = (appts
         .withColumn("sched_date", F.to_date("scheduled_ts"))
         .withColumn("sched_hour", F.hour("scheduled_ts"))
         .withColumn("day_of_week", F.dayofweek("scheduled_ts"))            # 1 = Sunday ... 7 = Saturday
         .withColumn("_epoch", F.unix_timestamp("scheduled_ts")))
    zone_hour = Window.partitionBy("sched_date", "zone", "sched_hour")
    door_prev2h = Window.partitionBy("sched_date", "door_id").orderBy("_epoch").rangeBetween(-7200, -1)
    return (a
            .withColumn("zone_hour_bookings", F.count("*").over(zone_hour))
            .withColumn("door_prev2h_bookings", F.count("*").over(door_prev2h))
            .withColumn("door_prev2h_pallets", F.coalesce(F.sum("pallet_count").over(door_prev2h), F.lit(0)))
            .drop("_epoch"))


def schedule_features_pd(df):
    """Same features as schedule_features_spark, in pandas, for fast what-if search on one day's schedule."""
    out = df.copy()
    ts = pd.to_datetime(out["scheduled_ts"])
    out["sched_date"] = ts.dt.date
    out["sched_hour"] = ts.dt.hour
    out["day_of_week"] = (ts.dt.dayofweek + 1) % 7 + 1                      # match Spark: 1 = Sunday
    epoch = (ts - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)
    out["zone_hour_bookings"] = out.groupby(["sched_date", "zone", "sched_hour"])["appointment_id"].transform("count")
    prev_n = np.zeros(len(out), dtype=int)
    prev_p = np.zeros(len(out), dtype=float)
    e = epoch.to_numpy()
    door = out["door_id"].to_numpy()
    day = out["sched_date"].to_numpy()
    pal = out["pallet_count"].to_numpy(dtype=float)
    for i in range(len(out)):
        m = (door == door[i]) & (day == day[i]) & (e >= e[i] - 7200) & (e <= e[i] - 1)
        prev_n[i] = m.sum()
        prev_p[i] = pal[m].sum()
    out["door_prev2h_bookings"] = prev_n
    out["door_prev2h_pallets"] = prev_p
    return out


def model_frame(pdf):
    """Column order and dtypes the model expects (numbers as float so MLflow's signature check is stable)."""
    X = pdf[FEATURES].copy()
    for c in NUM_FEATURES:
        X[c] = X[c].astype("float64")
    for c in CAT_FEATURES:
        X[c] = X[c].astype(str)
    return X
