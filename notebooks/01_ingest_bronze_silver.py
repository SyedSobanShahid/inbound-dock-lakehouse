# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Raw data → Bronze → Silver
# MAGIC
# MAGIC **The business problem.** A distribution center receives ~45 inbound trucks a day across 12 dock doors.
# MAGIC Trucks that wait more than 30 minutes at the gate cost detention fees and push labor into overtime.
# MAGIC Operations wants to know *where* the waiting comes from and *which bookings* will cause it.
# MAGIC
# MAGIC This notebook builds the data foundation in three steps:
# MAGIC 1. **Raw**: generate 13 weeks of realistic (synthetic) operational files into a Unity Catalog Volume,
# MAGIC    including the mess real feeds have: amended bookings, duplicate gate scans, blank carrier IDs, bad numbers.
# MAGIC 2. **Bronze**: ingest the files as-is with Auto Loader into Delta tables (incremental: re-runs only pick up new files).
# MAGIC 3. **Silver**: clean, type, de-duplicate and validate. Bad rows go to a quarantine table with the rule they broke.
# MAGIC    Gate scan events are turned into one row per truck visit with wait, lateness and unload time.

# COMMAND ----------

# MAGIC %run ./00_setup

# COMMAND ----------

if RESET_DEMO:
    reset_demo()
    print("Schema dropped and recreated: starting clean")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1 · Generate raw operational files
# MAGIC The generator uses the queue simulator from `00_setup`, so waits come from real congestion
# MAGIC (busy doors, morning peaks, late carriers), not from random numbers.

# COMMAND ----------

CARRIER_NAMES = ["Lakeshore Freight", "Prairie Line", "Northbound Carriers", "Windy City Haulers", "Great Plains Transport",
                 "Riverside Logistics", "Midwest Express", "Ironhorse Trucking", "Blue Ridge Cartage", "Cardinal Freightways",
                 "Harbor Point Lines", "Summit Road", "Maple Leaf Haulage", "Redline Transit", "Union Yard Carriers",
                 "Keystone Movers", "Silverline Freight", "Hawkeye Haul", "Badger State Lines", "Gateway Drayage",
                 "Copperline Transport", "Pioneer Cartage", "Evergreen Freight", "Lighthouse Logistics", "Trailhead Trucking"]


def generate_raw(seed=SEED):
    rng = np.random.default_rng(seed)
    n_car = len(CARRIER_NAMES)
    carriers = pd.DataFrame({
        "carrier_id": [f"C{i:03d}" for i in range(1, n_car + 1)],
        "carrier_name": CARRIER_NAMES,
        "late_mu": np.clip(rng.normal(4, 11, n_car), -15, 40),     # true average lateness (min)
        "late_sd": rng.uniform(6, 28, n_car),
        "no_show_p": rng.uniform(0.005, 0.045, n_car),
        "exception_p": rng.uniform(0.08, 0.32, n_car),
        "share": rng.lognormal(0.0, 0.7, n_car),                    # some big carriers, a tail of small ones
    })
    carriers["share"] /= carriers["share"].sum()

    hour_w = {5: .5, 6: 1.7, 7: 2.2, 8: 2.2, 9: 1.8, 10: 1.3, 11: 1.0, 12: .8, 13: .9, 14: 1.0, 15: .9, 16: .7,
              17: .5, 18: .35, 19: .2}
    hours, hw = np.array(list(hour_w)), np.array(list(hour_w.values()))
    hw = hw / hw.sum()
    zone_p = {"A": .35, "B": .20, "C": .30, "D": .15}
    load_p = {"A": [.80, .15, .05], "B": [.85, .10, .05], "C": [.60, .25, .15], "D": [.30, .20, .50]}

    appts, events, tasks, excs, future = [], [], [], [], []
    appt_no = task_no = exc_no = evt_no = 0
    for day in range(HISTORY_DAYS + 1):                      # last day = PLAN_DATE (future schedule only)
        date = START_DATE + pd.Timedelta(days=day)
        dow = date.dayofweek
        n = rng.poisson(46 if dow < 5 else (16 if dow == 5 else 6))
        if day == HISTORY_DAYS:
            n = 52                                              # a busy Monday to plan
        if n == 0:
            continue
        zone = rng.choice(list(zone_p), size=n, p=list(zone_p.values()))
        door = np.array([rng.choice(ZONE_DOORS[z]) for z in zone])
        hour = rng.choice(hours, size=n, p=hw)
        minute = rng.choice([0, 30], size=n)
        sched = np.array([date + pd.Timedelta(hours=int(h), minutes=int(m)) for h, m in zip(hour, minute)])
        car = rng.choice(n_car, size=n, p=carriers["share"])
        load = np.array([rng.choice(LOAD_TYPES, p=load_p[z]) for z in zone])
        pallets = np.clip(np.where(load == "floor_loaded", rng.normal(18, 6, n), rng.normal(22, 5, n)), 3, 30).round().astype(int)
        temp = (zone == "B").astype(int)
        booked = [s - pd.Timedelta(hours=int(rng.integers(20, 120))) for s in sched]
        ids = [f"APT{appt_no + i + 1:06d}" for i in range(n)]
        appt_no += n
        block = pd.DataFrame({"appointment_id": ids, "carrier_id": carriers["carrier_id"].values[car],
                              "carrier_name": carriers["carrier_name"].values[car], "door_id": door,
                              "category": [ZONES[z] for z in zone], "load_type": load, "pallet_count": pallets,
                              "temp_controlled": temp, "scheduled_ts": sched, "booked_ts": booked})
        if day == HISTORY_DAYS:
            future.append(block)
            continue
        appts.append(block)

        # What actually happened: arrivals, queue at each door, unloading
        late = rng.normal(carriers["late_mu"].values[car], carriers["late_sd"].values[car])
        no_show = rng.random(n) < carriers["no_show_p"].values[car]
        arrive_min = hour * 60 + minute + late
        svc = service_minutes(pallets, load, temp, rng)
        live = ~no_show
        start = np.full(n, np.nan)
        start[live], _ = queue_waits(arrive_min[live], svc[live], door[live])
        for i in range(n):
            t0 = date + pd.Timedelta(minutes=float(arrive_min[i]))
            if no_show[i]:
                evt_no += 1
                events.append((f"EVT{evt_no:07d}", ids[i], "NO_SHOW", date + pd.Timedelta(hours=23, minutes=59)))
                continue
            ts_start = date + pd.Timedelta(minutes=float(start[i]))
            ts_end = ts_start + pd.Timedelta(minutes=float(svc[i]))
            for etype, ts in (("ARRIVED", t0), ("DOCK_START", ts_start), ("DOCK_END", ts_end)):
                evt_no += 1
                events.append((f"EVT{evt_no:07d}", ids[i], etype, ts))
            # put-away tasks created once the truck is unloaded
            for _ in range(int(np.ceil(pallets[i] / 4)) + (1 if load[i] == "mixed" else 0)):
                task_no += 1
                tz = zone[i] if rng.random() < .85 else rng.choice([z for z in ZONES if z != zone[i]])
                created = ts_end + pd.Timedelta(minutes=float(rng.uniform(0, 20)))
                mins = float(rng.gamma(3, 4) * (1.6 if tz == "D" else 1.0))
                done = created + pd.Timedelta(minutes=float(rng.exponential(25)) + mins)
                tasks.append((f"TSK{task_no:07d}", ids[i], tz, "putaway", created, done, round(mins, 1)))
            if rng.random() < carriers["exception_p"].values[car[i]]:
                exc_no += 1
                etype = rng.choice(["damaged_pallet", "short_shipment", "overage", "missing_asn", "temp_excursion"],
                                   p=[.3, .3, .15, .15, .1] if temp[i] else [.35, .33, .17, .15, 0])
                excs.append((f"EXC{exc_no:06d}", ids[i], etype, ts_end))

    appts = pd.concat(appts, ignore_index=True)
    events = pd.DataFrame(events, columns=["event_id", "appointment_id", "event_type", "event_ts"])
    tasks = pd.DataFrame(tasks, columns=["task_id", "appointment_id", "zone", "task_type", "created_ts", "completed_ts", "task_minutes"])
    excs = pd.DataFrame(excs, columns=["exception_id", "appointment_id", "exception_type", "reported_ts"])

    # The mess real feeds have
    fmt = lambda s: pd.to_datetime(s).dt.strftime("%Y-%m-%d %H:%M:%S")
    for c in ("scheduled_ts", "booked_ts"):
        appts[c] = fmt(appts[c])
    appts["pallet_count"] = appts["pallet_count"].astype(str)
    amended = appts.sample(frac=.02, random_state=seed).copy()      # bookings changed after the first file was sent
    amended["pallet_count"] = (amended["pallet_count"].astype(int) + rng.integers(-3, 4, len(amended))).clip(3, 30).astype(str)
    amended["booked_ts"] = fmt(pd.to_datetime(amended["booked_ts"]) + pd.Timedelta(hours=6))
    appts = pd.concat([appts, amended], ignore_index=True)
    bad = appts.sample(frac=.01, random_state=seed + 1).index
    thirds = np.array_split(bad, 3)
    appts.loc[thirds[0], "carrier_id"] = ""
    appts.loc[thirds[1], "pallet_count"] = rng.choice(["-1", "abc", ""], len(thirds[1]))
    appts.loc[thirds[2], "scheduled_ts"] = "N/A"
    events["event_ts"] = fmt(events["event_ts"])
    events = pd.concat([events, events.sample(frac=.005, random_state=seed + 2)], ignore_index=True)   # double gate scans
    for c in ("created_ts", "completed_ts"):
        tasks[c] = fmt(tasks[c])
    excs["reported_ts"] = fmt(excs["reported_ts"])
    fut = pd.concat(future, ignore_index=True)
    for c in ("scheduled_ts", "booked_ts"):
        fut[c] = fmt(fut[c])
    return {"appointments": appts, "gate_events": events, "putaway_tasks": tasks, "exceptions": excs,
            "future_appointments": fut}


def write_weekly(name, df, ts_col):
    """One CSV per ISO week, the way a nightly export would land."""
    os.makedirs(f"{RAW}/{name}", exist_ok=True)
    week = pd.to_datetime(df[ts_col], errors="coerce").dt.strftime("%G-W%V").fillna("unknown")
    for wk, part in df.groupby(week):
        part.to_csv(f"{RAW}/{name}/{name}_{wk}.csv", index=False)


raw = generate_raw()
write_weekly("appointments", raw["appointments"], "booked_ts")
write_weekly("gate_events", raw["gate_events"], "event_ts")
write_weekly("putaway_tasks", raw["putaway_tasks"], "created_ts")
write_weekly("exceptions", raw["exceptions"], "reported_ts")
write_weekly("future_appointments", raw["future_appointments"], "booked_ts")
print({k: len(v) for k, v in raw.items()})

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2 · Bronze: ingest files as-is with Auto Loader
# MAGIC Every column lands as a string, plus the source file and load time. Auto Loader keeps a checkpoint,
# MAGIC so re-running this cell only ingests files it has not seen. (`availableNow` is the trigger serverless supports.)

# COMMAND ----------

SOURCES = ["appointments", "gate_events", "putaway_tasks", "exceptions", "future_appointments"]


def ingest_bronze(name):
    target = T(f"bronze_{name}")
    if ON_DATABRICKS:
        stream = (spark.readStream.format("cloudFiles")
                  .option("cloudFiles.format", "csv")
                  .option("header", "true")
                  .option("cloudFiles.schemaLocation", f"{RAW}/_checkpoints/{name}/schema")
                  .load(f"{RAW}/{name}")
                  .select("*", F.col("_metadata.file_path").alias("_source_file"),
                          F.current_timestamp().alias("_ingested_at")))
        (stream.writeStream
         .option("checkpointLocation", f"{RAW}/_checkpoints/{name}/checkpoint")
         .trigger(availableNow=True)
         .toTable(target)
         .awaitTermination())
    else:  # local test: plain batch read with the same columns
        (spark.read.option("header", "true").csv(f"{RAW}/{name}")
         .select("*", F.col("_metadata.file_path").alias("_source_file"), F.current_timestamp().alias("_ingested_at"))
         .write.format("delta").mode("overwrite").saveAsTable(target))
    return spark.table(target).count()


for src in SOURCES:
    print(f"bronze_{src}: {ingest_bronze(src):,} rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3 · Silver: clean, validate, de-duplicate
# MAGIC **Data-quality rules** (rows that break one go to `silver_quarantine`, not into analytics):
# MAGIC carrier ID present · pallet count is a whole number from 1 to 40 · scheduled time parses.
# MAGIC Amended bookings are resolved by keeping the latest `booked_ts` per appointment.

# COMMAND ----------

ts = lambda c: F.expr(f"try_to_timestamp({c})")
num = lambda c, t: F.expr(f"try_cast({c} AS {t})")


def typed_appointments(bronze_name):
    a = (spark.table(T(bronze_name))
         .select("appointment_id", F.trim("carrier_id").alias("carrier_id"), "carrier_name", "door_id", "category",
                 "load_type", num("pallet_count", "INT").alias("pallet_count"),
                 num("temp_controlled", "INT").alias("temp_controlled"),
                 ts("scheduled_ts").alias("scheduled_ts"), ts("booked_ts").alias("booked_ts"), "_source_file")
         .withColumn("dq_rule", F.when(F.col("carrier_id").isNull() | (F.col("carrier_id") == ""), "missing_carrier")
                     .when(F.col("pallet_count").isNull() | ~F.col("pallet_count").between(1, 40), "bad_pallet_count")
                     .when(F.col("scheduled_ts").isNull(), "bad_scheduled_ts")))
    latest = Window.partitionBy("appointment_id").orderBy(F.col("booked_ts").desc_nulls_last())
    zone_of = None
    for d, z in DOOR_ZONE.items():                     # door -> zone lookup (CASE WHEN; safe under ANSI mode)
        zone_of = (F.when if zone_of is None else zone_of.when)(F.col("door_id") == d, F.lit(z))
    good = (a.filter("dq_rule IS NULL").drop("dq_rule", "_source_file")
            .withColumn("_rn", F.row_number().over(latest)).filter("_rn = 1").drop("_rn")
            .withColumn("zone", zone_of))
    bad = a.filter("dq_rule IS NOT NULL").select(F.lit(bronze_name).alias("source_table"), "appointment_id", "dq_rule",
                                                 "_source_file", F.current_timestamp().alias("quarantined_at"))
    return good, bad


appts_clean, appts_bad = typed_appointments("bronze_appointments")
future_clean, future_bad = typed_appointments("bronze_future_appointments")
appts_bad.unionByName(future_bad).write.format("delta").mode("overwrite").saveAsTable(T("silver_quarantine"))

# Upsert with Delta MERGE so late-arriving amendments update rows in place instead of duplicating them
appts_clean.limit(0).write.format("delta").mode("ignore").saveAsTable(T("silver_appointments"))
appts_clean.createOrReplaceTempView("appointments_updates")
spark.sql(f"""
    MERGE INTO {T('silver_appointments')} t
    USING appointments_updates s
    ON t.appointment_id = s.appointment_id
    WHEN MATCHED AND s.booked_ts > t.booked_ts THEN UPDATE SET *
    WHEN NOT MATCHED THEN INSERT *
""")
future_clean.write.format("delta").mode("overwrite").saveAsTable(T("silver_future_appointments"))

# COMMAND ----------

# Gate scans → one row per truck visit (duplicate scans collapse because we take min/max per event type)
ev = (spark.table(T("bronze_gate_events"))
      .select("appointment_id", "event_type", ts("event_ts").alias("event_ts"))
      .groupBy("appointment_id")
      .agg(F.min(F.when(F.col("event_type") == "ARRIVED", F.col("event_ts"))).alias("arrived_ts"),
           F.min(F.when(F.col("event_type") == "DOCK_START", F.col("event_ts"))).alias("dock_start_ts"),
           F.max(F.when(F.col("event_type") == "DOCK_END", F.col("event_ts"))).alias("dock_end_ts"),
           F.max((F.col("event_type") == "NO_SHOW").cast("int")).alias("no_show")))

minutes = lambda a, b: (F.unix_timestamp(b) - F.unix_timestamp(a)) / 60.0
visits = (spark.table(T("silver_appointments")).join(ev, "appointment_id", "left")
          .withColumn("no_show", F.coalesce("no_show", F.lit(0)))
          .withColumn("late_min", F.round(minutes("scheduled_ts", "arrived_ts"), 1))
          .withColumn("wait_min", F.round(minutes("arrived_ts", "dock_start_ts"), 1))
          .withColumn("unload_min", F.round(minutes("dock_start_ts", "dock_end_ts"), 1))
          .withColumn("dwell_min", F.round(minutes("arrived_ts", "dock_end_ts"), 1))
          .withColumn("on_time", (F.col("late_min") <= ON_TIME_TOLERANCE_MIN).cast("int"))
          .withColumn("long_wait", (F.col("wait_min") > LONG_WAIT_MIN).cast("int"))
          .withColumn("visit_date", F.to_date("scheduled_ts")))
visits.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(T("silver_visits"))

(spark.table(T("bronze_putaway_tasks"))
 .select("task_id", "appointment_id", "zone", "task_type", ts("created_ts").alias("created_ts"),
         ts("completed_ts").alias("completed_ts"), num("task_minutes", "DOUBLE").alias("task_minutes"))
 .dropDuplicates(["task_id"])
 .write.format("delta").mode("overwrite").saveAsTable(T("silver_putaway_tasks")))

(spark.table(T("bronze_exceptions"))
 .select("exception_id", "appointment_id", "exception_type", ts("reported_ts").alias("reported_ts"))
 .dropDuplicates(["exception_id"])
 .write.format("delta").mode("overwrite").saveAsTable(T("silver_exceptions")))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Data-quality report and Delta history

# COMMAND ----------

summary = spark.sql(f"""
    SELECT 'bronze appointment rows' AS item, COUNT(*) AS n FROM {T('bronze_appointments')}
    UNION ALL SELECT 'silver appointments (deduplicated)', COUNT(*) FROM {T('silver_appointments')}
    UNION ALL SELECT CONCAT('quarantined: ', dq_rule), COUNT(*) FROM {T('silver_quarantine')} GROUP BY dq_rule
    UNION ALL SELECT 'visits with arrival', COUNT(arrived_ts) FROM {T('silver_visits')}
    UNION ALL SELECT 'no-shows', SUM(no_show) FROM {T('silver_visits')}
    UNION ALL SELECT 'put-away tasks', COUNT(*) FROM {T('silver_putaway_tasks')}
    UNION ALL SELECT 'receiving exceptions', COUNT(*) FROM {T('silver_exceptions')}
""")
display(summary)
display(spark.sql(f"DESCRIBE HISTORY {T('silver_appointments')}").select("version", "timestamp", "operation", "operationMetrics"))
