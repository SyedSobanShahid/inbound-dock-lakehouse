"""Usage: python3 tests/test_pandas_logic.py  (needs only numpy, pandas, scikit-learn)

Pandas-only test of notebooks 02 (model training cell) and 03 (recommendation + Monte Carlo cells).
Spark-side silver/gold logic is mirrored in pandas here; the notebook cells themselves are exec'd verbatim."""
import sys, types, os, time, contextlib, uuid
import numpy as np, pandas as pd
import tempfile
NB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "notebooks")
os.environ["LOCAL_RAW_DIR"] = tempfile.mkdtemp(prefix="inbound_raw_"); os.environ["LOCAL_MLFLOW_URI"] = "stub"
# ---- stubs
for m in ["pyspark", "pyspark.sql"]: sys.modules[m] = types.ModuleType(m)
sys.modules["pyspark.sql"].functions = types.SimpleNamespace(); sys.modules["pyspark.sql"].Window = object
ml = types.ModuleType("mlflow"); runs = {}
class Run:
    def __init__(s): s.info = types.SimpleNamespace(run_id=uuid.uuid4().hex)
@contextlib.contextmanager
def start_run(run_name=None):
    r = Run(); yield r
ml.start_run = start_run
for f in ["set_registry_uri", "set_tracking_uri", "set_experiment", "log_params", "log_metrics"]: setattr(ml, f, lambda *a, **k: None)
sk = types.ModuleType("mlflow.sklearn"); sk.log_model = lambda *a, **k: types.SimpleNamespace(model_uri="models:/m-stub"); ml.sklearn = sk
ml.autolog = lambda *a, **k: None; ml.__version__ = "stub"
mo = types.ModuleType("mlflow.models"); mo.infer_signature = lambda *a, **k: None
tr = types.ModuleType("mlflow.tracking"); tr.MlflowClient = object
sys.modules.update({"mlflow": ml, "mlflow.sklearn": sk, "mlflow.models": mo, "mlflow.tracking": tr})
class W:
    def __init__(s, pdf): s.pdf = pdf
    def __getattr__(s, k): return lambda *a, **kw: s
    def saveAsTable(s, name): Spark.tables[name.split(".")[-1]] = s.pdf; print(f"   [write {name}]")
class FakeDF:
    def __init__(s, pdf): s.pdf = pdf
    def select(s, *c): return FakeDF(s.pdf[list(c)])
    def toPandas(s): return s.pdf.copy()
    @property
    def write(s): return W(s.pdf)
class Spark:
    tables = {}
    def sql(s, *a): pass
    def table(s, n): return FakeDF(s.tables[n.split(".")[-1]])
    def createDataFrame(s, pdf): return FakeDF(pdf)
spark = Spark()
def display(x): print((x.pdf if isinstance(x, FakeDF) else x).to_string()[:3000])
g = {"spark": spark, "display": display}
cells = lambda f: open(f"{NB}/{f}").read().split("# COMMAND ----------")
for c in cells("00_setup.py"):
    if "# MAGIC" in c and "import" not in c: continue
    exec(c, g)
c01 = [c for c in cells("01_ingest_bronze_silver.py") if "def generate_raw" in c][0].split("raw = generate_raw()")[0]
exec(c01, g)
raw = g["generate_raw"]()
# ---- pandas mirror of silver
a = raw["appointments"].copy()
a["pallet_count"] = pd.to_numeric(a["pallet_count"], errors="coerce")
a["scheduled_ts"] = pd.to_datetime(a["scheduled_ts"], errors="coerce"); a["booked_ts"] = pd.to_datetime(a["booked_ts"])
a["carrier_id"] = a["carrier_id"].replace("", np.nan)
bad = a["carrier_id"].isna() | a["pallet_count"].isna() | ~a["pallet_count"].between(1, 40) | a["scheduled_ts"].isna()
print("quarantined", int(bad.sum()))
a = a[~bad].sort_values("booked_ts").drop_duplicates("appointment_id", keep="last")
a["zone"] = a["door_id"].map(g["DOOR_ZONE"]); a["pallet_count"] = a["pallet_count"].astype(int)
ev = raw["gate_events"].copy(); ev["event_ts"] = pd.to_datetime(ev["event_ts"])
pv = ev.pivot_table(index="appointment_id", columns="event_type", values="event_ts", aggfunc="min")
v = a.merge(pv, left_on="appointment_id", right_index=True, how="left")
v["no_show"] = v["NO_SHOW"].notna().astype(int)
mins = lambda x, y: (y - x).dt.total_seconds() / 60
v["late_min"] = mins(v["scheduled_ts"], v["ARRIVED"]); v["wait_min"] = mins(v["ARRIVED"], v["DOCK_START"])
v["unload_min"] = mins(v["DOCK_START"], v["DOCK_END"])
v["on_time"] = (v["late_min"] <= 15).astype(float).where(v["ARRIVED"].notna())
v["long_wait"] = (v["wait_min"] > 30).astype(float).where(v["ARRIVED"].notna())
v["arrived_ts"] = v["ARRIVED"]
t = time.time(); feat = g["schedule_features_pd"](a); print("pd features secs", round(time.time() - t, 1))
h = v[v["arrived_ts"].notna()].copy(); h["_e"] = h["scheduled_ts"].astype("int64") // 10**9
h = h.sort_values("_e"); grp = h.groupby("carrier_id")
h["cnt"] = grp.cumcount() + 1; h["s_on"] = grp["on_time"].cumsum(); h["s_late"] = grp["late_min"].cumsum()
feat["_k"] = feat["scheduled_ts"].astype("int64") // 10**9 - 86400
m = pd.merge_asof(feat.sort_values("_k"), h[["carrier_id", "_e", "cnt", "s_on", "s_late"]].rename(columns={"_e": "_k"}),
                  on="_k", by="carrier_id", direction="backward", allow_exact_matches=True)
m["carrier_hist_visits"] = m["cnt"].fillna(0); m["carrier_hist_ontime_rate"] = (m["s_on"] / m["cnt"]).fillna(h["on_time"].mean())
m["carrier_hist_avg_late"] = (m["s_late"] / m["cnt"]).fillna(0.0)
train = m.merge(v[["appointment_id", "long_wait", "wait_min"]], on="appointment_id")
train = train[train["long_wait"].notna()]
spark.tables["ml_training_set"] = train
print("training rows", len(train), "long-wait rate", round(train["long_wait"].mean(), 3))
# ---- exec 02 training cell verbatim
c02 = [c for c in cells("02_gold_and_model.py") if "candidates = {" in c][0]
exec(c02, g)
best = g["leaderboard"].iloc[0]["run_name"]; model = g["candidates"][best]
# ---- plan for 03
fut = raw["future_appointments"].copy()
fut["scheduled_ts"] = pd.to_datetime(fut["scheduled_ts"]); fut["pallet_count"] = fut["pallet_count"].astype(int)
fut["zone"] = fut["door_id"].map(g["DOOR_ZONE"])
plan = g["schedule_features_pd"](fut)
cn = h.groupby("carrier_id").agg(carrier_hist_visits=("on_time", "size"), carrier_hist_ontime_rate=("on_time", "mean"),
                                 carrier_hist_avg_late=("late_min", "mean")).reset_index()
plan = plan.merge(cn, on="carrier_id", how="left").fillna({"carrier_hist_visits": 0, "carrier_hist_ontime_rate": h["on_time"].mean(), "carrier_hist_avg_late": 0.0})
plan["risk"] = model.predict_proba(g["model_frame"](plan))[:, 1]
print("plan risk: mean", round(plan["risk"].mean(), 3), ">=0.35:", int((plan["risk"] >= .35).sum()))
g.update({"plan": plan, "model": model, "visits": FakeDF(v), "arrived": FakeDF(v[v["arrived_ts"].notna()])})
c03 = cells("03_schedule_recommendations.py")
t = time.time()
exec([c for c in c03 if "RISK_THRESHOLD =" in c][0], g); print("rec secs", round(time.time() - t, 1))
t = time.time()
exec([c for c in c03 if "def simulate" in c][0], g); print("sim secs", round(time.time() - t, 1))
