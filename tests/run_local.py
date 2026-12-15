"""Run the Databricks notebooks locally with open-source Spark + Delta + MLflow, to test the logic.
Usage: python tests/run_local.py   (needs Java 17, pyspark, delta-spark, mlflow, scikit-learn)
Executes notebooks/RUN_ALL.py the way Databricks would: cells in order, %run inlines another notebook,
markdown cells are skipped, display() prints."""
import os, re, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
NB = os.path.join(HERE, "..", "notebooks")
work = os.environ.get("LOCAL_WORK_DIR") or tempfile.mkdtemp(prefix="inbound_ops_")
os.environ.setdefault("LOCAL_RAW_DIR", os.path.join(work, "raw"))
os.environ.setdefault("LOCAL_MLFLOW_URI", "sqlite:///" + os.path.join(work, "mlflow.db"))

from delta import configure_spark_with_delta_pip
from pyspark.sql import SparkSession

builder = (SparkSession.builder.master("local[4]").appName("inbound-ops-local")
           .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
           .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
           .config("spark.sql.warehouse.dir", os.path.join(work, "warehouse"))
           .config("spark.sql.ansi.enabled", "true")            # serverless runs with ANSI mode on
           .config("spark.sql.session.timeZone", "UTC")          # serverless default
           .config("spark.sql.shuffle.partitions", "4")
           .config("spark.ui.enabled", "false"))
spark = configure_spark_with_delta_pip(builder).getOrCreate()
spark.sparkContext.setLogLevel("ERROR")


def display(df, n=25):
    try:
        df.show(n, truncate=60)
    except AttributeError:
        print(df)


ns = {"spark": spark, "display": display, "__name__": "__notebook__"}


def run_notebook(name, depth=0):
    src = open(os.path.join(NB, name if name.endswith(".py") else name + ".py")).read()
    for cell in src.split("# COMMAND ----------"):
        m = re.search(r"# MAGIC %run \./(\S+)", cell)
        if m:
            print("  " * depth + f"%run {m.group(1)}")
            run_notebook(m.group(1), depth + 1)
            continue
        if "# MAGIC %md" in cell or not cell.strip() or cell.strip() == "# Databricks notebook source":
            continue
        code = "\n".join(l for l in cell.splitlines() if not l.startswith("# MAGIC"))
        exec(compile(code, name, "exec"), ns)


t0 = time.time()
run_notebook(sys.argv[1] if len(sys.argv) > 1 else "RUN_ALL")
print(f"\nOK in {time.time() - t0:.0f}s. Work dir: {work}")
