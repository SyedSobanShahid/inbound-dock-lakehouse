# Databricks notebook source
# MAGIC %md
# MAGIC # Run the whole project
# MAGIC Attach to **Serverless** and click **Run all**. Takes a few minutes on Free Edition.
# MAGIC Creates the `inbound_ops` schema in your workspace catalog, a Volume with the raw files, Bronze/Silver/Gold
# MAGIC Delta tables, an MLflow experiment with two runs, and the registered model `inbound_ops.wait_risk_model`.

# COMMAND ----------

# MAGIC %run ./01_ingest_bronze_silver

# COMMAND ----------

# MAGIC %run ./02_gold_and_model

# COMMAND ----------

# MAGIC %run ./03_schedule_recommendations
