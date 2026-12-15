# Walkthrough: run it, demo it, defend it

## Part 1 · Run it on Databricks Free Edition (first time, ~15 minutes)

1. Go to databricks.com/learn/free-edition and sign up. Using your Google account is fastest.
2. In the left sidebar, click **Workspace**, then **Create → Git folder**. Paste
   `https://github.com/SyedSobanShahid/inbound-dock-lakehouse` and click **Create Git folder**.
3. Open the folder, then `notebooks`. (No Git folder option? Use **⋮ → Import → File** and upload the five files from
   `notebooks/` into one folder, keeping their names, because the notebooks call each other by name.)
4. First run: open `01_ingest_bronze_silver`, pick **Serverless** at the top right, click **Run all**; then do the same for `02_gold_and_model` and `03_schedule_recommendations`. After that, `RUN_ALL` does all three in one go.
5. Wait for it to finish (a few minutes). Then check four things:
   - **Catalog** (sidebar) → your workspace catalog → `inbound_ops`: about 20 tables, plus the Volume `raw` and the model `wait_risk_model`.
   - The last cell of notebook 02 prints the model line ("Registered … PR-AUC … ROC-AUC …").
   - The last cell of notebook 03 shows the what-if table.
   - **Experiments** (sidebar) holds two runs: `logistic_regression` and `gradient_boosting`.
6. Screenshot those outputs, or copy them into a message to Claude. Those numbers go into the README and your resume.

**If something fails**, copy the error text and the cell it came from. Common fixes:
- *Permission denied on CREATE SCHEMA or VOLUME*: replace `CATALOG = spark.sql(...)` in `00_setup` with your catalog name from the Catalog page.
- *Quota reached*: Free Edition caps daily compute. Wait until tomorrow; nothing is lost.

## Part 2 · The 3-minute demo (for a Solutions Engineer interview)

1. **Problem (20 s).** "A DC gets ~45 trucks a day on 12 doors. Waits over 30 minutes cost detention and overtime. The question: can we see tomorrow's problem bookings today and fix the schedule?"
2. **Lakehouse (60 s).** Open notebook 01:
   - Auto Loader picks up raw files from a Volume, so re-runs are incremental.
   - Silver enforces quality rules and sends bad rows to a quarantine table with the reason.
   - MERGE handles amended bookings. Show `DESCRIBE HISTORY`.
3. **Gold + dashboard (40 s).** Show the congestion heatmap: waiting piles up from 7 to 9am on weekdays. Then show the carrier scorecard.
4. **Model (40 s).** Open the MLflow experiment:
   - two models compared on a time-based holdout;
   - PR-AUC chosen because long waits are the minority;
   - the winner is registered in Unity Catalog under a `champion` alias.
5. **Decision (40 s).** Open notebook 03:
   - suggested moves, all `PENDING_PLANNER_APPROVAL`;
   - the Monte Carlo check that the moves actually cut waiting, with a 95% interval.

   Close with: "The model proposes, the simulation checks, a person approves."

## Part 3 · Questions you'll likely get

**Why Auto Loader instead of `spark.read`?**
It tracks which files it has already processed (in a checkpoint). New nightly files are picked up without reprocessing old ones, and the schema is handled for you. On serverless, `trigger(availableNow=True)` runs it like a batch job that processes everything new and then stops.

**What's the medallion architecture and why use it?**
- Bronze is raw and as delivered, so you can always replay.
- Silver is clean, typed and deduplicated, a single trustworthy version.
- Gold is shaped for a business question.

Bugs get fixed in one layer without re-ingesting, and each consumer reads the layer it needs.

**How did you avoid data leakage?**
- Every feature is known at booking time: slot, load, how busy the door and zone are booked.
- Carrier history only counts visits at least 24 hours before the appointment, via a window with `rangeBetween(unboundedPreceding, -86400)`.
- Validation is time-based: train on the first 10 weeks, test on the last 3.

**Why PR-AUC and not accuracy?**
Only about 17% of trucks wait over 30 minutes. A model that always says "no wait" is 83% accurate and useless. PR-AUC measures how well you rank the real long waits at the top. I also report what share of long waits you catch by reviewing the riskiest 20% of bookings, which a planner can act on.

**Why did logistic regression beat gradient boosting?** *(check which one won in your run)*
The signal is mostly additive: crowding on the door before you, the hour, and the carrier's lateness. With ~2,400 training rows, the simpler model generalizes better. Its probabilities are also well calibrated, which matters because the slot search adds them up into "expected long waits".

**What does MERGE give you over overwrite?**
- Upserts: an amended booking updates its row instead of duplicating it.
- An audit trail in the Delta transaction log (`DESCRIBE HISTORY`).
- Time travel to any earlier version.

**How would you productionize this?**
- Schedule `RUN_ALL` as a Databricks Job each night.
- Point Auto Loader at the real exports.
- Serve the champion model from Unity Catalog, or batch-score as here.
- Push the suggested moves to the yard or scheduling system for approval.
- Monitor drift by comparing predicted risk with actual waits in `gold_daily_kpis`.

**Is the data real?**
No, and say so plainly. It's synthetic, generated by a queue simulation so that waits come from real congestion mechanics. That's why the features carry real signal and the what-if test means something. The pipeline is built to swap in real exports.

**Isn't the Monte Carlo check circular?**
Partly, and say so. The replay never uses the model, and it uses lateness and unload speeds estimated from history, not the generator's true values. But the queue logic is the same one that made the synthetic data, so here it is a consistency check. On real data I would validate the way operations would: roll the suggestions out on some days and compare actual waits with similar days that kept the original schedule.

**What would you do with more time?**
- Move ingestion into a Lakeflow Declarative Pipeline with expectations.
- Add a Genie space for planners.
- Use the queue simulator inside the search (optimize directly on simulated wait) instead of only checking afterwards.
