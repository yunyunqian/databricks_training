# Lab 4 - Exploratory data analysis with Genie Code

**Section:** Part 4 - Exploratory data analysis  
**Time:** ~30 minutes  
**Level:** Beginner

## What you will do

Create a small synthetic vessel-maintenance dataset, then use **Genie Code** to explore it in a Databricks notebook. Ask questions in natural language, review generated code, inspect data-quality issues, and create charts and an evidence-based summary.

| Step | Task | What you learn |
|---|---|---|
| 1 | Create sample data | Store fictional maintenance records in a Delta table |
| 2 | Open Genie Code and add context | Give the assistant a clear dataset and objective |
| 3 | Profile the data | Check schema, missing values, duplicates, and invalid values |
| 4 | Explore distributions and relationships | Create charts and compare maintenance groups |
| 5 | Summarize and verify findings | Separate observed facts from assumptions |

> **Genie Code versus AI/BI Genie:** this lab uses the coding assistant inside a notebook, not a conversational Genie space. Genie Code can generate and run analysis code; you remain responsible for approving actions and checking the results.

---

## Before you start

You need:

- The workshop Databricks workspace and access to **Genie Code**
- Partner-powered AI features enabled at the account and workspace levels, with a supported region and an approved data-residency configuration
- Access to serverless notebook compute, or compatible compute your instructor provides
- The `drdc` catalog and `training` schema from [Lab 1 - Databricks fundamentals](./01_databricks_fundemental.md)
- `USE CATALOG`, `USE SCHEMA`, and `CREATE TABLE` permissions; `SELECT` if using a table created by your instructor

This lab generates its own sample data, so no download is required. All vessel identifiers, costs, and maintenance events are fictional. The table contains deliberate data-quality issues for teaching purposes.

Do not give Genie Code real operational, personal, or confidential data without your organization's approval.

---

## Step 1 - Create sample data

1. Create a notebook named `Lab 4 - EDA with Genie Code`.
2. Set its default language to **Python** so the assistant can use PySpark and plotting libraries.
3. Select **Serverless**, click **Activate once** if prompted, and wait for the solid green status dot.
4. Add a Python cell and run:

```python
from pyspark.sql import functions as F

maintenance_data = [
    (1, "VESSEL_A", "2026-11-01", "Engine", "Planned", 2.0, 500.0),
    (2, "VESSEL_A", "2026-11-02", "Cooling", "Corrective", 4.0, 1200.0),
    (3, "VESSEL_B", "2026-11-03", "Electrical", "Planned", 1.0, 200.0),
    (4, "VESSEL_C", "2026-11-04", "Ventilation", "Planned", 1.5, 300.0),
    (5, "VESSEL_B", "2026-11-05", "Engine", "Corrective", 6.0, 1800.0),
    (6, "VESSEL_C", "2026-11-06", "Cooling", "Planned", 3.0, 700.0),
    (7, "VESSEL_A", "2026-11-07", "Electrical", "Corrective", 2.5, 600.0),
    (8, "VESSEL_B", "2026-11-08", "Ventilation", "Planned", 1.0, 150.0),
    (9, "VESSEL_C", "2026-11-09", "Engine", "Planned", 4.0, 900.0),
    (10, "VESSEL_A", "2026-11-10", "Cooling", "Corrective", 8.0, 2500.0),
    (11, "VESSEL_B", "2026-11-11", "Electrical", "Corrective", None, 450.0),
    (12, "VESSEL_C", "2026-11-12", "Ventilation", "Planned", 2.0, None),
    (13, "VESSEL_A", "2026-11-13", "Engine", "Corrective", 120.0, 50000.0),
    (14, "VESSEL_B", "2026-11-14", "Cooling", "Planned", -1.0, 350.0),
    (15, "VESSEL_C", "2026-11-15", "Electrical", "Planned", 2.0, 400.0),
    (6, "VESSEL_C", "2026-11-06", "Cooling", "Planned", 3.0, 700.0),
]

maintenance_df = spark.createDataFrame(
    maintenance_data,
    "event_id INT, vessel_id STRING, event_date STRING, "
    "system STRING, maintenance_type STRING, duration_hours DOUBLE, cost_usd DOUBLE",
).withColumn("event_date", F.to_date("event_date"))

display(maintenance_df)
```

In a separate Python cell, save the raw data:

```python
maintenance_df.write.format("delta").mode("error").saveAsTable(
    "drdc.training.vessel_maintenance_eda"
)
```

> **What does `.mode("error")` mean?** If the target table does not exist, Spark creates it and writes the data. If it already exists, Spark raises an error instead of overwriting it or appending rows. This protects existing data and prevents accidental duplicate inserts when you rerun the cell. `"error"` is Spark's default save mode and is an alias for `"errorifexists"`.

If the table already exists, inspect it with your instructor before deciding whether to reuse it. Do not overwrite another participant's table.

### Data dictionary

| Column | Meaning |
|---|---|
| `event_id` | Intended unique maintenance event identifier |
| `vessel_id` | Fictional vessel identifier |
| `event_date` | Maintenance event date |
| `system` | Equipment category |
| `maintenance_type` | Planned or corrective maintenance |
| `duration_hours` | Maintenance duration in hours; not necessarily vessel downtime |
| `cost_usd` | Fictional event cost in US dollars |

**Check:** the raw table contains **16 rows**, **7 columns**, and **3 vessels**. Leave its deliberate issues in place for EDA.

---

## Step 2 - Open Genie Code and add context

1. Open the notebook's **Genie Code** side panel.
2. Use **Add context**, or type `@` and select the table `drdc.training.vessel_maintenance_eda` from the suggestions.
3. Keep action approvals enabled for this workshop. Review proposed edits and code execution before allowing them.
4. Keep the notebook tab open while the agent works.

> **Why type `@` and select the table?** Selecting the suggestion adds an explicit reference to the actual table as context for Genie Code, rather than just mentioning its name in plain text. This helps the assistant identify the correct dataset and use its schema and available metadata when generating analysis code, reducing ambiguity and guesses about column names. **Add context** is an alternative way to attach the same resource. The reference does not grant new permissions: Genie Code can only access data you are authorized to use.

Paste this prompt:

```text
Perform exploratory data analysis on drdc.training.vessel_maintenance_eda
in this notebook. This is a small, fictional vessel-maintenance dataset.

First propose a short plan. Do not modify, overwrite, or drop the source table.
Use PySpark for data profiling. Create charts only from this small dataset
or from aggregated results. Explain each result in Markdown.

Start with schema, row count, distinct vessels, date range, missing values,
duplicate rows, duplicate event IDs, and invalid numeric values.
Do not train a model or install packages.
```

**Check:** the plan references the correct table and starts with data quality, not model training. Reject any proposed source-table modification or unrelated data access.

> Good prompts specify the data, objective, constraints, and expected output. Genie Code can only access assets allowed by your permissions, but you should still review its actions.

---

## Step 3 - Profile the data and investigate quality issues

Allow the profiling code to run, then compare the outputs against these known facts:

| Check | Expected raw result |
|---|---|
| Rows | 16 |
| Distinct event IDs | 15 |
| Distinct vessels | 3 |
| Date range | 2026-11-01 to 2026-11-15 |
| Exact duplicate | Event 6 appears twice; one extra duplicate row |
| Missing duration | Event 11 |
| Missing cost | Event 12 |
| Negative duration | Event 14, `-1.0` hours |
| Unusually large event | Event 13, `120.0` hours and `$50,000` |

An outlier rule might identify additional events. Require the assistant to explain the rule rather than declaring every flagged point an error.

Follow up with:

```text
Create a separate analysis DataFrame without changing the source table.
Remove only exact duplicate rows. Separate records with negative duration
or negative cost into an invalid-record DataFrame.
Retain rows with missing values and the unusually large event 13.
Do not replace missing numeric values with zero.

Report raw, deduplicated, invalid, and analysis row counts.
Show which event IDs have missing fields. Explain how nulls affect aggregates.
```

**Check:** **16 raw rows**, **15 after exact deduplication**, **1 invalid record**, and **14 analysis rows** after separating event 14. Events 11, 12, and 13 remain in the analysis dataset.

SQL and Spark averages ignore `NULL` values; missing cost is not zero cost. Ask for both record counts and non-null measurement counts when comparing groups.

---

## Step 4 - Explore distributions and relationships

Use this prompt:

```text
Using the analysis DataFrame from the previous step, create:
1. A bar chart of maintenance event counts by equipment system.
2. A comparison of planned versus corrective maintenance: event count,
   non-null duration count, mean duration, and median duration.
3. A scatter plot of duration_hours versus cost_usd, labeling event 13.
   State how many rows are omitted because either measure is missing.

Explain how the large event affects means and chart scales.
Show a sensitivity comparison with event 13 excluded, but keep the original
analysis DataFrame unchanged. Do not claim causation or operational readiness.
```

Review the code and charts. Because the dataset is tiny, collecting it into pandas for plotting is acceptable here; that pattern should not be applied blindly to large tables.

**Checks on the 14-row analysis dataset:**

- **8 planned** and **6 corrective** events
- **3 Cooling**, **4 Electrical**, **4 Engine**, and **3 Ventilation** events
- The scatter plot uses **12 complete rows**, omitting events 11 and 12
- Event 13 is visibly extreme compared with the other records
- Excluding event 13 for sensitivity analysis leaves **13 rows**, not a modified source table

> A strong relationship in a small synthetic dataset does not prove that longer maintenance causes higher costs. The extreme event can dominate both statistics and visual interpretation.

---

## Step 5 - Summarize and verify findings

Ask Genie Code:

```text
Add a final Markdown summary to this notebook containing:
- Three findings backed by specific computed values or chart outputs.
- Data-quality issues and the exact handling applied.
- A comparison of results with and without event 13.
- Limitations: small synthetic sample, missing values, and no causal evidence.
- Three questions we would investigate with a larger real dataset.

Separate observed facts from hypotheses. Do not invent values or recommend
operational actions from this teaching dataset.
```

Verify the basic raw counts yourself in a new Python cell:

```python
raw_df = spark.table("drdc.training.vessel_maintenance_eda")

display(
    raw_df.agg(
        F.count("*").alias("raw_rows"),
        F.countDistinct("event_id").alias("distinct_event_ids"),
        F.countDistinct("vessel_id").alias("distinct_vessels"),
        F.min("event_date").alias("first_event"),
        F.max("event_date").alias("last_event"),
    )
)
```

**Expected:** `16`, `15`, `3`, `2026-11-01`, and `2026-11-15`.

The deliverable is your saved notebook with executed profiling cells, charts, and a Markdown summary. Confirm that the source table still has **16 rows** and that no unresolved cell errors remain.

---

## Troubleshooting

| Symptom | What to check |
|---|---|
| Genie Code or Agent mode is unavailable | Ask your instructor to verify partner-powered AI settings, regional availability, and workspace access. |
| Assistant selects the wrong table | Add the exact table as context and restate its fully qualified name. |
| Permission error | Verify catalog/schema access and table permissions with your instructor. |
| Generated code fails | Read the error and ask Genie Code to fix the affected cell; review the fix before running it. |
| Assistant fills nulls with zero or removes the outlier silently | Reject that change and require an explicit handling policy. |
| Counts differ from the checks | Inspect source-table contents, duplicate handling, and filters before accepting the summary. |
| A chart hides most records | Ask for a second view or an appropriate scale, clearly labeled, while retaining the full-data view. |

---

## Wrap-up

You can now give Genie Code a bounded EDA task, review generated analysis, investigate data quality, and verify claims against executed outputs.

Keep the raw workshop table and your saved notebook unless your instructor asks you to remove them.

**Next:** [Lab 5 - Databricks AI Functions](./05_ai_functions.md).

## Reference

- [Use Genie Code for data science](https://learn.microsoft.com/en-us/azure/databricks/notebooks/ds-agent)
- [Use Genie Code](https://learn.microsoft.com/en-us/azure/databricks/genie-code/use-genie-code)
