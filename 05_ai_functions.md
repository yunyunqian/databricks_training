# Lab 5 - Databricks AI Functions

**Section:** Part 5 - AI Functions  
**Time:** ~35 minutes  
**Level:** Beginner

## What you will do

In this lab you start with simple SQL queries for classification, translation, and text similarity, then forecast movement from five synthetic AIS reports. Finally, use `ai_query` to select an LLM endpoint and guide its responses with one-shot and few-shot prompts.

| Step | Task | What you learn |
|---|---|---|
| 1 | Try simple AI queries | Classify, translate, and compare text |
| 2 | Predict synthetic vessel movement | Compare time-series forecasting with feature-based prediction and add a buffer |
| 3 | Use ai_query with your choice of endpoint | Select an LLM and provide one-shot or few-shot prompts |

> **Why this matters for data scientists:** AI Functions can turn unstructured text into useful signals without building a separate model-serving integration. Treat their outputs as model predictions, not guaranteed facts.

---

## Before you start

You need:

- Access to the workshop Databricks workspace
- The `drdc` catalog and `training` schema from [Lab 1 - Databricks fundamentals](./01_databricks_fundemental.md)
- `USE CATALOG`, `USE SCHEMA`, and `CREATE TABLE` on the relevant catalog and schema
- Serverless notebook compute with support for the AI Functions used here, or compatible compute approved by your instructor
- A workspace region and configuration that support these AI Functions
- Access to a **Pro or Serverless SQL warehouse** for `ai_forecast` in Step 2; ask your instructor to confirm that AI Forecast V2 is enabled where required
- For the `ai_predict_value` alternative in Step 2d, a workspace admin must enable the **Predictive AI Functions** Beta preview
- For Step 3, an available LLM serving endpoint and `CAN QUERY` permission on it; ask your instructor for the exact endpoint name
- Your instructor's approval to incur model inference charges

These functions have regional and runtime requirements. Ask your instructor to verify availability before the workshop. Skip the optional `ai_predict_value` alternative if its preview is disabled.

Use only the fictional examples provided here. Do not submit personal, confidential, or production data without your organization's approval.

Throughout this lab, use:

| Object | Name |
|---|---|
| Catalog | `drdc` |
| Schema | `training` |

> AI Function calls can incur charges. Keep the dataset small and avoid repeatedly running inference cells. The exact model output may change between calls.

---

## Step 1 - Get started with simple AI queries

1. Create a notebook named `Lab 5 - AI Functions`, or use the notebook your instructor provides.
2. Set its default language to **SQL** using the notebook's language selector.
3. Select **Serverless** in the compute selector. If prompted, click **Activate once**.
4. Wait for a **solid green dot** next to **Serverless** before running code.

All examples in this lab use SQL. Since SQL is the notebook's default language, no `%sql` prefix is needed. Step 2 uses the SQL Editor with a SQL warehouse instead of notebook serverless compute. Run each example separately; these first queries do not require a table.

### 1a. Classify a message

```sql
SELECT ai_classify('My password is leaked.', ARRAY('urgent', 'not urgent'));
```

**What to look for:** the model should normally return `urgent`. You supply the possible labels, and the model selects the best match.

This simple array-of-labels example uses the legacy classification interface, which returns a string. Step 3 introduces the explicitly versioned 2.1 interface and its structured output.

### 1b. Translate text

```sql
SELECT ai_translate('how are you', 'fr');
```

**What to look for:** a French translation such as "Comment allez-vous ?" The target language code `fr` means French; wording can vary.

### 1c. Compare two sentences with ai_similarity

Use two fictional, non-operational examples about ship maintenance that a Navy team might recognize:

```sql
SELECT ai_similarity(
  'The maintenance team will inspect the ship cooling system during the next port visit.',
  'Technicians plan to check the vessel cooling equipment while it is docked.'
) AS similarity_score;
```

Both sentences describe a similar maintenance activity using different wording. `ai_similarity` returns a floating-point semantic similarity score; higher scores indicate closer meaning. Use the score for relative comparisons and ranking, not as a probability or a pass/fail threshold. Do not expect a fixed numeric result.

Now compare two fictional defect-check operations involving different equipment and defects:

```sql
SELECT ai_similarity(
  'Inspect the ship cooling pump seal for a coolant leak.',
  'Check the galley refrigerator door hinge for loose mounting screws.'
) AS different_operations_similarity;
```

**What to look for:** a lower score than the previous pair is expected because these checks concern different systems, components, and defect types. Both still describe inspections, so shared wording may contribute to similarity; a lower score is not guaranteed. Semantic similarity alone cannot confirm whether two defect reports describe the same fault or whether equipment is defective.

---

## Step 2 - Forecast synthetic vessel movement

> **Important: `ai_forecast` requires a Pro or Serverless SQL warehouse, so this step uses the SQL Editor, not notebook serverless compute.**

AIS (Automatic Identification System) reports include a vessel identifier, timestamp, position, speed over ground, and course over ground. Here you will use **five synthetic reports for one fictional vessel**, not live AIS or a real vessel identifier.

Use **`ai_forecast`** for this time-series demonstration. It extrapolates numeric observations over time; a text-generation function is not an appropriate substitute for a numeric trajectory model.

> **Compute requirement:** Databricks documents `ai_forecast` for **Pro or Serverless SQL warehouses**. Open **SQL** > **SQL Editor**, create a query, and select the warehouse your instructor provides. Notebook serverless compute is not the same as a serverless SQL warehouse. Run all queries in Step 2 in the SQL Editor, without `%sql`.

In the SQL Editor, open the warehouse selector in the top-right corner. The screenshot below shows a warehouse named **drdc** with **Type: Serverless** and a green status dot. Confirm that your selected warehouse is **Pro** or **Serverless** and is running before executing the queries. The warehouse name is separate from the catalog name, even though both are `drdc` in this example.

![SQL Editor running ai_forecast with the drdc warehouse selected and its Serverless type shown](./images/ai-forecast-sql-warehouse.png)

### 2a. Create five synthetic AIS reports

Create the input table:

```sql
CREATE TABLE drdc.training.ai_ais_synthetic (
  vessel_id STRING,
  observed_at TIMESTAMP,
  latitude DOUBLE,
  longitude DOUBLE,
  speed_knots DOUBLE,
  course_degrees DOUBLE
)
USING DELTA;
```

If the table already exists, check with your instructor before proceeding. Insert these five reports once:

```sql
INSERT INTO drdc.training.ai_ais_synthetic
VALUES
  ('SYNTHETIC_001', TIMESTAMP '2026-11-25 00:00:00', 30.000, -40.000, 2.9, 60.0),
  ('SYNTHETIC_001', TIMESTAMP '2026-11-25 00:05:00', 30.002, -39.996, 2.9, 60.0),
  ('SYNTHETIC_001', TIMESTAMP '2026-11-25 00:10:00', 30.004, -39.992, 2.9, 60.0),
  ('SYNTHETIC_001', TIMESTAMP '2026-11-25 00:15:00', 30.006, -39.988, 2.9, 60.0),
  ('SYNTHETIC_001', TIMESTAMP '2026-11-25 00:20:00', 30.008, -39.984, 2.9, 60.0);
```

Preview the observations:

```sql
SELECT *
FROM drdc.training.ai_ais_synthetic
ORDER BY observed_at;
```

**Check:** exactly **5 rows**, at five-minute intervals, showing a gradual northeast movement. Coordinates use latitude/longitude in degrees; speed is in knots and course is clockwise from north. These timestamps are interpreted in your SQL session's timezone; real AIS ingestion should normalize timestamps to UTC.

### 2b. Forecast the next positions

Forecast latitude and longitude and save the result:

```sql
CREATE TABLE drdc.training.ai_ais_forecast
USING DELTA
AS
SELECT *
FROM ai_forecast(
  TABLE(drdc.training.ai_ais_synthetic),
  horizon => TIMESTAMP '2026-11-25 00:40:00',
  time_col => 'observed_at',
  value_col => ARRAY('latitude', 'longitude'),
  group_col => 'vessel_id',
  frequency => '5min',
  prediction_interval_width => 0.95,
  version => '2'
);
```

The horizon is **exclusive**: the requested forecast timestamps are **00:25, 00:30, and 00:35**, not 00:40.

Inspect the stored predictions:

```sql
SELECT
  vessel_id,
  observed_at,
  latitude_forecast,
  longitude_forecast,
  latitude_lower,
  latitude_upper,
  longitude_lower,
  longitude_upper
FROM drdc.training.ai_ais_forecast
ORDER BY observed_at;
```

**Check:** expect **3 forecast rows** with coordinate forecasts and lower/upper prediction bounds. Review for `NULL` values and valid coordinate ranges (latitude -90 to 90, longitude -180 to 180). If the service rejects the short series or returns invalid results, inspect the error with your instructor; do not silently substitute made-up predictions.

The model forecasts numeric coordinate series; this example does **not** use speed or course as model inputs. It does not enforce vessel dynamics, coastlines, or navigable routes. Five observations are an API demonstration, not enough evidence to validate a reliable vessel-route predictor.

### 2c. Add an illustrative buffer zone

For a simple tabular demonstration, surround each predicted position with an **approximate rectangular zone extending 500 meters north, south, east, and west**. This uses a local degrees-to-meters approximation at the forecast latitude:

```sql
WITH buffered AS (
  SELECT
    vessel_id,
    observed_at,
    latitude_forecast,
    longitude_forecast,
    500.0 / 111320.0 AS latitude_offset,
    500.0 / (111320.0 * COS(RADIANS(latitude_forecast))) AS longitude_offset
  FROM drdc.training.ai_ais_forecast
)
SELECT
  vessel_id,
  observed_at,
  latitude_forecast,
  longitude_forecast,
  latitude_forecast - latitude_offset AS buffer_south_latitude,
  latitude_forecast + latitude_offset AS buffer_north_latitude,
  longitude_forecast - longitude_offset AS buffer_west_longitude,
  longitude_forecast + longitude_offset AS buffer_east_longitude
FROM buffered
ORDER BY observed_at;
```

**Check:** each forecast has four buffer boundaries around its predicted center. This is a rectangle, **not a 500-meter-radius circle**, a continuous route corridor, or a geodesically accurate buffer. The approximation is only for this small synthetic example, away from the poles and the antimeridian.

The fixed 500-meter zone is a chosen demonstration distance, **not model uncertainty**. Likewise, separate latitude/longitude prediction intervals do not establish a calibrated 95% joint geographic coverage region.

> **For real work:** use substantially more historical AIS data, hold out later observations for evaluation, compare against a constant-speed/course baseline, and measure geodesic position error. Construct accurate buffers using appropriate spatial tools and validate their coverage. Do not use this toy forecast for navigation or safety decisions.

### 2d. Alternative: predict movement with ai_predict_value

Stay in the **SQL Editor** with the Pro or Serverless SQL warehouse. This alternative requires the **Predictive AI Functions** Beta preview to be enabled by your workspace admin.

`ai_predict_value` learns from rows with known numeric targets and predicts for rows where the target is `NULL`. Reuse the five AIS reports from Step 2a; you do not need to run `ai_forecast` first.

We will predict the **change in latitude and longitude over the next five minutes**, then add that change to the current position. This models movement rather than asking a regression model to extrapolate absolute coordinates directly.

**Prepare the training rows and the row to score**

```sql
CREATE TABLE drdc.training.ai_ais_prediction_input
USING DELTA
AS
SELECT
  vessel_id,
  observed_at,
  latitude,
  longitude,
  speed_knots,
  SIN(RADIANS(course_degrees)) AS course_sin,
  COS(RADIANS(course_degrees)) AS course_cos,
  LEAD(latitude) OVER (
    PARTITION BY vessel_id ORDER BY observed_at
  ) - latitude AS latitude_change,
  LEAD(longitude) OVER (
    PARTITION BY vessel_id ORDER BY observed_at
  ) - longitude AS longitude_change
FROM drdc.training.ai_ais_synthetic;
```

Sine and cosine encode course without treating 359 degrees and 1 degree as far apart. The `LEAD` expressions use the next report as the training outcome. Because the synthetic reports are exactly five minutes apart, each target represents a five-minute displacement.

Inspect the inputs:

```sql
SELECT *
FROM drdc.training.ai_ais_prediction_input
ORDER BY observed_at;
```

**Check:** there are **5 rows**. The first **4 rows** have both movement targets populated. Only the final report, at **00:20**, has `NULL` targets and will be scored. With real AIS, verify sampling intervals, duplicates, and gaps before constructing fixed-horizon labels.

**Predict latitude and longitude changes**

Each call supports **one numeric target**, so train two models and join their scored rows:

```sql
CREATE TABLE drdc.training.ai_ais_predictions
USING DELTA
AS
WITH latitude_predictions AS (
  SELECT *
  FROM ai_predict_value(
    input => TABLE(drdc.training.ai_ais_prediction_input),
    target_col => 'latitude_change',
    feature_cols => ARRAY(
      'latitude', 'longitude', 'speed_knots', 'course_sin', 'course_cos'
    ),
    seed => 42
  )
),
longitude_predictions AS (
  SELECT *
  FROM ai_predict_value(
    input => TABLE(drdc.training.ai_ais_prediction_input),
    target_col => 'longitude_change',
    feature_cols => ARRAY(
      'latitude', 'longitude', 'speed_knots', 'course_sin', 'course_cos'
    ),
    seed => 42
  )
)
SELECT
  lat.vessel_id,
  lat.observed_at AS source_observed_at,
  lat.observed_at + INTERVAL 5 MINUTES AS observed_at,
  lat.latitude AS source_latitude,
  lat.longitude AS source_longitude,
  lat.latitude_change_prediction,
  lon.longitude_change_prediction,
  lat.latitude + lat.latitude_change_prediction AS latitude_forecast,
  lat.longitude + lon.longitude_change_prediction AS longitude_forecast
FROM latitude_predictions AS lat
INNER JOIN longitude_predictions AS lon
  ON lat.vessel_id = lon.vessel_id
  AND lat.observed_at = lon.observed_at;
```

The target columns are deliberately excluded from `feature_cols`, so future outcomes are not used as input features. Saving the predictions avoids training the models again when you inspect the result.

**Inspect the predicted position**

```sql
SELECT *
FROM drdc.training.ai_ais_predictions
ORDER BY observed_at;
```

**Check:** expect **1 row**, with source time **00:20** and prediction time **00:25**. Both displacement predictions should be non-`NULL`; verify valid latitude/longitude ranges. The synthetic trend suggests northeast movement, but do not assume a particular model result. If the tiny training set is rejected or the output is incomplete, inspect the error with your instructor instead of fabricating a successful result.

This predicts **one five-minute step**, unlike the three future timestamps requested from `ai_forecast`. Longer horizons require separately labeled horizon targets or a carefully evaluated multi-step approach; changing the output timestamp alone does not change what this model predicts.

**Apply the same buffer logic**

Rerun the query from **Step 2c**, changing only its source:

```sql
FROM drdc.training.ai_ais_predictions
```

The saved predictions use the same `latitude_forecast`, `longitude_forecast`, and `observed_at` column names, so the existing buffer calculation works unchanged.

> `ai_predict_value` returns a numeric prediction, not prediction intervals. The 500-meter rectangle is still an illustrative fixed buffer, not a confidence region. Four training transitions from one vessel are insufficient to validate a useful model, and this constant-speed/course dataset cannot teach the effects of changing speed or direction.

Return to the **SQL-default notebook** for Step 3.

---

## Step 3 - Choose an LLM and prompt it with ai_query

Unlike task-specific functions such as `ai_translate`, **`ai_query` lets you choose the model serving endpoint and supply your own request**.

It can call a Databricks-hosted foundation model endpoint, an external-model endpoint registered in Databricks, or your own custom model serving endpoint in the same workspace. The endpoint must exist and you must have **CAN QUERY** permission. An endpoint name is not an arbitrary model name or an external URL.

### 3a. Select an LLM endpoint

**Practical tip: always check two things before choosing an endpoint.**

1. **Data residency:** confirm that the endpoint's processing location and any cross-region routing meet your organization's residency requirements. Review provider, subprocessor, and retention terms too; residency and retention are separate checks. Do not assume that an endpoint is compliant simply because it is available in your workspace. Ask your instructor or administrator to verify the deployment configuration.
2. **Model cost:** open **AI/ML** > **Playground** in the sidebar, then open the **model dropdown**. Inspect the model details and compare **DBUs per 1M tokens** for both **input** and **output**.

![AI/ML Playground in the sidebar with the model dropdown highlighted](./images/playground-model-selector.png)

The supplied screenshots show this comparison:

| Model | Input DBUs per 1M tokens | Output DBUs per 1M tokens |
|---|---|---|
| GPT OSS 20B | 1.0 | 4.286 |
| Claude Fable 5.1 | 142.85714 | 714.28571 |

**GPT OSS 20B is much cheaper in this example.** These are rates shown in the screenshots, not guaranteed future prices. Check the current dropdown before running a workload, and consider response quality as well as price.

![GPT OSS 20B model details showing input and output DBUs per 1M tokens](./images/gpt-oss-20b-cost.png)

![Claude Fable 5.1 model details showing provider retention terms and input and output DBUs per 1M tokens](./images/claude-fable-5-1-cost.png)

> The Claude Fable 5.1 screenshot also describes a provider-specific 30-day retention policy for trust and safety review. Check the current terms rather than inferring data residency or retention from a model's name. DBUs measure usage; monetary cost depends on your applicable DBU price and billing terms.

After checking residency and cost, select the endpoint:

1. Open **Serving** in the workspace sidebar and locate the instructor-approved LLM endpoint.
2. Copy its exact name and confirm that it is ready to serve requests.
3. Use `databricks-gpt-oss-20b` for the string-prompt examples below. Confirm that this endpoint is available and that you have `CAN QUERY` permission; if it is unavailable, ask your instructor for an approved compatible endpoint.

Run this simple request:

```sql
SELECT ai_query(
  'databricks-gpt-oss-20b',
  'Explain preventive maintenance for a ship cooling system in one plain-language sentence.'
) AS response;
```

**Check:** the endpoint returns a relevant explanation. No table is required. To compare models, repeat the same prompt with another approved compatible endpoint name.

> Endpoint choice controls which model receives the request. Confirm data-handling policies for that endpoint, especially for external models.

### 3b. One-shot prompting: provide one example

A **one-shot prompt** contains instructions plus **one example input and its desired output**. Here, guide the LLM to label fictional maintenance messages:

```sql
SELECT ai_query(
  'databricks-gpt-oss-20b',
  'Classify fictional maintenance messages.
Use exactly one label: URGENT, SOON, or ROUTINE.
URGENT means an immediate fault; SOON means work due today;
ROUTINE means scheduled work on a later date.
Return only the label.

Example:
Message: The cooling pump inspection is due this afternoon.
Label: SOON

Now classify:
Message: The ventilation filter check is due today.
Label:'
) AS one_shot_label;
```

**What to look for:** normally `SOON`, with no explanation. The example shows the expected input/output format; the instructions define all three labels.

### 3c. Few-shot prompting: provide several examples

A **few-shot prompt** provides several examples. Use the same endpoint, instructions, and final message so you can compare against the one-shot result:

```sql
SELECT ai_query(
  'databricks-gpt-oss-20b',
  'Classify fictional maintenance messages.
Use exactly one label: URGENT, SOON, or ROUTINE.
URGENT means an immediate fault; SOON means work due today;
ROUTINE means scheduled work on a later date.
Return only the label.

Example 1:
Message: The workshop cooling pump has stopped unexpectedly.
Label: URGENT

Example 2:
Message: The cooling pump inspection is due this afternoon.
Label: SOON

Example 3:
Message: The routine filter replacement is scheduled for next month.
Label: ROUTINE

Now classify:
Message: The ventilation filter check is due today.
Label:'
) AS few_shot_label;
```

**Check:** inspect both results for an allowed label and no extra text. Both may return `SOON`; few-shot prompting does not guarantee a different or better answer. Assess improvements using a larger set of human-reviewed examples, not a single successful query.

For a custom endpoint with the `prompt` input contract described at the end of this lab, place the entire one-shot or few-shot prompt inside `named_struct('prompt', ...)` instead of passing it directly as a string.

> One-shot and few-shot prompting are **in-context examples**, not model training or fine-tuning. `ai_query` sends the instructions and examples with each request. More examples add context, but also increase prompt length and potential cost. These labels are classroom outputs, not operational maintenance decisions.

---

## Troubleshooting

| Symptom | What to check |
|---|---|
| Function is unavailable or not supported | Ask your instructor to verify runtime, region, and workspace support. Do not replace a failed AI call with a hard-coded prediction. |
| `ai_forecast` is unavailable | Use a Pro or Serverless SQL warehouse and ask your instructor to verify AI Forecast V2 access. |
| `ai_predict_value` is unavailable | Ask your workspace admin to enable the Predictive AI Functions Beta preview and verify supported compute. |
| Serverless is unavailable | Ask your instructor for supported compute and access. |
| Catalog, schema, or table permission error | Verify permissions on `drdc.training` and the relevant tables. |
| Table already exists | Inspect the existing workshop table with your instructor before deciding whether to reuse or replace it. |
| `ai_query` reports an endpoint or permission error | Verify the exact endpoint name, its readiness, and your `CAN QUERY` permission. For custom or external endpoints, ask whether workspace policy permits querying them. |
| Custom endpoint input or output parsing fails | Match its input schema and expected return type; do not assume every custom endpoint accepts a plain prompt string. |
| LLM response contains an unexpected label or extra text | Review instructions and examples, inspect the full response, and validate outputs before using them downstream. |
| Predictions differ from the examples | Review the source text and labels; model outputs can vary and require evaluation. |

---

## Wrap-up

You can now:

- Classify, translate, and compare text with task-specific AI Functions
- Forecast synthetic AIS coordinates with `ai_forecast` and distinguish a fixed buffer from prediction uncertainty
- Predict five-minute AIS displacement with `ai_predict_value` using labeled examples and current-state features
- Choose an LLM endpoint, including a custom endpoint, with `ai_query`
- Provide one-shot and few-shot prompts without changing or training the underlying model

Keep the workshop tables unless your instructor asks you to remove them.

## Reference

- [ai_classify documentation](https://learn.microsoft.com/en-us/azure/databricks/sql/language-manual/functions/ai_classify)
- [ai_translate documentation](https://learn.microsoft.com/en-us/azure/databricks/sql/language-manual/functions/ai_translate)
- [ai_similarity documentation](https://learn.microsoft.com/en-us/azure/databricks/sql/language-manual/functions/ai_similarity)
- [ai_forecast documentation](https://learn.microsoft.com/en-us/azure/databricks/sql/language-manual/functions/ai_forecast)
- [ai_predict_value documentation](https://learn.microsoft.com/en-us/azure/databricks/sql/language-manual/functions/ai_predict_value)
- [ai_query documentation](https://learn.microsoft.com/en-us/azure/databricks/sql/language-manual/functions/ai_query)
- [Regional feature availability](https://learn.microsoft.com/en-us/azure/databricks/resources/feature-region-support)

---

## Call your own custom endpoint

A custom endpoint may require structured inputs rather than a plain string. Match its documented input and output schema; simply changing the endpoint name is not sufficient if the schemas differ.

For example, **if your instructor's custom LLM endpoint accepts an input field named `prompt` and returns a SQL `STRING`**, use:

```sql
SELECT ai_query(
  '<custom-llm-endpoint>',
  named_struct(
    'prompt',
    'Explain preventive maintenance for a ship cooling system in one plain-language sentence.'
  ),
  returnType => 'STRING'
) AS response;
```

Replace `<custom-llm-endpoint>` with the actual custom endpoint name. The `prompt` field and `STRING` return type are an example contract, not a universal custom-endpoint schema. If your endpoint expects different fields or returns a structure or array, adapt the request and `returnType` with your instructor. Where a supported model schema is available, `ai_query` can infer the return type.

**Check:** the response comes from your custom endpoint without an input-schema or output-parsing error.
