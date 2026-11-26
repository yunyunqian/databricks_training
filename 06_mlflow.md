# Lab 6 - Track, compare, and register models with MLflow

**Section:** Part 6 - MLflow  
**Time:** ~50 minutes  
**Level:** Beginner

## What you will do

Train two Spark ML pipelines on reproducible synthetic maintenance data, record their results with MLflow, compare runs, and load a saved pipeline for inference. Then register the models in Unity Catalog, inspect versions, and manage aliases. Data generation, splitting, evaluation, and prediction checks use native Spark DataFrames.

| Step | Task | What you learn |
|---|---|---|
| 1 | Prepare a notebook and experiment | Organize MLflow runs |
| 2 | Generate and split sample data | Create a reproducible train/test setup |
| 3 | Train and log two models | Track parameters, metrics, data, and model artifacts |
| 4 | Compare runs | Identify the better model on the same test split |
| 5 | Reload a logged model | Reuse the saved model and verify predictions |
| 6 | Register the models in Unity Catalog | Give saved models governed names and versions |
| 7 | Inspect model versions | Compare versions and their source runs |
| 8 | Assign aliases and load by alias | Select a model without hard-coding its version |

> **Why this matters:** a notebook shows what you are doing now. MLflow preserves the parameters, metrics, and artifacts for each run so you can compare experiments and revisit a specific result.

This lab focuses on **classic machine-learning experiment tracking and model registration**. MLflow also supports GenAI tracing and evaluation, but those are outside this lab.

---

## Before you start

You need:

- Access to the workshop Databricks workspace
- Serverless notebook compute using **environment version 4**, which supports `pyspark.ml` and `mlflow.spark`, or an instructor-provided compatible cluster
- **MLflow 3** and PySpark in the notebook environment; this lab does not directly use pandas, NumPy, or scikit-learn
- The `drdc.training` schema with `USE CATALOG`, `USE SCHEMA`, and `CREATE TABLE` permissions; `SELECT` if using an instructor-created data table
- The `drdc.training.raw_files` volume from Lab 1, with `READ VOLUME` and `WRITE VOLUME` permissions for temporary Spark model staging
- Permission to create an MLflow experiment in your workspace user folder, or access to an experiment your instructor provides
- For Steps 6-8: `CREATE MODEL` on `drdc.training`; ownership of the registered model to manage its aliases; and `EXECUTE` on the model to load it, together with `USE CATALOG` and `USE SCHEMA`

The lab creates `drdc.training.mlflow_maintenance_data` to preserve the dataset and its train/test assignments as a Delta snapshot, plus a participant-specific registered model. No serving endpoint is created. Ask your instructor to confirm the notebook environment and permissions before starting; do not upgrade a shared environment without approval.

All data is synthetic. Do not use this teaching model for operational cost estimates or maintenance decisions.

---

## Step 1 - Prepare a notebook and experiment

1. Create a notebook named `Lab 6 - MLflow`.
2. Set its default language to **Python**.
3. Select **Serverless** and choose a base environment using **environment version 4** in the notebook's **Environment** panel, or attach the compatible cluster your instructor provides.
4. Activate compute if prompted, and wait until it is ready.
5. Run the following imports in a Python cell:

```python
# Load Spark-native feature engineering, training, evaluation, and tracking APIs.
import mlflow
import mlflow.spark

from mlflow.models import infer_signature
from pyspark.ml import Pipeline
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import SQLTransformer, VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.sql import functions as F
from pyspark.sql.window import Window

print("MLflow:", mlflow.__version__)
print("Spark:", spark.version)
```

**Check:** imports succeed and MLflow is **3.x**. If packages are missing or the environment uses an older MLflow version, ask your instructor to configure a supported environment.

In a separate cell, create or select your experiment:

```python
# Store runs in the workspace experiment rather than a local tracking directory.
mlflow.set_tracking_uri("databricks")

# Use your own workspace folder to keep your runs separate from other participants.
user_name = spark.sql("SELECT current_user() AS user_name").first()["user_name"]
experiment_path = f"/Users/{user_name}/Lab 6 - MLflow"
experiment = mlflow.set_experiment(experiment_path)

# Disable automatic logging so the explicit logging calls below are easy to follow.
mlflow.autolog(disable=True)

print("Experiment path:", experiment_path)
print("Experiment ID:", experiment.experiment_id)
```

If your workspace uses a different user-folder layout or you lack creation permission, replace `experiment_path` with the existing experiment path your instructor supplies.

**Check:** after running the experiment setup cell, open **AI/ML** > **Experiments** in the left sidebar. You should see **Lab 6 - MLflow** at the experiment path printed above. Open it to confirm the experiment exists; it will contain runs after you complete Step 3.

![AI/ML Experiments page showing the Lab 6 - MLflow experiment in the list](./images/mlflow-experiments-list.png)

We disable autologging to make the explicit logging calls visible in this lab. This setting applies to the current notebook process.

### Configure temporary model storage

Spark model saving, logging, and loading on Databricks shared or serverless compute require a writable **Unity Catalog volume path**. The default temporary directory is not sufficient.

Run this setup cell before Step 3:

```python
import os

# Use a dedicated subfolder in the existing workshop volume for model staging.
MLFLOW_TMP_DIR = "/Volumes/drdc/training/raw_files/mlflow_tmp"
assert dbutils.fs.mkdirs(MLFLOW_TMP_DIR), "Could not create MLflow staging folder."

# Internal model loads also need this path during dependency inference and validation.
os.environ["MLFLOW_DFS_TMP"] = MLFLOW_TMP_DIR

print("MLflow Spark staging path:", MLFLOW_TMP_DIR)
```

The `dfs_tmpdir` arguments below use this path for explicit logging and loading calls. **`MLFLOW_DFS_TMP` also supplies it to MLflow's internal Spark model loads**, including dependency inference and serving input-example validation. Set it before running Step 3; passing `dfs_tmpdir` only to the outer call does not configure those internal operations.

This folder is temporary staging storage, not the final experiment artifact location. Do not delete the volume or other workshop files.

If the volume is missing or you cannot create the folder, ask your instructor to verify the volume and your permissions. Do not substitute a local path or DBFS root.

### Key concepts

| Concept | Meaning |
|---|---|
| Experiment | A workspace container for related runs |
| Run | One execution of a training or evaluation workflow |
| Parameter | A configuration value, such as a random seed |
| Metric | A numeric result, such as test RMSE |
| Artifact | A saved file, such as a dataset snapshot or model |
| Model signature | The expected input and output schema |
| Spark ML pipeline | A sequence of feature transformations and a model, saved together for inference |

---

## Step 2 - Generate and split sample data

This dataset represents fictional maintenance-cost observations. We generate **160 rows** with three numeric features and a known linear relationship plus noise.

```python
# Generate the small dataset with Spark expressions, not local Python arrays.
DATA_SEED = 42
SPLIT_SEED = 17
TOTAL_ROWS = 160
TRAIN_ROWS = 128
DATA_TABLE = "drdc.training.mlflow_maintenance_data"

generated_df = (
    spark.range(TOTAL_ROWS)
    .withColumnRenamed("id", "event_id")
    .withColumn("duration_hours", 1.0 + 11.0 * F.rand(DATA_SEED))
    .withColumn("equipment_age_years", 1.0 + 19.0 * F.rand(DATA_SEED + 1))
    .withColumn(
        "parts_count",
        F.floor(1.0 + 9.0 * F.rand(DATA_SEED + 2)).cast("double"),
    )
    .withColumn(
        "cost_usd",
        F.lit(150.0)
        + 120.0 * F.col("duration_hours")
        + 25.0 * F.col("equipment_age_years")
        + 80.0 * F.col("parts_count")
        + 25.0 * F.randn(DATA_SEED + 3),
    )
)

# Rank stable IDs by a seeded hash to assign exactly 128 train and 32 test rows.
split_order = Window.orderBy(
    F.xxhash64("event_id", F.lit(SPLIT_SEED)),
    "event_id",
)
generated_df = (
    generated_df
    .withColumn("split_rank", F.row_number().over(split_order))
    .withColumn(
        "split",
        F.when(F.col("split_rank") <= TRAIN_ROWS, F.lit("train"))
        .otherwise(F.lit("test")),
    )
    .drop("split_rank")
)

# Persist the generated values and split labels before fitting either model.
generated_df.write.format("delta").mode("error").saveAsTable(DATA_TABLE)
data_version = spark.sql(f"DESCRIBE HISTORY {DATA_TABLE}").first()["version"]
data_df = (
    spark.read.option("versionAsOf", data_version).table(DATA_TABLE)
)

# The label, event ID, and split assignment are not model features.
feature_columns = ["duration_hours", "equipment_age_years", "parts_count"]
train_df = data_df.filter(F.col("split") == "train")
test_df = data_df.filter(F.col("split") == "test")
train_rows = train_df.count()
test_rows = test_df.count()

assert train_rows == 128 and test_rows == 32, "Unexpected train/test row counts."
display(data_df.orderBy("event_id").limit(10))
print("Training rows:", train_rows)
print("Test rows:", test_rows)
print("Delta version:", data_version)
```

**Check:** **128 training rows** and **32 test rows**.

If the table already exists, `.mode("error")` prevents accidental replacement. Stop and inspect it with your instructor before deciding whether to reuse it.

The baseline and linear model use the **same persisted split and Delta version**. The hash-ranked split gives exact counts; Spark's `randomSplit` produces approximate proportions instead.

Seeded Spark random expressions can depend on partitioning and runtime. The saved Delta snapshot, not the seeds alone, preserves the exact input data.

> The global ranking window is appropriate only for this tiny sample; it is not a scalable splitting pattern for large tables. Real time-ordered or repeated-vessel data may need time-based or grouped splits to avoid leakage.

---

## Step 3 - Train and log two models

Compare:

- **Mean baseline:** a Spark `SQLTransformer` that predicts the mean training cost.
- **Linear regression:** a Spark ML pipeline containing `VectorAssembler` and `LinearRegression`.

`VectorAssembler` combines the three numeric feature columns into the vector expected by Spark ML. Saving the entire pipeline preserves feature assembly together with the fitted model.

Run this cell once:

```python
# Configure staging for explicit calls and MLflow's internal Spark model loads.
MLFLOW_TMP_DIR = "/Volumes/drdc/training/raw_files/mlflow_tmp"
assert dbutils.fs.mkdirs(MLFLOW_TMP_DIR), "Could not create MLflow staging folder."
os.environ["MLFLOW_DFS_TMP"] = MLFLOW_TMP_DIR

# Compute the baseline only from training labels, never from the test set.
training_mean = train_df.agg(F.avg("cost_usd").alias("mean_cost")).first()["mean_cost"]

pipelines = {
    "mean_baseline": Pipeline(stages=[
        SQLTransformer(
            statement=(
                f"SELECT *, CAST({training_mean} AS DOUBLE) AS prediction "
                "FROM __THIS__"
            )
        ),
    ]),
    "linear_regression": Pipeline(stages=[
        VectorAssembler(inputCols=feature_columns, outputCol="features"),
        LinearRegression(
            featuresCol="features",
            labelCol="cost_usd",
            predictionCol="prediction",
            regParam=0.0,
            maxIter=100,
        ),
    ]),
}

evaluator = RegressionEvaluator(labelCol="cost_usd", predictionCol="prediction")
run_results = []
fitted_models = {}

for model_name, pipeline in pipelines.items():
    # Each context creates a separate run and closes it after logging completes.
    with mlflow.start_run(
        experiment_id=experiment.experiment_id,
        run_name=model_name,
    ) as run:
        # Fit and transform native Spark DataFrames; no pandas conversion is needed.
        fitted_model = pipeline.fit(train_df)
        predictions_df = fitted_model.transform(test_df)

        # Spark computes the test metrics; both are in dollars.
        rmse = evaluator.evaluate(predictions_df, {evaluator.metricName: "rmse"})
        mae = evaluator.evaluate(predictions_df, {evaluator.metricName: "mae"})

        # Parameters record configuration; metrics record measured performance.
        mlflow.log_params({
            "model_type": model_name,
            "data_seed": DATA_SEED,
            "split_seed": SPLIT_SEED,
            "training_rows": train_rows,
            "test_rows": test_rows,
            "data_table": DATA_TABLE,
            "data_version": data_version,
        })
        mlflow.log_metrics({"test_rmse": rmse, "test_mae": mae})
        mlflow.set_tag("dataset_type", "synthetic")
        mlflow.log_dict(
            {
                f"{stage.uid}.{param.name}": value
                for stage in pipeline.getStages()
                for param, value in stage.extractParamMap().items()
            },
            "model_parameters.json",
        )
        # Reference the immutable snapshot containing both data and split labels.
        mlflow.log_dict(
            {
                "feature_columns": feature_columns,
                "target": "cost_usd",
                "data_table": DATA_TABLE,
                "data_version": data_version,
                "split_column": "split",
                "split_method": "seeded_hash_rank",
                "mlflow_version": mlflow.__version__,
                "spark_version": spark.version,
            },
            "data/training_metadata.json",
        )

        # Collect only three example rows for model metadata, not the training set.
        example_rows = train_df.orderBy("event_id").select(*feature_columns).limit(3).collect()
        input_example = {
            column: [row[column] for row in example_rows]
            for column in feature_columns
        }
        model_inputs = train_df.select(*feature_columns)

        # Log the entire pipeline using the Spark flavor and a Spark-inferred signature.
        model_info = mlflow.spark.log_model(
            spark_model=fitted_model,
            artifact_path="model",
            signature=infer_signature(
                model_inputs,
                fitted_model.transform(model_inputs).select("prediction"),
            ),
            input_example=input_example,
            dfs_tmpdir="/Volumes/drdc/training/raw_files/mlflow_tmp",
        )

        # Keep exact run IDs and model URIs instead of relying on the latest run.
        fitted_models[model_name] = fitted_model
        run_results.append({
            "model_type": model_name,
            "run_id": run.info.run_id,
            "model_uri": model_info.model_uri,
            "test_rmse": rmse,
            "test_mae": mae,
        })

# Display the small run summary as a Spark DataFrame, ranked by test RMSE.
results_df = spark.createDataFrame(run_results).orderBy("test_rmse")
display(results_df)
```

**Check:** two completed runs, each with metrics, parameters, a Delta data/version reference, and a logged Spark pipeline with an input example and signature.

> **The `model_uri` column is not a browser link.** Values such as `models:/...` or `runs:/...` identify a saved model for MLflow APIs. Use the URI with `mlflow.spark.load_model`, as shown in Step 5, rather than opening it in a browser. To inspect the model visually, open **AI/ML** > **Experiments** > **Lab 6 - MLflow**, select the run matching the displayed `run_id`, and open its logged model.

Rerunning this cell creates **two new runs**; it does not replace the previous runs. Use the displayed run IDs to identify this execution.

The data stays in Unity Catalog. MLflow records the source table and version rather than a local CSV. Reproducing that version requires its underlying Delta files to remain available; table history alone does not guarantee indefinite retention.

---

## Step 4 - Compare runs

1. Open **Experiments** in the workspace, or use the notebook's experiment link if available.
2. Open the experiment path printed in Step 1.
3. Select the two run IDs from Step 3 and use **Compare**.
4. Compare `test_rmse`, `test_mae`, and the logged configuration.
5. Open each run to inspect its pipeline parameters and data/version metadata.

### Open and inspect the logged model

1. Return to **AI/ML** > **Experiments** > **Lab 6 - MLflow**.
2. Open the **linear_regression** run whose **run ID** matches Step 3's output. Check the ID because reruns can have the same display name.
3. On the run detail page, open its logged **model** from the model outputs section, if shown. You can also locate it in the experiment's **Models** view and confirm the source run.
4. Open the model's **Artifacts** browser. If your UI shows the model directly in the run's **Artifacts** tree instead, expand the **model** folder there. These are UI views of the logged artifact, not the Unity Catalog model registry.
5. Select the files below to preview them, or download them if the UI does not offer a text preview.

| What to inspect | File or UI section | What to look for |
|---|---|---|
| Model signature | Model schema/signature section, or `signature` in `MLmodel` | Inputs: `duration_hours`, `equipment_age_years`, and `parts_count`; output: `prediction` |
| Input example | `input_example.json` | Three example rows containing only the three feature columns |
| Serving request example | `serving_input_example.json`, when present | The request representation generated from the input example |
| Python dependencies | `requirements.txt` | The package versions recorded for loading the model, including PySpark |
| Conda environment | `conda.yaml` | The environment definition and pip dependency entries |
| Python environment | `python_env.yaml`, when present | Python and build-tool version metadata |
| Model packaging | `MLmodel` and the Spark model directory | Spark flavor metadata and saved pipeline contents |

**Check:** the signature does not require `cost_usd`, `event_id`, or `split` as inputs. The full pipeline accepts the original numeric features and assembles its vector internally.

The environment files describe dependencies; opening them does not install packages or create an environment. Check for unresolved logging warnings before trusting the inferred requirements or serving input example.

**What to look for:**

- Lower RMSE and MAE mean smaller prediction errors; both are in **US dollars**.
- Linear regression should substantially outperform the mean baseline because the synthetic data was generated from a linear relationship.
- Both runs have identical data/split seeds and row counts.

The exact metric values can vary slightly with library versions. Investigate unexpected results rather than editing metrics to match an expected outcome.

> A lower error on this small synthetic test split does not establish production readiness. Repeatedly tuning against the same test set also weakens its role as an independent evaluation.

---

## Step 5 - Reload a logged model and verify predictions

### Why are we doing this?

In Step 3, the fitted pipeline lives in the notebook session as a Python object. That session will eventually end. Logging the model saves its learned coefficients and pipeline stages so you can retrieve it later without training again.

Step 5 is a **save/load round-trip check**: does the model retrieved from MLflow behave like the model we originally trained?

| What we verify | Why it matters |
|---|---|
| The exact model URI can be loaded | Confirms that the saved artifact is accessible, rather than just a successful-looking run entry |
| The full pipeline can transform raw feature columns | Confirms that feature assembly was saved with the regression model |
| Every test event has a prediction | Detects missing rows during the comparison |
| Reloaded predictions match the original predictions | Checks that saving and loading preserved model behavior |

This matters when another notebook, a scheduled batch job, or a teammate needs to reuse the model. They can load the same model URI and call `.transform()` on compatible Spark data instead of repeating training.

### How the check works

1. Select the model URI captured from this notebook's **linear_regression** run, not an arbitrary latest run.
2. Load the saved pipeline with `mlflow.spark.load_model`. This restores the fitted model; it does **not** call `.fit()` or train again.
3. Run both the original and loaded pipelines on the **same test rows**.
4. Join predictions by `event_id`, because Spark does not guarantee row order.
5. Assert complete row coverage and matching predictions, allowing only a tiny floating-point tolerance.

> **What this does not prove:** matching predictions do not prove that the model is accurate, safe, or ready for deployment. Accuracy was evaluated in Steps 3-4. This check verifies persistence and reuse in the current environment; testing a fresh environment or serving deployment is a separate task.

Load the model URI captured from the **linear regression run**, rather than assuming the most recent run is the correct one:

```python
# Retrieve the model logged by this notebook's linear regression run.
linear_result = next(
    result for result in run_results
    if result["model_type"] == "linear_regression"
)

# Reload the full Spark pipeline, including its VectorAssembler.
loaded_model = mlflow.spark.load_model(
    linear_result["model_uri"],
    dfs_tmpdir=MLFLOW_TMP_DIR,
)
reloaded_df = loaded_model.transform(test_df).select(
    "event_id",
    "cost_usd",
    F.col("prediction").alias("reloaded_prediction"),
)
original_df = fitted_models["linear_regression"].transform(test_df).select(
    "event_id",
    F.col("prediction").alias("original_prediction"),
)

# Compare by stable ID, not by Spark row order, which is not guaranteed.
comparison_df = original_df.join(reloaded_df, "event_id", "full")
invalid_or_different = (
    F.col("original_prediction").isNull()
    | F.col("reloaded_prediction").isNull()
    | F.isnan("original_prediction")
    | F.isnan("reloaded_prediction")
    | (
        F.abs(F.col("original_prediction") - F.col("reloaded_prediction"))
        > (F.lit(1e-8) + 1e-10 * F.abs(F.col("original_prediction")))
    )
)

# Verify complete row coverage and fail explicitly if predictions differ.
assert comparison_df.count() == test_rows, "Prediction row count changed."
assert comparison_df.filter(invalid_or_different).count() == 0, "Predictions differ."

print("Reloaded model predictions match the original model.")
display(reloaded_df.orderBy("event_id").limit(10))
```

**Check:** the assertion passes and you see actual versus predicted costs. This verifies that the logged model can be retrieved and reproduces the original predictions in this environment.

Only load models and artifacts from trusted sources.

Logging a model is **not** the same as registering it in Unity Catalog or deploying it to a serving endpoint. The following steps add registration and aliases; serving deployment remains outside this lab.

---

## Step 6 - Register the models in Unity Catalog

### Why register a model?

The logged model URI identifies an experiment artifact. A **registered model** adds a governed, three-level name such as `catalog.schema.model`, with numbered versions, permissions, descriptions, tags, and aliases.

The registry can reference the models you already logged; registration does not retrain them. Unity Catalog requires a model signature, which Step 3 supplied.

### Experiments versus registered model versions

You may see the same trained model in both **AI/ML > Experiments** and the **Unity Catalog model registry**, but these views serve different purposes.

**Experiments answer: "How was this model trained?"** Use the experiment and its runs to inspect training parameters, evaluation metrics such as RMSE and MAE, and logged model artifacts. These artifacts include the fitted pipeline, signature, input example, and environment files. Run IDs and logged model IDs identify the training runs and models.

A **logged model is not automatically a numbered Unity Catalog model version**. Two runs can contain two different models without creating registry versions 1 and 2.

**The registry answers: "Which model should we use?"** Registration organizes logged models under a governed name such as `drdc.training.maintenance_cost_<participant_id>`. It adds numbered versions, model-level permissions, and aliases such as **Candidate** and **Champion**, giving other notebooks or applications a consistent way to find the selected model.

| | Experiments / logged models | Registered model versions |
|---|---|---|
| Main purpose | Track and compare training results | Organize, govern, and select models for use |
| Identity | Run ID or logged model ID | Registered model name plus version number |
| Typical question | What settings produced this result? | Which selected version should this notebook load? |
| How to load | Use an exact logged model URI | Use an exact registered version or an alias |
| Where this lab uses it | Steps 3-5: tracking and reloading | Steps 6-8: registration and aliases |

For example, Step 5 loads the linear-regression model directly from its logged model URI, **without registration**. After registering it, you can load it using a version URI such as `models:/drdc.training.maintenance_cost_<participant_id>/2`, or an alias URI such as `models:/drdc.training.maintenance_cost_<participant_id>@Champion`. Version 2 is only an example; use the actual version returned by registration.

Registration does **not** train the model again. It creates a registry entry for an already-logged model and retains a connection to its source run. An experiment page may display links to registered versions, but those versions exist because registration was performed, not merely because the model was logged. Registration and alias assignment also do not automatically approve or deploy a model.

**Think of Experiments as the training journal, and the registry as the governed model catalog.**

### What is a model version?

A **model version** identifies a particular model artifact registered under one model name. For this lab, the artifact is a fitted Spark ML pipeline. Versions under that name can use different algorithms, learned parameters, features, or training data while solving the same task: predicting maintenance cost.

Model versions are similar to Delta table versions because both identify a specific version, but they track different things:

| | Delta table version | Registered model version |
|---|---|---|
| What it represents | A snapshot of the table at a committed change | A particular registered model artifact |
| When a new version is created | A table-changing transaction, such as an insert, update, or overwrite | A model is registered under the registered model name |
| What can differ | Rows, values, schema, or table metadata | Algorithm, learned parameters, features, training data, or packaging |
| Numbering | Starts at **0** | Starts at **1** |
| Meaning of a higher number | A later table transaction, not better data | A later registration, not a better model |

On the first execution against a new model name, this lab normally registers the **mean baseline as model version 1** and **linear regression as model version 2**. These are alternative implementations of the same prediction task, not incremental edits to one fitted model.

Later, you could retrain linear regression with more data or different settings and register it as another version. Registering the **exact same logged model again also creates a new version**, so a new number does not guarantee that the model changed.

The data and model version numbers are independent. For example, both model versions 1 and 2 can be trained from **Delta table version 0**. That is why we record the training table name and its exact Delta version alongside each model: **model version 2 does not mean it used Delta table version 2**.

Use an exact model version when you need a fixed reference, or an alias such as **Champion** when you want a movable pointer to the selected version. Step 8 demonstrates both. Neither a version number nor an alias proves model quality; compare evaluation results before choosing a model.

Run this cell after Steps 3-5 succeed:

```python
import hashlib
from mlflow import MlflowClient

# Keep experiment tracking in Databricks, but use Unity Catalog for the registry.
mlflow.set_registry_uri("databricks-uc")
client = MlflowClient()

# Use a stable participant-specific name to avoid changing another user's aliases.
participant_id = hashlib.sha256(user_name.encode("utf-8")).hexdigest()[:12]
registered_model_name = f"drdc.training.maintenance_cost_{participant_id}"
registered_versions = {}

for result in run_results:
    # Register each already-logged pipeline; wait for its version to become ready.
    version = mlflow.register_model(
        model_uri=result["model_uri"],
        name=registered_model_name,
        await_registration_for=300,
    )
    assert version.status == "READY", f"Model version {version.version} is not ready."
    registered_versions[result["model_type"]] = version.version

    # Attach human-readable context and evaluation values to the registry version.
    client.update_model_version(
        name=registered_model_name,
        version=version.version,
        description=(
            f"{result['model_type']} pipeline from run {result['run_id']}. "
            f"Synthetic data: {DATA_TABLE}, Delta version {data_version}. "
            "For workshop use only."
        ),
    )
    client.set_model_version_tag(
        registered_model_name, version.version, "test_rmse", str(result["test_rmse"])
    )
    client.set_model_version_tag(
        registered_model_name, version.version, "test_mae", str(result["test_mae"])
    )

print("Registered model:", registered_model_name)
print("Registered versions:", registered_versions)
```

**Check:** both pipelines have a **READY** version under the printed model name. The model creator owns the new registered model. Your instructor can grant access to other participants as needed.

On the first execution against a new model name, the baseline and linear regression normally become versions **1** and **2**. Rerunning registration creates additional versions, so always use the numbers returned by the API rather than assuming fixed numbers.

> `mlflow.set_tracking_uri("databricks")` controls experiment tracking. `mlflow.set_registry_uri("databricks-uc")` controls model registration and lookup. They select different services and can be configured together.

---

## Step 7 - Inspect and compare registered versions

1. Open **Catalog** in the sidebar.
2. Expand **drdc** > **training** > **Models** and open the model name printed in Step 6. Use search or refresh if needed.
3. Open its version list and select the version recorded for **linear_regression**.
4. Inspect the description, signature, tags, and available source-run or model-artifact links.
5. Compare it with the version recorded for **mean_baseline**. Use the `test_rmse` and `test_mae` tags and the source experiment results to confirm the difference.

You can also inspect the versions from the notebook:

```python
# Query the two versions registered by this notebook execution.
version_rows = []
for model_type, version_number in registered_versions.items():
    version = client.get_model_version(registered_model_name, version_number)
    version_rows.append({
        "model_type": model_type,
        "version": version.version,
        "status": version.status,
        "test_rmse": float(version.tags["test_rmse"]),
        "test_mae": float(version.tags["test_mae"]),
    })

display(spark.createDataFrame(version_rows).orderBy("test_rmse"))
```

**Check:** the linear-regression version should have a lower test error on this synthetic dataset. A larger version number means it was registered later, **not that it is better**.

### Logged model versus registered version

| Object | Purpose |
|---|---|
| Experiment run | Records training configuration and measured results |
| Logged model | Stores the fitted pipeline and its artifacts |
| Registered model | Provides a governed name for related model versions |
| Model version | Refers to a particular registered model artifact |
| Alias | A mutable name pointing to a model version |

---

## Step 8 - Manage aliases and load the selected version

### Why are aliases important?

An **alias** is a readable, movable name pointing to a registered model version. A version number identifies a particular artifact; an alias describes the role that version currently plays.

Without an alias, an inference notebook might hard-code version 2. When version 3 is selected, every consumer using that hard-coded reference must be updated. With an alias, consumers can keep using `models:/<registered_model_name>@Champion`; you change the alias centrally to point to the reviewed version.

Aliases help with:

- **Stable references:** inference code can use the same model URI as the selected version changes.
- **Clear roles:** names communicate which model is selected for use and which is being evaluated.
- **Controlled promotion:** move the alias after evaluation and approval, without retraining or copying the model.
- **Rollback:** point the alias back to a previously approved version if the replacement causes problems.

An alias is resolved when a model is loaded. Moving it affects **future loads**, not models already loaded in memory, and does not automatically update a serving endpoint. For exact reproducibility, record the resolved version or use a version-pinned URI instead of relying only on an alias.

### What do Champion, Challenger, and Candidate mean?

These are **team-defined naming conventions**, not built-in quality guarantees or automatic deployment states.

| Name | Typical meaning |
|---|---|
| **Champion** | The currently selected model for inference; in production, this is normally the model approved for use |
| **Challenger** | An alternative model being evaluated against the current Champion to determine whether it should replace it |
| **Candidate** | A model under consideration or review; it can act as a Challenger when compared against an existing Champion |

For example, a team might have **Champion pointing to version 2** and **Challenger pointing to version 3**. They compare the models on consistent evaluation data and relevant requirements, such as accuracy, reliability, and inference cost. If version 3 passes the required checks and approvals, they move Champion to version 3. A higher version number alone is not a reason to promote it.

In this lab, we use **Candidate**, not a separate Challenger alias, for the linear-regression version under review. After reviewing its metrics and verifying reloading, we assign **Champion** to that same version. This illustrates alias assignment; it is not a production champion/challenger trial, live traffic split, or automatic approval workflow.

### 8a. Assign a Candidate alias

After reviewing the version results, point **Candidate** at the linear-regression version:

```python
# Assign a readable alias to the version selected for review.
linear_version = registered_versions["linear_regression"]
client.set_registered_model_alias(
    registered_model_name,
    "Candidate",
    linear_version,
)

candidate = client.get_model_version_by_alias(registered_model_name, "Candidate")
assert candidate.version == linear_version, "Candidate points to an unexpected version."
print("Candidate version:", candidate.version)
```

**Check:** the model's aliases in Catalog Explorer show **Candidate** pointing to the selected version.

### 8b. Promote the reviewed version to Champion

For this classroom exercise, use **Champion** to mean the version chosen for inference. After checking the metrics and completing Step 5's reload verification, assign it:

```python
# This changes registry metadata only; it does not retrain or deploy the model.
client.set_registered_model_alias(
    registered_model_name,
    "Champion",
    linear_version,
)

champion = client.get_model_version_by_alias(registered_model_name, "Champion")
assert champion.version == linear_version, "Champion points to an unexpected version."
print("Champion version:", champion.version)
```

Candidate and Champion can point to the same version. Aliases do not copy model artifacts, and their names do not create automatic approval workflows.

> Only manage aliases on your own workshop model. Reassigning an existing alias changes what future loads resolve to. It does not change an already-loaded model or automatically update a serving endpoint. Production promotion should follow your organization's evaluation and approval process.

### 8c. Load by alias and run Spark inference

```python
# Resolve the selected registry alias instead of hard-coding a version number.
champion_uri = f"models:/{registered_model_name}@Champion"
champion_model = mlflow.spark.load_model(
    champion_uri,
    dfs_tmpdir=MLFLOW_TMP_DIR,
)

# Use the same versioned test data as before; no new training occurs.
champion_predictions = champion_model.transform(test_df)
assert champion_predictions.count() == test_rows, "Inference row count changed."
champion_rmse = evaluator.evaluate(
    champion_predictions,
    {evaluator.metricName: "rmse"},
)
expected_rmse = linear_result["test_rmse"]
assert (
    abs(champion_rmse - expected_rmse) <= 1e-8 + 1e-10 * abs(expected_rmse)
), "Champion evaluation differs from the selected linear model."

print("Registry alias URI:", champion_uri)
print("Champion test RMSE:", champion_rmse)
display(
    champion_predictions.select("event_id", "cost_usd", "prediction")
    .orderBy("event_id")
    .limit(10)
)
```

**Check:** the model loads through Unity Catalog, predicts all **32 test rows**, and reproduces the selected model's test RMSE.

To reproduce a specific result independently of future alias changes, use a version-pinned URI:

```python
# Pin a numbered version when exact reproducibility is more important than alias updates.
pinned_uri = f"models:/{registered_model_name}/{linear_version}"
print("Version-pinned URI:", pinned_uri)
```

Like the earlier logged `model_uri`, these `models:/...` references are API identifiers, not browser URLs.

To change an alias later, call `set_registered_model_alias` with another reviewed version number. The same mechanism can restore a previous approved version. Do not promote the baseline merely because it has a different version number.

---

## Troubleshooting

| Symptom | What to check |
|---|---|
| Import failure or incompatible MLflow version | Ask your instructor to configure the notebook's supported dependencies. |
| Spark ML or Spark model logging is unsupported | Verify serverless environment version 4, or use an instructor-provided compatible cluster. |
| UC volume path must be provided to save, log, or load SparkML models | Run the Step 1 staging-folder setup and pass `dfs_tmpdir=MLFLOW_TMP_DIR` to both `mlflow.spark.log_model` and `mlflow.spark.load_model`. Verify `READ VOLUME` and `WRITE VOLUME` permissions. |
| Dependency inference or input-example validation warns about a missing UC volume path despite `dfs_tmpdir` | Set `os.environ["MLFLOW_DFS_TMP"]` to the same writable volume folder before logging, then rerun Step 3. Confirm both warnings disappear and the reload check in Step 5 passes; do not suppress warnings or remove validation to hide the failure. |
| Data table already exists or cannot be created | Verify the workshop schema permissions and inspect the existing table with your instructor; do not silently overwrite it. |
| Experiment path or permission error | Use an accessible workspace experiment path supplied by your instructor. |
| A run is already active | Finish or explicitly end your own active run before executing Step 3; do not discard a run without checking its work. |
| Model logging or loading fails | Inspect the error, tracking permissions, and model URI. Do not ignore a failed artifact upload. |
| Reloaded predictions differ | Verify the run/model URI, feature columns, Delta version, split labels, and runtime versions. |
| More than two runs appear | Rerunning training creates new runs; compare the IDs captured in the current `run_results`. |
| Model registration or alias permission error | Verify `CREATE MODEL`, parent catalog/schema access, and model ownership. For an existing model, new versions require ownership or `CREATE MODEL VERSION`; alias management requires ownership. |
| Registered model cannot be loaded | Verify `mlflow.set_registry_uri("databricks-uc")`, the name/version or alias, `EXECUTE` permission, and the UC staging path. |
| Registration rejects a missing signature | Confirm that the model logged in Step 3 contains its input/output signature before registering it. |
| Champion predictions differ | Inspect the alias target and confirm that it still points to this execution's reviewed linear-regression version. |

---

## Wrap-up

You can now:

- Organize training executions in an MLflow experiment
- Generate, split, and evaluate data using native Spark DataFrames
- Log parameters, evaluation metrics, Delta version metadata, and Spark ML pipelines
- Compare a baseline with another model on the same split
- Reload a specific logged model and verify its predictions
- Register logged Spark pipelines as Unity Catalog model versions
- Inspect versions and use Candidate and Champion aliases for model selection

Keep your notebook, experiment runs, data table, and participant-specific registered model unless your instructor asks you to remove them. Registration and alias assignment are not serving deployment.

## Reference

- [MLflow on Azure Databricks](https://learn.microsoft.com/en-us/azure/databricks/mlflow/)
- [MLflow Spark API](https://mlflow.org/docs/latest/api_reference/python_api/mlflow.spark.html)
- [Spark ML support in serverless environment version 4](https://learn.microsoft.com/en-us/azure/databricks/release-notes/serverless/environment-version/four)
- [Manage model lifecycle in Unity Catalog](https://learn.microsoft.com/en-us/azure/databricks/machine-learning/manage-model-lifecycle/)
