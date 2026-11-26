# DRDC Databricks Training

Hands-on Databricks workshop guides covering Unity Catalog, Delta tables, exploratory data analysis, AI Functions, and Spark-native MLflow.

## Labs

| Lab | Topic | Estimated time |
|---|---|---|
| [Lab 1](./01_databricks_fundemental.md) | Databricks fundamentals: catalog, schema, and volume setup | 25 minutes |
| [Lab 2](./02_deltatable.md) | Delta tables: versions, time travel, and restore | 30 minutes |
| [Lab 4](./04_eda_genie.md) | Exploratory data analysis with Genie Code | 30 minutes |
| [Lab 5](./05_ai_functions.md) | Databricks AI Functions | 35 minutes |
| [Lab 6](./06_mlflow.md) | Spark ML training, MLflow tracking, Unity Catalog registration, and aliases | 50 minutes |

Lab numbering follows the workshop sequence; Lab 3 is not included in this repository.

## Getting started

1. Start with Lab 1 to create the shared workshop resources: catalog `drdc`, schema `training`, and volume `raw_files`.
2. Follow each guide's compute, permission, and feature prerequisites.
3. Copy code cells into Databricks notebooks or the SQL Editor as directed. These Markdown guides are not executable notebooks.

Lab 6 uses native Spark DataFrames and Spark ML pipelines. Spark ML model logging and loading on shared or serverless compute use the Unity Catalog staging folder `/Volumes/drdc/training/raw_files/mlflow_tmp`; follow the guide's environment setup before training.

## Notes

- Maintenance and AIS examples use synthetic data and are for training only, not operational decisions.
- AI Functions and supported compute depend on workspace configuration; some examples require an administrator-enabled preview.
- Screenshots illustrate the workshop UI. Product interfaces, available models, and pricing can change.
- Code examples require execution and verification in your Databricks workspace.
