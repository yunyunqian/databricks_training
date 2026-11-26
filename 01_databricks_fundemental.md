# Lab 1 - Databricks fundamentals

**Section:** Part 1 - Getting started with Databricks  
**Time:** ~25 minutes  
**Level:** Beginner - no prior Databricks experience needed

## What you will do

In this lab you explore the Databricks workspace, set up a catalog and schema, and create a volume for files. You will learn how Unity Catalog organizes tables and files, preparing you for [Lab 2 - Delta tables](./02_deltatable.md).

| Step | Task | What you learn |
|---|---|---|
| 1 | Explore the workspace | Where notebooks, data, and compute live |
| 2 | Set up your catalog and schema context | How Unity Catalog organizes data |
| 3 | Create a volume | Where governed files live |
| 4 | Explore tables and volumes | The difference between structured data and files |

> **Why this matters for data scientists:** notebooks let you combine explanations, SQL, and Python in one place. Spark provides distributed data processing, while Unity Catalog governs access to the data you use.

---

## Before you start

You need:

- Access to the workshop Databricks workspace with Unity Catalog enabled
- Access to serverless notebook compute, or a cluster your instructor has shared
- `USE CATALOG` on the workshop catalog
- If you will create a catalog: `CREATE CATALOG` on the Unity Catalog metastore
- `USE SCHEMA` on the `training` schema, or `CREATE SCHEMA` on the catalog if you will create it
- `CREATE VOLUME` on `drdc.training` to create the volume, and `READ VOLUME` / `WRITE VOLUME` on the volume to browse and upload files in Lab 2 (the volume creator has these privileges as its owner)

Throughout this lab, use `drdc` as the workshop catalog and `training` as the schema.

| Object | Name | Meaning |
|---|---|---|
| Catalog | `drdc` | The workshop catalog used throughout this lab |
| Schema | `training` | The workshop schema used throughout this lab |

Use the same catalog and schema in Lab 2.

---

## Step 1 - Explore the workspace

Sign in to the workshop workspace and locate these areas in the sidebar. Labels may vary slightly by workspace configuration.

| Area | What it is for |
|---|---|
| **Workspace** | Organizing notebooks and other workspace assets |
| **Catalog** | Browsing governed catalogs, schemas, tables, views, and volumes |
| **Compute** | Managing or viewing compute resources, where available |
| **SQL** | Working with SQL queries and SQL warehouses, where enabled |

Three concepts to keep separate:

- **Workspace:** the environment where you collaborate and develop.
- **Compute:** the resources that execute your code. Serverless manages the infrastructure for you; a classic cluster is another way to run notebooks.
- **Storage and governance:** data lives in storage, and Unity Catalog organizes and controls access to registered data assets.

> A notebook is not a compute engine or a permanent data store. It contains cells that send work to compute.

---

## Step 2 - Set up your catalog and schema context

Unity Catalog uses a three-level namespace for tables and views:

```text
catalog.schema.table
```

For example, `drdc.training.products` identifies the `products` table in the `training` schema of the `drdc` catalog.

### 2a. Create a catalog

If the `drdc` workshop catalog already exists, use it and skip this subsection. Otherwise, confirm with your instructor before creating it.

1. Open **Catalog** in the sidebar.
2. Open **Create** and select **Create a catalog**, as shown below.
3. Enter `drdc` as the catalog name.
4. Keep **Type** set to **Standard**. If **Use default storage** is available and your instructor confirms it is appropriate, leave it selected, as shown below. Otherwise, use the managed storage location supplied by your instructor. Do not select an arbitrary storage path.
5. Click **Create**.

![Databricks Create menu with Create a catalog highlighted](./images/create-catalog.png)

![Create a new catalog dialog with Catalog name and Create highlighted, Standard type, and Use default storage selected](./images/create-catalog-dialog.png)

> The screenshot uses `drdc`, the catalog name for this lab.

Alternatively, if your metastore has a managed storage location configured, run:

```sql
CREATE CATALOG IF NOT EXISTS drdc;
```

**Check:** the catalog appears in Catalog Explorer. If creation fails because of permissions or missing managed storage, ask your instructor to configure the required access or storage location.

### 2b. Configure the catalog

After creating `drdc` through the UI, the **Catalog created!** dialog appears. Click **Configure catalog** to review additional permissions, workspace bindings, and metadata before continuing.

![Catalog created confirmation with View catalog and Configure catalog buttons](./images/configure-catalog.png)

1. Review the catalog's permissions with your instructor. Grant access only to the intended workshop users or groups.
2. Review workspace bindings and confirm that the workshop workspace can access the catalog.
3. Add a description identifying `drdc` as the workshop catalog, if requested by your instructor.
4. Save any changes before creating your schema.

If `drdc` already existed or you created it using SQL, open it in **Catalog Explorer** to review the same settings. Ask the catalog owner or your instructor to make changes if you do not have permission.

**Check:** the workshop workspace and intended participants have the access your instructor requires.

### 2c. Create your schema

If your instructor has already created `drdc.training`, skip the creation steps below.

1. Open **Catalog** in the sidebar.
2. Select the **drdc** catalog in Catalog Explorer.
3. Click **Create schema** in the top-right corner, as shown below.
4. In **Create a new schema**, enter `training` in **Schema name**, as shown below.
5. Leave the managed storage location unset to inherit the catalog's storage configuration, unless your instructor provides a specific location.
6. Click **Create**.

![Catalog Explorer showing the drdc catalog and the Create schema button highlighted](./images/create-schema.png)

![Create a new schema dialog with training entered as the schema name and the storage location left blank](./images/create-schema-dialog.png)

Alternatively, use the following SQL:

```sql
CREATE SCHEMA IF NOT EXISTS drdc.training;
```

**Check:** expand **drdc** in Catalog Explorer and confirm that **training** appears. If creation fails because of permissions, ask your instructor to verify that you have `USE CATALOG` and `CREATE SCHEMA` on `drdc`.

### 2d. Set and verify the current context

If you are using SQL, set the default context below. Otherwise, continue to Step 3; no notebook is required for the UI steps.

```sql
USE CATALOG drdc;
USE SCHEMA training;
```

Confirm the current context:

```sql
SELECT
  current_catalog() AS catalog_name,
  current_schema() AS schema_name;
```

**Check:** the returned catalog and schema match your workshop values.

> If a command reports a permission error, ask your instructor to verify your grants. Do not switch to another participant's schema.

---

## Step 3 - Create a volume

A **volume** is a governed location for files such as CSV, JSON, and images. Create a managed volume named `raw_files` in `drdc.training` for the sample file you will upload in Lab 2.

1. Open **Catalog** in the sidebar.
2. Expand **drdc** and select the **training** schema.
3. Open **Create** in the top-right corner and select **Volume**, as shown below.
4. In **Create a new volume**, enter `raw_files` in **Volume name**.
5. Select **Managed volume** as the volume type. Databricks manages its storage location; you do not need to enter an external storage path.
6. Under **Choose catalog and schema**, confirm **drdc** and **training** are selected.
7. Click **Create**.

![Catalog Explorer showing the training schema in drdc with Create and Volume highlighted](./images/create-volume.png)

![Create a new volume dialog with raw_files as the name, Managed volume selected, and drdc and training as the catalog and schema](./images/create-volume-dialog.png)

If `drdc.training.raw_files` already exists, open it rather than creating another volume.

Alternatively, use the following SQL:

```sql
CREATE VOLUME IF NOT EXISTS drdc.training.raw_files;
```

**Check:** under **drdc** > **training** > **Volumes**, open **raw_files**. Its file path is:

```text
/Volumes/drdc/training/raw_files/
```

The volume can be empty at this stage. You will upload `products.csv` in Lab 2.

---

## Step 4 - Explore tables and volumes

Open **Catalog** and expand your workshop catalog and schema.

| Object | Purpose | Example |
|---|---|---|
| Table | Persistent structured rows and columns | `drdc.training.products` |
| View | A saved query over other data | A reusable category summary |
| Volume | Governed storage for files | `/Volumes/drdc/training/raw_files/products.csv` |

You created the `raw_files` volume in Step 3. The `products.csv` file and `products` table will be added in Lab 2; no table or view is created in this lab.

**Check:** locate **raw_files** under your schema's **Volumes** section in Catalog Explorer and identify where tables will appear.

> A volume is for files; a table is for querying rows and columns. In Lab 2, you will upload a CSV to a volume and create a persistent Delta table from it.

---

## Troubleshooting

| Symptom | What to check |
|---|---|
| No compute is available | Ask your instructor which serverless option or cluster to use. |
| Catalog or schema is not found | Verify that the `drdc` catalog and `training` schema exist with your instructor. |
| Permission denied | Ask your instructor to check your catalog and schema permissions. |
| Create volume is unavailable or fails | Ask your instructor to verify `USE CATALOG`, `USE SCHEMA`, and `CREATE VOLUME` permissions. |
| Cannot browse or upload files in the volume | Ask your instructor to verify `READ VOLUME` / `WRITE VOLUME` and access to the parent catalog and schema. |

---

## Wrap-up

You can now:

- Navigate the workspace and identify compute resources
- Explain the `catalog.schema.table` namespace
- Create and configure a catalog and schema
- Create a managed volume and locate its file path
- Distinguish tables, views, and volumes

You now have the `drdc.training.raw_files` volume ready for Lab 2. Keep the catalog, schema, and volume; do not delete these workshop resources.

**Next:** [Lab 2 - Delta tables: versions, time travel and restore](./02_deltatable.md).
