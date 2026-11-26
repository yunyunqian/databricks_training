# Lab 2 · Delta tables: versions, time travel and restore

**Section:** Part 2 – Delta Lake  
**Time:** ~30 minutes  
**Level:** Beginner – no prior Databricks experience needed

## What you will do

In this lab you load a small product catalogue into a Delta table, change it, "lose" all of its data, and then get it back. Along the way you will see how Delta records every change as a new **version**.

| Step | Task | What you learn |
|---|---|---|
| 1 | Download the sample data | — |
| 2 | Upload the file to a Unity Catalog volume | Where raw files live in Databricks |
| 3 | Create a Delta table using notebook | Read a CSV with PySpark and save a managed Delta table |
| 4 | Insert 2 rows, then `DESCRIBE HISTORY` | Every write creates a new version |
| 5 | Truncate the table, then `DESCRIBE HISTORY` | Even "delete everything" is just another version |
| 6 | Read old versions with `VERSION AS OF` | Time travel – query the table as it was |
| 7 | `RESTORE` the table | Undo a mistake in one command |

> **Why this matters for data scientists:** reading a table at a fixed version or timestamp means you can retrain a model on *exactly* the same data months later. That is the key to reproducible ML.

---

## Before you start

You need:

- Access to the workshop Databricks workspace (Unity Catalog enabled)
- The catalog, schema, and `raw_files` volume created in [Lab 1 – Databricks fundamentals](./01_databricks_fundemental.md)
- Access to serverless notebook compute, or a Unity Catalog-enabled cluster your instructor has shared (you will open a notebook in Step 3)
- Optionally, access to a SQL warehouse for the SQL Editor check in Step 2
- These permissions (your instructor has set them up):
  - `USE CATALOG` on the workshop catalog
  - `USE SCHEMA` and `CREATE TABLE` on your schema
  - `READ VOLUME` and `WRITE VOLUME` on the `raw_files` volume

Throughout this lab, use the `drdc` catalog and `training` schema:

| Object | Name | Meaning |
|---|---|---|
| Catalog | `drdc` | The workshop catalog |
| Schema | `training` | The workshop schema |

---

## Step 1 · Download the sample data

1. Open this link in your browser:  
   [https://github.com/MicrosoftLearning/dp-data/raw/main/products.csv](https://github.com/MicrosoftLearning/dp-data/raw/main/products.csv)
2. When the CSV text opens, right-click the page and choose **Save as**, as shown below.
3. Save the file to your computer with the name **products.csv**. If the browser would append `.txt`, choose **All files** in the save dialog so the filename remains **products.csv**, not **products.csv.txt**.

![Browser context menu with Save as highlighted on the products CSV page](./images/save-products-csv.png)

The file is a bike-shop product list with four columns:

| Column | Example |
|---|---|
| `ProductID` | 771 |
| `ProductName` | Mountain-100 Silver, 38 |
| `Category` | Mountain Bikes |
| `ListPrice` | 3399.99 |

---

## Step 2 · Upload the file to your volume

1. In the left sidebar, click **Catalog**.
2. Expand **drdc** ▸ **training** ▸ **Volumes** and click **raw_files**.
3. Click **Upload to this volume** (top right), as shown below.
4. In **Upload files to a volume in Unity Catalog**, drag in **products.csv**, or open **browse** ▸ **Select files** and choose it.
5. Confirm **Destination volume** is `/Volumes/drdc/training/raw_files`, as shown in the screenshot, then click **Upload**.

![Catalog Explorer showing drdc > training > raw_files with Upload to this volume highlighted](./images/upload-to-volume.png)

![Upload files dialog with browse expanded to Select files and the destination set to the raw_files volume in drdc.training](./images/upload-files-dialog.png)

✅ **Check:** open the volume's **Files** tab and click **Refresh** if needed. Confirm that **products.csv** appears with a nonzero file size. The screenshot below shows the file successfully uploaded to `/Volumes/drdc/training/raw_files`, with a size of **14.32 KB**. This confirms the file upload, not creation of a Delta table; you will create the table in Step 3.

![Volume file listing confirming products.csv was uploaded to drdc.training.raw_files with a size of 14.32 KB](./images/products-upload-confirmed.png)

Its path is:

```
/Volumes/drdc/training/raw_files/products.csv
```

Optionally, confirm it in the **SQL Editor**: open **SQL** ▸ **SQL Editor**, create a query, and select your instructor's SQL warehouse. Omit the `%sql` line when using the SQL Editor; it is a notebook-only language magic. You can also run this check in the Python notebook after opening it in Step 3.

```sql
%sql
LIST '/Volumes/drdc/training/raw_files/';
```

---

## Step 3 · Create a Delta table using notebook

1. Still in **Catalog Explorer**, in the **raw_files** volume, click the **⋮** (kebab) menu next to **products.csv**.
2. Select **Explore in Python notebook**, as shown below.
3. When the new notebook opens, open the compute selector in the top-right corner and select **Serverless**.
4. If the compute panel says **Activate compute**, click **Activate once** to activate serverless compute for this session. Wait until a **solid green dot** appears next to **Serverless**, indicating that compute is up and running. This usually takes about **5 seconds**, but can take longer. Do not run code until compute is ready. If serverless is unavailable, ask your instructor for access or an approved alternative.
5. Add a **Python** cell and run the following code to read and preview the CSV using `FILE_PATH`.

![Products CSV file menu with Explore in Python notebook highlighted](./images/explore-python-notebook.png)

![Notebook compute selector showing Serverless and the Activate once link for activating compute in this session](./images/activate-serverless-compute.png)

![Solid green dot next to Serverless indicating that compute is up and running](./images/serverless-compute-ready.png)

```python
FILE_PATH = "/Volumes/drdc/training/raw_files/products.csv"

products_df = (
    spark.read
    .option("header", "true")
    .option("mode", "FAILFAST")
    .schema(
        "ProductID INT, ProductName STRING, Category STRING, "
        "ListPrice DECIMAL(10,2)"
    )
    .csv(FILE_PATH)
)

display(products_df)
```

6. Add a separate **Python** cell below the preview cell and run the write command to create the `products` table in the `drdc` catalog and `training` schema.

```python
products_df.write.format("delta").mode("overwrite").saveAsTable(
    "drdc.training.products"
)
```

> **Caution:** `overwrite` replaces the current data in `drdc.training.products` if the table already exists. Only use it for this workshop table. Run the write once against a new table so the version numbers below match; overwriting an existing Delta table creates another version, so use the actual version numbers from `DESCRIBE HISTORY` if you rerun it.

✅ **Check:** after the write cell shows **Command ran successfully**, expand the notebook's left-side **Catalog** pane by clicking the **Catalog** icon (or pressing **Ctrl+Alt+C**), as shown below. Expand **My organization** ▸ **drdc** ▸ **training** ▸ **Tables** and locate **products**. Refresh the catalog listing if the table does not appear immediately.

![Notebook left-side Catalog icon highlighted after the table write command ran successfully](./images/notebook-catalog-pane.png)

![Expanded Catalog pane showing products under drdc > training > Tables and raw_files under Volumes](./images/products-table-catalog.png)

Open `drdc.training.products` in **Catalog Explorer**. Click the **Sample data** tab to see the rows, and the **Details** tab to confirm:
- **Type:** `MANAGED`
- **Data source format:** `DELTA`

Back in the Python notebook, add a new cell. Start each SQL cell with `%sql` on its own first line, as shown in the examples below. Keep Python code in separate cells. Count the rows and **write the number down** – you will need it later:

```sql
%sql
SELECT COUNT(*) AS row_count
FROM drdc.training.products;
```

My starting row count: `________`

Now look at the table's history:

```sql
%sql
DESCRIBE HISTORY drdc.training.products;
```

You should see **version 0** – the operation that created the table.

---

## Step 4 · Insert 2 new rows

Add two new products:

```sql
%sql
INSERT INTO drdc.training.products (ProductID, ProductName, Category, ListPrice)
VALUES
  (1001, 'Trail-900 Green, 50', 'Mountain Bikes', 1899.99),
  (1002, 'Field Helmet, Large', 'Helmets', 79.99);
```

Check the history again:

```sql
%sql
DESCRIBE HISTORY drdc.training.products;
```

✅ **What to look for:**

| version | operation | What it means |
|---|---|---|
| 1 | `WRITE` | Your `INSERT` |
| 0 | `CREATE TABLE AS SELECT` (or similar) | The table was created |

Expand the **operationMetrics** column on version 1 – `numOutputRows` should be **2**.

> 💡 The history also shows **who** made each change (`userName`) and **when** (`timestamp`). That is a built-in audit trail.

---

## Step 5 · Truncate the table

Simulate an accident – remove **every row**:

```sql
%sql
TRUNCATE TABLE drdc.training.products;
```

Confirm the table is empty:

```sql
%sql
SELECT COUNT(*) AS row_count
FROM drdc.training.products;
```

✅ Expected result: **0**

Now check the history:

```sql
%sql
DESCRIBE HISTORY drdc.training.products;
```

✅ **What to look for:** a new **version 2** with operation **`TRUNCATE`**.

> 🤔 **Think about it:** the table is empty, but versions 0 and 1 are still listed. Where do you think the old data is?  
> *Answer: the old Parquet files are still in storage. The transaction log simply says they are no longer part of the current version.*

---

## Step 6 · Time travel with `VERSION AS OF`

Query the table **as it was** before the truncate – no restore needed.

**6a. Compare row counts across versions**

```sql
%sql
SELECT 0 AS version, COUNT(*) AS row_count FROM drdc.training.products VERSION AS OF 0
UNION ALL
SELECT 1, COUNT(*) FROM drdc.training.products VERSION AS OF 1
UNION ALL
SELECT 2, COUNT(*) FROM drdc.training.products VERSION AS OF 2;
```

✅ **Expected:**

| version | row_count |
|---|---|
| 0 | your starting count |
| 1 | starting count **+ 2** |
| 2 | 0 |

**6b. Select the table at a specific version**

```sql
%sql
SELECT * FROM drdc.training.products VERSION AS OF 1;
```

This returns the table as it was at **version 1**, including the two inserted rows. Change `VERSION AS OF 1` to `VERSION AS OF 0` to read the original data before the insert.

**6c. Time travel by timestamp**

1. Run `DESCRIBE HISTORY` and copy the `timestamp` value of **version 1**.
2. Paste it into this query:

```sql
%sql
SELECT * FROM drdc.training.products TIMESTAMP AS OF '<paste version 1 timestamp here>';
```

**6d. The same thing in Python (how data scientists usually do it)**

Run the following Python code in a separate cell:

```python
table_name = "drdc.training.products"

# Pin the exact version you train on
training_version = 1
df = spark.read.option("versionAsOf", training_version).table(table_name)

print(f"Rows in version {training_version}: {df.count()}")
display(df.limit(10))
```

> 🎯 **Best practice:** always read training data at a pinned version (or timestamp), and record that version with your model – for example `mlflow.log_param("data_version", training_version)`. You will do this in the MLflow lab.

---

## Step 7 · Restore the table

Undo the truncate by rolling the table back to **version 1**:

```sql
%sql
RESTORE TABLE drdc.training.products TO VERSION AS OF 1;
```

Confirm the data is back:

```sql
%sql
SELECT COUNT(*) AS row_count
FROM drdc.training.products;
```

✅ Expected: your starting count **+ 2**

Check the history one last time:

```sql
%sql
DESCRIBE HISTORY drdc.training.products;
```

✅ **What to look for:** a new **version 3** with operation **`RESTORE`**.

| version | operation |
|---|---|
| 3 | `RESTORE` |
| 2 | `TRUNCATE` |
| 1 | `WRITE` |
| 0 | `CREATE TABLE AS SELECT` |

> 💡 `RESTORE` does **not** delete history. It adds a new version that looks like version 1. You could still travel back to version 2 (the empty table) if you wanted.

---

## Recap

| You did | Delta feature |
|---|---|
| Created a table from a file in a volume | Managed Delta table in Unity Catalog |
| Inserted rows and checked the history | Every write is a new version, with who and when |
| Truncated the table | Even destructive changes are versioned |
| Queried old versions | Time travel (`VERSION AS OF`, `TIMESTAMP AS OF`) |
| Restored the table | One-command undo that keeps the history |

**Good to know**

- How far back you can time travel depends on retention. By default, removed data files are kept for **7 days**; `VACUUM` deletes them permanently after that.
- `RESTORE` works only while the old data files still exist – so don't run `VACUUM` with a short retention on tables you may need to roll back.

---

## Optional challenge (if you finish early)

1. Run `UPDATE drdc.training.products SET ListPrice = ListPrice * 1.10 WHERE Category = 'Helmets';`
2. Write **one** query that shows each helmet's price **before** and **after** the update, by joining the current table to an earlier version.
3. Run `DESCRIBE DETAIL drdc.training.products;` – how many files does the table have? What changes after you run `OPTIMIZE drdc.training.products;`?

---

## Clean up (optional)

Only if your instructor asks you to – the next labs may reuse this table.

```sql
%sql
DROP TABLE IF EXISTS drdc.training.products;
-- DROP VOLUME IF EXISTS drdc.training.raw_files;
```
