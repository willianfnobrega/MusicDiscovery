# Databricks notebook source
# MAGIC %md
# MAGIC # 1. Configuration
# MAGIC
# MAGIC     Objective: Define the project environment, storage locations and data sources used through the notebook.
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1.1 Define project configuration

# COMMAND ----------

# Unity Catalog
CATALOG = "musicdiscovery"
SCHEMA = "data_ingestion"
VOLUME = "lastfm_data"

# Main storage path
BASE_PATH = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}"

# Data source
DATASET_NAME = "Last.fm_data.csv"

# Source directories
RAW_PATH = f"{BASE_PATH}/raw/"
METADATA_PATH = f"{BASE_PATH}/metadata"

print("Project configuration loaded.")
print(f"Dataset: {DATASET_NAME}")
print(f"Storage location: {BASE_PATH}")


# COMMAND ----------

# MAGIC %md
# MAGIC ## 1.2 Defining API Configuration

# COMMAND ----------


# ==========================================
# API CONFIGURATION
# ==========================================

# Last.fm API
LASTFM_API_URL = "https://ws.audioscrobbler.com/2.0/"

# MusicBrainz API
MUSICBRAINZ_API_URL = "https://musicbrainz.org/ws/2/"

# MusicBrainz request identification
MUSICBRAINZ_USER_AGENT = (
    "MusicDiscoveryRecommender/1.0 "
    "(musicdiscovery.ra@gmail.com)"
)

# API request settings
MUSICBRAINZ_REQUEST_DELAY = 1.5  # seconds between requests

print("API configuration loaded successfully.")


# COMMAND ----------

# MAGIC %md
# MAGIC ## 1.3 Verify storage

# COMMAND ----------


# ==========================================
# STORAGE VALIDATION
# ==========================================

# Verify that the Volume exists
display(dbutils.fs.ls(BASE_PATH))


# COMMAND ----------

# MAGIC %md
# MAGIC # 2. Dataset Inspection

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2.1 List dataset files

# COMMAND ----------

# DBTITLE 1,List files in the raw dataset directory
# List files in the raw dataset directory
display(dbutils.fs.ls(BASE_PATH))


# COMMAND ----------

# MAGIC %md
# MAGIC ## 2.2 — Inspect file names and sizes

# COMMAND ----------


# Get files from the dataset directory
dataset_files = dbutils.fs.ls(RAW_PATH)

# Display file information
for file in dataset_files:
    print(f"File: {file.name}")
    print(f"Size: {file.size / (1024 * 1024):.2f} MB")
    print("-" * 40)


# COMMAND ----------

# MAGIC %md
# MAGIC ## 2.3 - Identify the listening history file

# COMMAND ----------


history_file = "userid-timestamp-artid-artname-traid-traname.tsv"

listening_history_file = [
    file.path
    for file in dataset_files
    if file.name == history_file
]

if listening_history_file:
    print(f"Listening history file found in {RAW_PATH}:")
    for file_path in listening_history_file:
        print(file_path)
else:
    print(f"No file named '{history_file}' found in {RAW_PATH}.")
    print("Files available in the directory:")
    for file in dataset_files:
        print(file.name)


# COMMAND ----------

# MAGIC %md
# MAGIC ## 2.4 - Exploring the raw file

# COMMAND ----------

sample_size = 2000

raw_sample = dbutils.fs.head(
    listening_history_file[0],
    sample_size
)

print(raw_sample)


# COMMAND ----------

# MAGIC %md
# MAGIC #3 - Data ingestion

# COMMAND ----------

# MAGIC %md
# MAGIC ##3.1 - Define schema

# COMMAND ----------

from pyspark.sql.types import (
    StructType,
    StructField,
    StringType
)

#Using string for all columns so we preserve original values.
#To be updated in data processing part.
listening_schema = StructType([
    StructField("user_id", StringType(), True),
    StructField("timestamp", StringType(), True),
    StructField("artist_mbid", StringType(), True),
    StructField("artist_name", StringType(), True),
    StructField("track_mbid", StringType(), True),
    StructField("track_name", StringType(), True)
])


# COMMAND ----------

# MAGIC %md
# MAGIC ## 3.2 - Load the listening history

# COMMAND ----------


listening_df = (
    spark.read
    .option("header", "false")
    .option("delimiter", "\t") #delimiter is tab
    .option("mode", "PERMISSIVE") #Allows processing of incomplete data
    .schema(listening_schema)
    .csv(listening_history_file[0])
)

print("Last.fm dataset loaded successfully.")


# COMMAND ----------

# MAGIC %md
# MAGIC ## 3.3 - Exploring the DataFrame

# COMMAND ----------

display(listening_df.limit(10))

listening_df.printSchema()

# COMMAND ----------

from pyspark.sql import functions as F

# COMMAND ----------


from pyspark.sql.types import (
    StructType,
    StructField,
    StringType,
    IntegerType
)

# Explicit schema is required: Spark cannot infer
# column types from an empty dataset.
Exploratory_Table = spark.createDataFrame(
    [],
    StructType([
        StructField("Summary", StringType(), True),
        StructField("Count", IntegerType(), True),
        StructField("Distinct", IntegerType(), True),
        StructField("User Mode", StringType(), True),
        StructField("Mode Count", IntegerType(), True)
    ])
)


# COMMAND ----------


def calculate_column_stats(df, column):

    # Calculate count and distinct values
    count = df.filter(F.col(column).isNotNull()).count()
    distinct = df.select(column).distinct().count()

    # Calculate mode
    mode = (
        df.groupBy(column)
        .count()
        .orderBy(F.desc("count"))
        .first()
    )

    return (
        column,
        count,
        distinct,
        mode[column],
        mode["count"]
    )

# COMMAND ----------


# Calculate statistics for every column
for column in listening_df.columns:

    stats = calculate_column_stats(listening_df, column)

    new_row = spark.createDataFrame(
        [stats],
        Exploratory_Table.schema
    )

    Exploratory_Table = Exploratory_Table.union(new_row)


display(Exploratory_Table)


# COMMAND ----------

# MAGIC %md
# MAGIC ## 3.4 - Save the raw data as Bronze Delta Table

# COMMAND ----------


# Save raw listening history as a Bronze Delta table

BRONZE_TABLE = f"{CATALOG}.{SCHEMA}.listening_history_bronze"

(
    listening_df.write
    .format("delta")
    .mode("overwrite")
    .saveAsTable(BRONZE_TABLE)
)

print(f"Bronze table created: {BRONZE_TABLE}")
