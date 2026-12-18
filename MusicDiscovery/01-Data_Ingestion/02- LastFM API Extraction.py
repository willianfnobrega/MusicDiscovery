# Databricks notebook source
# MAGIC %md
# MAGIC # 1 - Setup

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1.1 - Imports

# COMMAND ----------

import requests
import time

from pyspark.sql import functions as F

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1.2 - Storage and API Configuration

# COMMAND ----------

# DBTITLE 1,Use data_ingestion schema
# MAGIC %sql
# MAGIC USE CATALOG musicdiscovery;
# MAGIC USE SCHEMA data_ingestion;

# COMMAND ----------

# Unity Catalog
CATALOG = "musicdiscovery"
SCHEMA = "data_ingestion"
VOLUME = "lastfm_data"

# Storage paths
BASE_PATH = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}"
RAW_PATH = f"{BASE_PATH}/raw"
METADATA_PATH = f"{BASE_PATH}/metadata"

# Last.fm API
LASTFM_API_URL = "https://ws.audioscrobbler.com/2.0/"
LASTFM_API_KEY = dbutils.secrets.get(
    scope="lastfmAPI",
    key="lastfm_api_key"
)

# Request settings
REQUEST_DELAY = 0.50
MAX_RETRIES = 3
RETRY_DELAY = 5

# Batch settings
BATCH_SIZE = 100

# COMMAND ----------

# MAGIC %md
# MAGIC # 2 - Load Listening Dataset

# COMMAND ----------

listening_df = spark.table(f"{CATALOG}.{SCHEMA}.listening_history_bronze")

display(listening_df.limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC # 3 - Identifying Unique Tracks

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3.1 - Extracting Unique Tracks

# COMMAND ----------

unique_tracks_df = (
    listening_df
    .select("artist_name", "track_name")
    .filter(
        F.col("artist_name").isNotNull() &
        F.col("track_name").isNotNull() &
        (F.trim(F.col("artist_name")) != "") &
        (F.trim(F.col("track_name")) != "")
    )
    .distinct()
)

display(unique_tracks_df.limit(10))

print(f"Total unique tracks: {unique_tracks_df.count():,}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3.2 - Calculate Listening Frequency

# COMMAND ----------

track_frequency_df = (
    listening_df
    .join(unique_tracks_df, ["artist_name", "track_name"], "inner")
    .groupBy("artist_name", "track_name")
    .agg(
        F.count("*").alias("total_plays"),
        F.countDistinct("user_id").alias("unique_listeners")
    )
)

display(
    track_frequency_df.select(
        "total_plays",
        "unique_listeners"
    ).summary()
)

# COMMAND ----------

thresholds = [1, 2, 3, 5, 10, 15, 20, 50]

results = []

for threshold in thresholds:

    track_count = track_frequency_df.filter(
        F.col("total_plays") >= threshold
    ).count()

    results.append((
        threshold,
        track_count,
        round(track_count / 1500629 * 100, 2)
    ))

threshold_df = spark.createDataFrame(
    results,
    ["minimum_plays", "total_tracks", "percentage_retained"]
)

display(threshold_df)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3.3 - Dealing with the skewed data

# COMMAND ----------

import matplotlib.pyplot as plt

sample_df = (
    track_frequency_df
    .select("total_plays", "unique_listeners")
    .sample(fraction=0.1, seed=42)
    .toPandas()
)

for column in ["total_plays", "unique_listeners"]:

    plt.figure(figsize=(12, 5))
    plt.hist(sample_df[column], bins=100, edgecolor="black")
    plt.title(f"Distribution of {column}")
    plt.xlabel(column)
    plt.ylabel("Number of tracks")
    plt.yscale("log")
    plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Filtering tracks out

# COMMAND ----------

filtered_tracks_df = (
    track_frequency_df
    .filter(F.col("total_plays") > 1)
)

display(filtered_tracks_df.limit(10))

# COMMAND ----------

original_count = unique_tracks_df.count()
filtered_count = filtered_tracks_df.count()
removed_count = original_count - filtered_count

print(f"Original tracks: {original_count:,}")
print(f"Remaining tracks: {filtered_count:,}")
print(f"Removed tracks: {removed_count:,}")
print(f"Reduction: {removed_count / original_count:.2%}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Updating our delta table

# COMMAND ----------

filtered_tracks_df.write \
    .format("delta") \
    .mode("overwrite") \
    .saveAsTable(f"{CATALOG}.{SCHEMA}.eligible_tracks")

# COMMAND ----------

# MAGIC %md
# MAGIC # 4 - LastFM Feature Extraction

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4.1 - Track metadata

# COMMAND ----------

def extract_track_metadata(artist_name, track_name):
    '''
        Extract the: Album, Tags, Durantion from LastFM
    '''
    params = {
        "method": "track.getInfo",
        "api_key": LASTFM_API_KEY,
        "artist": artist_name,
        "track": track_name,
        "autocorrect": 1,
        "format": "json"
    }

    try:
        response = requests.get(
            LASTFM_API_URL,
            params=params,
            timeout=30
        )

        response.raise_for_status()
        data = response.json()

        if "error" in data:
            return None

        track = data.get("track", {})

        return {
            "artist_name": artist_name,
            "track_name": track_name,
            "album": track.get("album", {}).get("title"),
            "tags": [
                tag["name"]
                for tag in track.get("toptags", {}).get("tag", [])
            ],
            "duration": track.get("duration"),
        }

    except requests.exceptions.RequestException:
        return None

# COMMAND ----------

test_track = extract_track_metadata(
    "Taylor Swift",
    "Blank Space"
)

display(test_track)

# COMMAND ----------

# MAGIC %md
# MAGIC # 4 - Preparing backup table for extraction

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4.1 - Creating delta table

# COMMAND ----------

spark.sql(f"""
    CREATE TABLE IF NOT EXISTS {CATALOG}.{SCHEMA}.lastfm_track_metadata (
        artist_name STRING,
        track_name STRING,
        album STRING,
        tags ARRAY<STRING>,
        duration STRING,
        extraction_status STRING,
        extracted_at TIMESTAMP
    )
    USING DELTA
""")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4.2 - Identifying not loaded tracks

# COMMAND ----------

eligible_tracks_df = spark.table(
    f"{CATALOG}.{SCHEMA}.eligible_tracks"
)

extracted_tracks_df = (
    spark.table(f"{CATALOG}.{SCHEMA}.lastfm_track_metadata")
    .select("artist_name", "track_name")
)

pending_tracks_df = (
    eligible_tracks_df
    .join(
        extracted_tracks_df,
        ["artist_name", "track_name"],
        "left_anti"
    )
)

print(f"Pending tracks: {pending_tracks_df.count():,}")

# COMMAND ----------

# MAGIC %md
# MAGIC # 5 - Implementing batch extraction

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5.1 - Setup

# COMMAND ----------

BATCH_SIZE = 100

METADATA_TABLE = f"{CATALOG}.{SCHEMA}.lastfm_track_metadata"

# COMMAND ----------

def extract_batch(batch_df):
    """
        Batch extraction function.
    """
    results = []

    for row in batch_df.collect():
        metadata = extract_with_retry(
            row.artist_name,
            row.track_name
        )

        if metadata is None:

            metadata = {
                "artist_name": row.artist_name,
                "track_name": row.track_name,
                "album": None,
                "tags": [],
                "duration": None,
                "extraction_status": "failed"
            }

        else:
            metadata["extraction_status"] = "success"

        results.append(metadata)

        time.sleep(REQUEST_DELAY)

    return results

# COMMAND ----------

def save_batch(results):
    """
        Batch storage function
    """
    if not results:
        return

    schema = spark.table(METADATA_TABLE).drop("extracted_at").schema

    batch_df = (
        spark.createDataFrame(results, schema)
        .withColumn("extracted_at", F.current_timestamp())
    )

    batch_df.write \
        .format("delta") \
        .mode("append") \
        .saveAsTable(METADATA_TABLE)

# COMMAND ----------

def extract_with_retry(artist_name, track_name):

    for attempt in range(MAX_RETRIES + 1):

        metadata = extract_track_metadata(
            artist_name,
            track_name
        )

        if metadata is not None:
            return metadata

        if attempt < MAX_RETRIES:
            time.sleep(RETRY_DELAY * (2 ** attempt))

    return None

# COMMAND ----------

test_batch_df = pending_tracks_df.limit(10)

test_results = extract_batch(test_batch_df)

schema = spark.table(METADATA_TABLE).drop("extracted_at").schema

display(spark.createDataFrame(test_results, schema))

# COMMAND ----------

test_results_df = spark.createDataFrame(test_results, schema)

display(
    test_results_df.agg(
        F.count("*").alias("total_tracks"),
        F.count("album").alias("tracks_with_album"),
        F.count(
            F.when(F.size("tags") > 0, 1)
        ).alias("tracks_with_tags"),
        F.count(
            F.when(F.col("duration").cast("long") > 0, 1)
        ).alias("tracks_with_duration"),
        F.count(
            F.when(F.col("extraction_status") == "success", 1)
        ).alias("successful_requests")
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC # 5.2 - Preventing Duplicated Records

# COMMAND ----------

from delta.tables import DeltaTable

def save_batch(results):

    if not results:
        return

    schema = spark.table(METADATA_TABLE).drop("extracted_at").schema

    batch_df = (
        spark.createDataFrame(results, schema)
        .withColumn("extracted_at", F.current_timestamp())
    )

    target_table = DeltaTable.forName(spark, METADATA_TABLE)

    (
        target_table.alias("target")
        .merge(
            batch_df.alias("source"),
            """
            target.artist_name = source.artist_name
            AND target.track_name = source.track_name
            """
        )
        .whenMatchedUpdateAll(
            condition="target.extraction_status != 'success'"
        )
        .whenNotMatchedInsertAll()
        .execute()
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ### Retry setup

# COMMAND ----------

MAX_RETRIES = 3
RETRY_DELAY = 5

# COMMAND ----------

# MAGIC %md
# MAGIC #6 - Extraction Pipeline

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6.1 - Execution

# COMMAND ----------

MAX_BATCHES = 325

pending_batch_df = pending_tracks_df.limit(
    MAX_BATCHES * BATCH_SIZE
)

rows = pending_batch_df.collect()

for i in range(0, len(rows), BATCH_SIZE):

    batch_df = spark.createDataFrame(
        rows[i:i + BATCH_SIZE],
        pending_batch_df.schema
    )

    start_time = time.time()

    results = extract_batch(batch_df)

    save_batch(results)

    elapsed_time = time.time() - start_time

    print(
        f"Batch {i // BATCH_SIZE + 1} completed | "
        f"Tracks: {len(results)} | "
        f"Time: {elapsed_time:.2f}s"
    )

# COMMAND ----------

#Monitor execution
display(
    spark.table(METADATA_TABLE)
    .groupBy("extraction_status")
    .count()
)

# COMMAND ----------

params = {
    "method": "track.getInfo",
    "api_key": LASTFM_API_KEY,
    "artist": "Justin Robert",
    "track": "The Whales Song",
    "autocorrect": 1,
    "format": "json"
}

response = requests.get(
    LASTFM_API_URL,
    params=params,
    timeout=30
)

print("HTTP status:", response.status_code)
print("API response:", response.json())

# COMMAND ----------

# MAGIC %md
# MAGIC Export for local API request

# COMMAND ----------

eligible_tracks_df = spark.table(
    "musicdiscovery.data_ingestion.eligible_tracks"
)

extracted_tracks_df = (
    spark.table("musicdiscovery.data_ingestion.lastfm_track_metadata")
    .select("artist_name", "track_name")
)

pending_tracks_df = (
    eligible_tracks_df
    .join(
        extracted_tracks_df,
        ["artist_name", "track_name"],
        "left_anti"
    )
    .select("artist_name", "track_name")
)

pending_tracks_df.write \
    .mode("overwrite") \
    .parquet(
        "/Volumes/musicdiscovery/data_ingestion/lastfm_data/pending_tracks"
    )

# COMMAND ----------

# MAGIC %md
# MAGIC Importing the results of the local request

# COMMAND ----------

lastfm_local_df = spark.read.parquet(
    "/Volumes/musicdiscovery/data_ingestion/lastfm_data/raw/lastfm_metadata_fixed.parquet"
)

lastfm_local_df = lastfm_local_df.withColumn(
    "extracted_at",
    F.col("extracted_at").cast("timestamp")
)

display(lastfm_local_df.limit(10))

# COMMAND ----------

lastfm_local_df.printSchema()

print("Total records:", lastfm_local_df.count())

display(
    lastfm_local_df
    .groupBy("extraction_status")
    .count()
)

# COMMAND ----------

# MAGIC %md
# MAGIC Combining local and databricks metadata

# COMMAND ----------

lastfm_existing_df = spark.table(
    "musicdiscovery.data_ingestion.lastfm_track_metadata"
)

lastfm_combined_df = lastfm_existing_df.unionByName(
    lastfm_local_df
)

# COMMAND ----------

keys = ["artist_name", "track_name"]

successful_df = (
    lastfm_combined_df
    .filter(F.col("extraction_status") == "success")
    .dropDuplicates(keys)
)

unsuccessful_df = (
    lastfm_combined_df
    .filter(F.col("extraction_status") != "success")
    .join(successful_df.select(*keys), keys, "left_anti")
    .dropDuplicates(keys)
)

lastfm_final_df = successful_df.unionByName(
    unsuccessful_df
)

# COMMAND ----------

display(
    lastfm_final_df
    .groupBy("extraction_status")
    .count()
)

# COMMAND ----------

print("Total records:", lastfm_final_df.count())

print(
    "Unique tracks:",
    lastfm_final_df.select(*keys).distinct().count()
)

# COMMAND ----------

LASTFM_FINAL_TABLE = "musicdiscovery.data_ingestion.lastfm_track_metadata_consolidated"

lastfm_final_df.write \
    .format("delta") \
    .mode("overwrite") \
    .saveAsTable(LASTFM_FINAL_TABLE)

# COMMAND ----------

display(
    spark.table(LASTFM_FINAL_TABLE).agg(
        F.count("*").alias("total_tracks"),
        F.count(
            F.when(F.col("extraction_status") == "success", 1)
        ).alias("successful_extractions"),
        F.count(
            F.when(F.trim(F.col("album")) != "", 1)
        ).alias("tracks_with_album"),
        F.count(
            F.when(F.expr("try_cast(duration AS DOUBLE)") > 0, 1)
        ).alias("tracks_with_duration"),
        F.count(
            F.when(F.size("tags") > 0, 1)
        ).alias("tracks_with_tags")
    )
)

# COMMAND ----------

