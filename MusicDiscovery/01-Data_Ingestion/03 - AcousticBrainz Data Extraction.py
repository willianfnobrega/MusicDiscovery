# Databricks notebook source
# MAGIC %md
# MAGIC # 1 - Project Setup

# COMMAND ----------

import requests
import time

from pyspark.sql import functions as F
from delta.tables import DeltaTable

# COMMAND ----------

# Unity Catalog
CATALOG = "musicdiscovery"
SCHEMA = "data_ingestion"


# COMMAND ----------

# AcousticBrainz API
ACOUSTICBRAINZ_API_URL = "https://acousticbrainz.org/api/v1"

# Request settings
REQUEST_DELAY = 1
MAX_RETRIES = 3
RETRY_DELAY = 5

# Batch settings
BATCH_SIZE = 25
MAX_BATCHES = 1

# COMMAND ----------

# Tables
ELIGIBLE_TRACKS_TABLE = f"{CATALOG}.{SCHEMA}.eligible_tracks"
LISTENING_TABLE = f"{CATALOG}.{SCHEMA}.listening_history_bronze"
METADATA_TABLE = f"{CATALOG}.{SCHEMA}.acousticbrainz_track_metadata"

# COMMAND ----------

# MAGIC %md
# MAGIC # 2 - API Testing

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2.1 - BPM and Genre Extraction

# COMMAND ----------

track_mbid = "9086b742-358b-4f73-9a14-84cb1a9ce4ce"

# Retrieve BPM
response = requests.get(
    f"{ACOUSTICBRAINZ_API_URL}/{track_mbid}/low-level",
    timeout=30
)

print("Low-level status:", response.status_code)

if response.status_code == 200:
    low_level_data = response.json()
    print("BPM:", low_level_data.get("rhythm", {}).get("bpm"))

time.sleep(REQUEST_DELAY)

# Retrieve genre
response = requests.get(
    f"{ACOUSTICBRAINZ_API_URL}/{track_mbid}/high-level",
    timeout=30
)

print("High-level status:", response.status_code)

if response.status_code == 200:
    high_level_data = response.json()
    print("Genre:", high_level_data.get("highlevel", {})
          .get("genre_dortmund", {}).get("value"))

# COMMAND ----------

track_mbid = "9086b742-358b-4f73-9a14-84cb1a9ce4ce"

response = requests.get(
    f"{ACOUSTICBRAINZ_API_URL}/{track_mbid}/high-level",
    timeout=30
)

response.raise_for_status()

data = response.json()

for model in ["genre_dortmund", "genre_rosamerica", "genre_tzanetakis"]:

    genre = data.get("highlevel", {}).get(model, {})

    print(
        model,
        "| Genre:", genre.get("value"),
        "| Probability:", genre.get("probability")
    )

# COMMAND ----------

# Select 25 unique recording MBIDs
test_mbids = [
    row.track_mbid
    for row in spark.table(LISTENING_TABLE)
    .select("track_mbid")
    .filter(F.col("track_mbid").isNotNull())
    .distinct()
    .limit(25)
    .collect()
]

# Request BPM only
start_time = time.time()

response = requests.get(
    f"{ACOUSTICBRAINZ_API_URL}/low-level",
    params={
        "recording_ids": ";".join(test_mbids),
        "features": "rhythm.bpm"
    },
    timeout=60
)

response.raise_for_status()
data = response.json()

# Extract results
results = []

for mbid in test_mbids:

    recording = data.get(mbid.lower(), {}).get("0", {})
    bpm = recording.get("rhythm", {}).get("bpm")

    results.append({
        "track_mbid": mbid,
        "bpm": bpm
    })

# Performance metrics
matched = sum(r["bpm"] is not None for r in results)

print("Requested:", len(test_mbids))
print("Matched:", matched)
print("Coverage:", f"{matched / len(test_mbids) * 100:.2f}%")
print("Execution time:", round(time.time() - start_time, 2), "seconds")

display(spark.createDataFrame(
    results,
    schema="track_mbid STRING, bpm DOUBLE"
))

# COMMAND ----------

# MAGIC %md
# MAGIC # 2 - Extraction Function

# COMMAND ----------

def extract_bpm_batch(mbids):

    for attempt in range(MAX_RETRIES):

        try:
            response = requests.get(
                f"{ACOUSTICBRAINZ_API_URL}/low-level",
                params={
                    "recording_ids": ";".join(mbids),
                    "features": "rhythm.bpm"
                },
                timeout=60
            )

            response.raise_for_status()
            data = response.json()

            results = []

            for mbid in mbids:

                recording = data.get(mbid.lower(), {}).get("0", {})
                bpm = recording.get("rhythm", {}).get("bpm")

                results.append({
                    "track_mbid": mbid,
                    "bpm": bpm,
                    "extraction_status": "success" if bpm is not None 
                                         else "not_found"
                })

            time.sleep(REQUEST_DELAY)

            return results

        except requests.RequestException as error:

            print(f"Attempt {attempt + 1}: {error}")

            wait_time = RETRY_DELAY

            if response is not None and response.status_code == 429:
                wait_time = max(RETRY_DELAY, 60)

            time.sleep(wait_time)

    return [
        {
            "track_mbid": mbid,
            "bpm": None,
            "extraction_status": "failed"
        }
        for mbid in mbids
    ]

# COMMAND ----------

 # Load eligible tracks
eligible_df = spark.table(ELIGIBLE_TRACKS_TABLE)
listening_df = spark.table(LISTENING_TABLE)


# COMMAND ----------


# Select the most frequent MBID per track
preferred_mbids_df = (
    listening_df
    .filter(F.col("track_mbid").isNotNull())
    .groupBy("artist_name", "track_name", "track_mbid")
    .agg(F.count("*").alias("frequency"))
    .groupBy("artist_name", "track_name")
    .agg(F.max_by("track_mbid", "frequency").alias("track_mbid"))
)

# Select unique eligible MBIDs
eligible_mbids_df = (
    eligible_df
    .join(preferred_mbids_df, ["artist_name", "track_name"], "inner")
    .select("track_mbid")
    .distinct()
)

# Create metadata table
spark.sql(f"""
    CREATE TABLE IF NOT EXISTS {METADATA_TABLE} (
        track_mbid STRING,
        bpm DOUBLE,
        extraction_status STRING,
        extracted_at TIMESTAMP
    )
    USING DELTA
""")


# COMMAND ----------


# Identify already processed MBIDs
processed_mbids_df = (
    spark.table(METADATA_TABLE)
    .filter(F.col("extraction_status").isin("success", "not_found"))
    .select("track_mbid")
    .distinct()
)

# Identify pending MBIDs
pending_mbids_df = eligible_mbids_df.join(
    processed_mbids_df,
    "track_mbid",
    "left_anti"
)

print("Unique eligible MBIDs:", eligible_mbids_df.count())
print("Already processed:", processed_mbids_df.count())
print("Pending MBIDs:", pending_mbids_df.count())

# COMMAND ----------

# MAGIC %md
# MAGIC ### Extraction setup

# COMMAND ----------

# Extraction settings
BATCH_SIZE = 25 # acoustic brainz API limit
SAVE_EVERY = 50

# Load pending MBIDs
pending_mbids = [
    row.track_mbid
    for row in pending_mbids_df.collect()
]

total_batches = (len(pending_mbids) + BATCH_SIZE - 1) // BATCH_SIZE # Used in the limit so we can easily leave it extracting

buffer = []
successful = 0
not_found = 0
failed = 0

start_time = time.time()


# COMMAND ----------


# Incremental storage function
def save_results(results):

    df = (
        spark.createDataFrame(
            results,
            schema="""
                track_mbid STRING,
                bpm DOUBLE,
                extraction_status STRING
            """
        )
        .withColumn("extracted_at", F.current_timestamp())
    )

    df.createOrReplaceTempView("bpm_batch")

    spark.sql(f"""
        MERGE INTO {METADATA_TABLE} AS target
        USING bpm_batch AS source
        ON target.track_mbid = source.track_mbid
        WHEN MATCHED THEN UPDATE SET *
        WHEN NOT MATCHED THEN INSERT *
    """)


# COMMAND ----------

from pyspark.sql import functions as F

EXPORT_PATH = "/Volumes/musicdiscovery/data_ingestion/lastfm_data/raw/acousticbrainz_pending_mbids"

# Identify already processed MBIDs
processed_mbids_df = (
    spark.table(METADATA_TABLE)
    .filter(F.col("extraction_status").isin("success", "not_found"))
    .select("track_mbid")
    .distinct()
)

# Identify pending MBIDs and listening popularity
pending_mbids_df = (
    spark.table(ELIGIBLE_TRACKS_TABLE)
    .join(
        preferred_mbids_df,
        ["artist_name", "track_name"],
        "inner"
    )
    .groupBy("track_mbid")
    .agg(F.sum("total_plays").alias("total_plays"))
    .join(processed_mbids_df, "track_mbid", "left_anti")
)

# Export pending MBIDs
pending_mbids_df.write.mode("overwrite").parquet(EXPORT_PATH)

print("Pending MBIDs:", pending_mbids_df.count())
print("Export completed.")

# COMMAND ----------


# Batch extraction
for batch_number, i in enumerate(
    range(0, len(pending_mbids), BATCH_SIZE), start=1
):

    batch = pending_mbids[i:i + BATCH_SIZE]

    results = extract_bpm_batch(batch)

    buffer.extend(results)

    successful += sum(r["extraction_status"] == "success" for r in results)
    not_found += sum(r["extraction_status"] == "not_found" for r in results)
    failed += sum(r["extraction_status"] == "failed" for r in results)

    # Save incremental results
    if batch_number % SAVE_EVERY == 0 or batch_number == total_batches:

        save_results(buffer)
        buffer = []

        elapsed = (time.time() - start_time) / 60

        print(
            f"Batch {batch_number}/{total_batches} | "
            f"Success: {successful:,} | "
            f"Not found: {not_found:,} | "
            f"Failed: {failed:,} | "
            f"Elapsed: {elapsed:.2f} min"
        )

print("Extraction completed.")

# COMMAND ----------

# MAGIC %md
# MAGIC # 3 - Extraction Summary

# COMMAND ----------

display(
    spark.table(METADATA_TABLE)
    .groupBy("extraction_status")
    .agg(
        F.count("*").alias("total_tracks"),
        F.round(F.avg("bpm"), 2).alias("average_bpm"),
        F.min("bpm").alias("min_bpm"),
        F.max("bpm").alias("max_bpm")
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC Importing locally extracted metadata#

# COMMAND ----------

acousticbrainz_local_df = spark.read.parquet(
    "/Volumes/musicdiscovery/data_ingestion/lastfm_data/raw/acousticbrainz_local_metadata"
)

display(acousticbrainz_local_df.limit(10))

# COMMAND ----------

acousticbrainz_local_df.printSchema()

display(
    acousticbrainz_local_df
    .groupBy("extraction_status")
    .count()
)

# COMMAND ----------

print("Total records:", acousticbrainz_local_df.count())

print(
    "Unique MBIDs:",
    acousticbrainz_local_df
    .select("track_mbid")
    .distinct()
    .count()
)

# COMMAND ----------

#Combining both metadata

acousticbrainz_existing_df = spark.table(
    "musicdiscovery.data_ingestion.acousticbrainz_track_metadata"
)

acousticbrainz_combined_df = acousticbrainz_existing_df.unionByName(
    acousticbrainz_local_df
)

# COMMAND ----------

successful_df = (
    acousticbrainz_combined_df
    .filter(F.col("extraction_status") == "success")
    .dropDuplicates(["track_mbid"])
)

unsuccessful_df = (
    acousticbrainz_combined_df
    .filter(F.col("extraction_status") != "success")
    .join(
        successful_df.select("track_mbid"),
        on="track_mbid",
        how="left_anti"
    )
    .dropDuplicates(["track_mbid"])
)

acousticbrainz_final_df = successful_df.unionByName(
    unsuccessful_df
)

# COMMAND ----------

display(
    acousticbrainz_final_df
    .groupBy("extraction_status")
    .count()
)

# COMMAND ----------

display(
    acousticbrainz_final_df.agg(
        F.count("*").alias("total_records"),
        F.countDistinct("track_mbid").alias("unique_mbids"),
        F.count(
            F.when(F.col("bpm") > 0, 1)
        ).alias("valid_bpm"),
        F.round(
            F.avg("bpm"), 2
        ).alias("average_bpm"),
        F.min("bpm").alias("min_bpm"),
        F.max("bpm").alias("max_bpm")
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC # Save Consolidated Metadata

# COMMAND ----------

ACOUSTICBRAINZ_FINAL_TABLE = "musicdiscovery.data_ingestion.acousticbrainz_track_metadata_consolidated"

acousticbrainz_final_df.write \
    .format("delta") \
    .mode("overwrite") \
    .saveAsTable(ACOUSTICBRAINZ_FINAL_TABLE)

# COMMAND ----------

display(
    acousticbrainz_final_df
    .groupBy("extraction_status")
    .count()
)