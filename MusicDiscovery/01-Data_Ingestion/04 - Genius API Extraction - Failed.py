# Databricks notebook source
# MAGIC %md
# MAGIC # 1 - Import and config

# COMMAND ----------

import requests
import time
import unicodedata

from pyspark.sql import functions as F

# Unity Catalog
CATALOG = "musicdiscovery"
SCHEMA = "data_ingestion"

# Genius API
GENIUS_API_URL = "https://api.genius.com"

GENIUS_TOKEN = dbutils.secrets.get(
    scope="lastfmAPI",
    key="genius_api_token"
)

HEADERS = {
    "Authorization": f"Bearer {GENIUS_TOKEN}"
}

# COMMAND ----------

# Request settings
REQUEST_DELAY = 1
MAX_RETRIES = 3
RETRY_DELAY = 5

# Batch settings
BATCH_SIZE = 100

# Tables
ELIGIBLE_TRACKS_TABLE = f"{CATALOG}.{SCHEMA}.eligible_tracks"
METADATA_TABLE = f"{CATALOG}.{SCHEMA}.genius_track_metadata"

# COMMAND ----------

# MAGIC %md
# MAGIC # 2 - Extraction function

# COMMAND ----------

# Normalize text for song matching
def normalize_text(text):

    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if c.isalnum())



# COMMAND ----------


# API request with retry mechanism
def genius_request(endpoint, params=None):

    for attempt in range(MAX_RETRIES):

        try:
            response = requests.get(
                f"{GENIUS_API_URL}/{endpoint}",
                headers=HEADERS,
                params=params,
                timeout=30
            )

            response.raise_for_status()

            return response.json()["response"]

        except requests.RequestException as error:

            status = (
                error.response.status_code
                if error.response is not None
                else None
            )

            if status in [401, 403]:
                raise

            if attempt < MAX_RETRIES - 1:
                time.sleep(60 if status == 429 else RETRY_DELAY)

        finally:
            time.sleep(REQUEST_DELAY)

    return None



# COMMAND ----------


# Extract song metadata
def extract_genius_metadata(artist_name, track_name):

    result = {
        "artist_name": artist_name,
        "track_name": track_name,
        "genius_id": None,
        "language": None,
        "lyrics": None,
        "performance_credits": [],
        "extraction_status": "failed"
    }

    # Search for the song
    search_data = genius_request(
        "search",
        {"q": f"{artist_name} {track_name}"}
    )

    if search_data is None:
        return result

    # Identify the correct song
    song_id = None

    for hit in search_data["hits"]:

        song = hit["result"]

        if (
            normalize_text(song["title"]) == normalize_text(track_name)
            and normalize_text(song["primary_artist"]["name"])
            == normalize_text(artist_name)
        ):
            song_id = song["id"]
            break

    if song_id is None:
        result["extraction_status"] = "not_found"
        return result

    # Retrieve detailed metadata
    song_response = genius_request(f"songs/{song_id}")

    if song_response is None:
        return result

    song_data = song_response["song"]

    # Extract performance credits
    credits = []

    for performance in song_data.get("custom_performances", []):

        credits.append({
            "role": performance.get("label"),
            "artists": [
                artist["name"]
                for artist in performance.get("artists", [])
            ]
        })

    result.update({
        "genius_id": song_id,
        "language": song_data.get("language"),
        "lyrics": song_data.get("lyrics"),
        "performance_credits": credits,
        "extraction_status": "success"
    })

    return result

# COMMAND ----------

# MAGIC %md
# MAGIC # 3 - Prepare table for extraction

# COMMAND ----------

# Create metadata table
spark.sql(f"""
    CREATE TABLE IF NOT EXISTS {METADATA_TABLE} (
        artist_name STRING,
        track_name STRING,
        genius_id BIGINT,
        language STRING,
        lyrics STRING,
        performance_credits ARRAY<STRUCT<
            role: STRING,
            artists: ARRAY<STRING>
        >>,
        extraction_status STRING,
        extracted_at TIMESTAMP
    )
    USING DELTA
""")


# COMMAND ----------


# Load eligible tracks
eligible_df = spark.table(ELIGIBLE_TRACKS_TABLE)

# Identify already processed tracks
processed_df = (
    spark.table(METADATA_TABLE)
    .filter(F.col("extraction_status").isin("success", "not_found"))
    .select("artist_name", "track_name")
    .distinct()
)

# Identify pending tracks
pending_tracks_df = (
    eligible_df
    .join(
        processed_df,
        ["artist_name", "track_name"],
        "left_anti"
    )
    .orderBy(F.desc("total_plays"))
)

# Summary
print("Total eligible tracks:", eligible_df.count())
print("Already processed:", processed_df.count())
print("Pending tracks:", pending_tracks_df.count())

# COMMAND ----------

# MAGIC %md
# MAGIC # 4 - Extraction and Storage

# COMMAND ----------

# Extraction settings
MAX_TRACKS = 10000

pending_tracks = (
    pending_tracks_df
    .select("artist_name", "track_name")
    .limit(MAX_TRACKS)
    .collect()
)

total_tracks = len(pending_tracks)

successful = 0
not_found = 0
failed = 0

start_time = time.time()


# COMMAND ----------


# Define output schema
output_schema = """
    artist_name STRING,
    track_name STRING,
    genius_id BIGINT,
    language STRING,
    lyrics STRING,
    performance_credits ARRAY<STRUCT<
        role: STRING,
        artists: ARRAY<STRING>
    >>,
    extraction_status STRING
"""


# COMMAND ----------

from pyspark.sql import functions as F

EXPORT_PATH = "/Volumes/musicdiscovery/data_ingestion/lastfm_data/raw/genius_pending_tracks"

# Load existing data
eligible_df = spark.table(
    "musicdiscovery.data_ingestion.eligible_tracks"
)

processed_df = (
    spark.table("musicdiscovery.data_ingestion.genius_track_metadata")
    .filter(F.col("extraction_status").isin("success", "not_found"))
    .select("artist_name", "track_name")
    .distinct()
)

# Identify pending tracks
pending_tracks_df = (
    eligible_df
    .join(
        processed_df,
        ["artist_name", "track_name"],
        "left_anti"
    )
    .select("artist_name", "track_name", "total_plays")
)

# Export pending tracks
pending_tracks_df.write.mode("overwrite").parquet(EXPORT_PATH)

print("Pending tracks:", pending_tracks_df.count())
print("Export completed.")

# COMMAND ----------


# Batch extraction
for i in range(0, total_tracks, BATCH_SIZE):

    batch = pending_tracks[i:i + BATCH_SIZE]
    results = []

    for track in batch:

        result = extract_genius_metadata(
            track.artist_name,
            track.track_name
        )

        results.append(result)

        successful += int(result["extraction_status"] == "success")
        not_found += int(result["extraction_status"] == "not_found")
        failed += int(result["extraction_status"] == "failed")

    # Prepare batch for storage
    batch_df = (
        spark.createDataFrame(results, schema=output_schema)
        .withColumn("extracted_at", F.current_timestamp())
    )

    batch_df.createOrReplaceTempView("genius_batch")

    # Save results
    spark.sql(f"""
        MERGE INTO {METADATA_TABLE} AS target
        USING genius_batch AS source
        ON target.artist_name = source.artist_name
        AND target.track_name = source.track_name
        WHEN MATCHED THEN UPDATE SET *
        WHEN NOT MATCHED THEN INSERT *
    """)

    # Progress monitoring
    processed = min(i + BATCH_SIZE, total_tracks)
    elapsed = (time.time() - start_time) / 60

    print(
        f"Processed: {processed:,}/{total_tracks:,} | "
        f"Success: {successful:,} | "
        f"Not found: {not_found:,} | "
        f"Failed: {failed:,} | "
        f"Elapsed: {elapsed:.2f} min"
    )

print("Extraction completed.")

# COMMAND ----------

