# Databricks notebook source
# MAGIC %md
# MAGIC # 1 - Importing the LRCLIB Database
# MAGIC
# MAGIC This database has the lyrics for many different songs to be used in our matrix.

# COMMAND ----------

import gzip
import shutil
import os

LRCLIB_PATH = "/Volumes/musicdiscovery/data_ingestion/lastfm_data/raw/lrclib"

compressed_file = LRCLIB_PATH + "/lrclib-db-dump-classic-20261212T131152Z.sqlite3.gz"

database_file = LRCLIB_PATH + "/lrclib.sqlite3"

if os.path.exists(database_file):

    print("Database already decompressed. Skipping.")

else:

    with gzip.open(compressed_file, "rb") as source:
        with open(database_file, "wb") as output:
            shutil.copyfileobj(source, output)

    print("Decompression completed.")

# COMMAND ----------

import sqlite3
from pyspark.sql import functions as F

# COMMAND ----------

# MAGIC %md
# MAGIC # 2 - Quick review

# COMMAND ----------

display(dbutils.fs.ls(LRCLIB_PATH))

# COMMAND ----------

database_file = "/Volumes/musicdiscovery/data_ingestion/lastfm_data/raw/lrclib/lrclib.sqlite3"

connection = sqlite3.connect(
    f"file:{database_file}?mode=ro",
    uri=True
)

cursor = connection.cursor()

# COMMAND ----------

#Identifying available tables

cursor.execute("""
    SELECT name
    FROM sqlite_master
    WHERE type = 'table'
""")

tables = cursor.fetchall()

display(tables)

# COMMAND ----------

# MAGIC %md
# MAGIC # 3 - SQLite to Parquet Conversion
# MAGIC
# MAGIC We will convert the database to parquet so we can improve compatibility and efficiency when processing and running queries.

# COMMAND ----------

import sqlite3
import pandas as pd
import os
import shutil

LRCLIB_PATH = "/Volumes/musicdiscovery/data_ingestion/lastfm_data/raw/lrclib"

database_file = LRCLIB_PATH + "/lrclib.sqlite3"

connection = sqlite3.connect(
    f"file:{database_file}?mode=ro",
    uri=True
)

# COMMAND ----------

tracks_query = """
SELECT
    artist_name,
    name AS track_name,
    last_lyrics_id AS lyrics_id
FROM tracks NOT INDEXED
WHERE last_lyrics_id IS NOT NULL
    AND artist_name IS NOT NULL
    AND name IS NOT NULL
"""

# COMMAND ----------

tracks_path = LRCLIB_PATH + "/tracks.parquet"

os.makedirs(tracks_path)

total_records = 0

for i, batch in enumerate(
    pd.read_sql_query(
        tracks_query,
        connection,
        chunksize=100000
    )
):

    batch.to_parquet("/tmp/tracks_batch.parquet", index=False)

    shutil.copyfile(
        "/tmp/tracks_batch.parquet",
        f"{tracks_path}/batch_{i}.parquet"
    )

    total_records += len(batch)

    print("Records converted:", total_records)

print("Tracks conversion completed.")

# COMMAND ----------

lyrics_query = """
SELECT
    id AS lyrics_id,
    plain_lyrics
FROM lyrics NOT INDEXED
WHERE plain_lyrics IS NOT NULL
    AND TRIM(plain_lyrics) != ''
    AND instrumental = 0
"""

# COMMAND ----------

lyrics_path = LRCLIB_PATH + "/lyrics.parquet"

os.makedirs(lyrics_path)

total_records = 0

for i, batch in enumerate(
    pd.read_sql_query(
        lyrics_query,
        connection,
        chunksize=50000
    )
):

    batch.to_parquet("/tmp/lyrics_batch.parquet", index=False)

    shutil.copyfile(
        "/tmp/lyrics_batch.parquet",
        f"{lyrics_path}/batch_{i}.parquet"
    )

    total_records += len(batch)

    print("Records converted:", total_records)

print("Lyrics conversion completed.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Validation

# COMMAND ----------

tracks_df = spark.read.parquet(tracks_path)

lyrics_df = spark.read.parquet(lyrics_path)

# COMMAND ----------

tracks_df.printSchema()
lyrics_df.printSchema()

# COMMAND ----------

# MAGIC %md
# MAGIC # 3.1 - Integration

# COMMAND ----------

eligible_tracks_df = spark.table(
    "musicdiscovery.data_ingestion.eligible_tracks"
).select("artist_name", "track_name")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Normalization

# COMMAND ----------

#name normalization

eligible_tracks_df = (
    eligible_tracks_df
    .withColumn("artist_key", F.lower(F.trim("artist_name")))
    .withColumn("track_key", F.lower(F.trim("track_name")))
)

tracks_df = (
    tracks_df
    .withColumn("artist_key", F.lower(F.trim("artist_name")))
    .withColumn("track_key", F.lower(F.trim("track_name")))
)

# COMMAND ----------

# MAGIC %md
# MAGIC # 04 - Tracks matching
# MAGIC
# MAGIC We will match the lyrics dataset with our other datasets

# COMMAND ----------

# Matching eligible tracks

matched_tracks_df = eligible_tracks_df.join(
    tracks_df.select(
        "artist_key",
        "track_key",
        "lyrics_id"
    ),
    on=["artist_key", "track_key"],
    how="inner"
)

display(matched_tracks_df.limit(10))

# COMMAND ----------

# Integrating lyrics

lrclib_metadata_df = matched_tracks_df.join(
    lyrics_df,
    on="lyrics_id",
    how="inner"
).select(
    "artist_name",
    "track_name",
    "lyrics_id",
    "plain_lyrics"
)

# COMMAND ----------

# Data coverage

total_tracks = eligible_tracks_df.count()

matched_tracks = (
    lrclib_metadata_df
    .select("artist_name", "track_name")
    .distinct()
    .count()
)

coverage = matched_tracks / total_tracks * 100

print("Total eligible tracks:", total_tracks)
print("Tracks with lyrics:", matched_tracks)
print("Tracks without lyrics:", total_tracks - matched_tracks)
print("Coverage (%):", round(coverage, 2))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Duplicate Handling

# COMMAND ----------

total_records = lrclib_metadata_df.count()

print("Total records:", total_records)
print("Unique tracks:", matched_tracks)
print("Additional records:", total_records - matched_tracks)

# COMMAND ----------

lrclib_unique_df = (
    lrclib_metadata_df
    .groupBy("artist_name", "track_name")
    .agg(F.min("lyrics_id").alias("lyrics_id"))
)

# COMMAND ----------

lrclib_final_df = lrclib_unique_df.join(
    lyrics_df,
    on="lyrics_id",
    how="inner"
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Validation

# COMMAND ----------

print("Total records:", lrclib_final_df.count())

print(
    "Unique tracks:",
    lrclib_final_df
    .select("artist_name", "track_name")
    .distinct()
    .count()
)

# COMMAND ----------

# MAGIC %md
# MAGIC # 05 -  Data Storage

# COMMAND ----------

lrclib_final_df.write \
    .format("delta") \
    .mode("overwrite") \
    .saveAsTable("musicdiscovery.data_ingestion.lrclib_track_metadata")

# COMMAND ----------

lrclib_df = spark.table(
    "musicdiscovery.data_ingestion.lrclib_track_metadata"
)

lrclib_df.printSchema()

print("Total records:", lrclib_df.count())