# Databricks notebook source
# MAGIC %md
# MAGIC # 1- Project configuration

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1.1 - Imports

# COMMAND ----------

import requests
import time

from pyspark.sql import functions as F
from delta.tables import DeltaTable

import tarfile
import shutil
import os


# COMMAND ----------

# MAGIC %md
# MAGIC ## 1.2 - Configuration

# COMMAND ----------

# Unity Catalog
CATALOG = "musicdiscovery"
SCHEMA = "data_ingestion"

# MusicBrainz API
MUSICBRAINZ_API_URL = "https://musicbrainz.org/ws/2/"

MUSICBRAINZ_USER_AGENT = (
    "MusicDiscoveryRecommender/1.0 "
    "musicdiscovery.ra@gmail.com"
)

# Request settings
REQUEST_DELAY = 1.1
MAX_RETRIES = 3
RETRY_DELAY = 5

# Batch settings
BATCH_SIZE = 100
MAX_BATCHES = 5

# Tables
#Reusing the table from previous notebook.
ELIGIBLE_TRACKS_TABLE = f"{CATALOG}.{SCHEMA}.eligible_tracks" 
METADATA_TABLE = f"{CATALOG}.{SCHEMA}.musicbrainz_track_metadata"

# COMMAND ----------

display(spark.sql(f"SHOW TABLES IN {CATALOG}.{SCHEMA}"))

# COMMAND ----------

import requests

url = "https://data.metabrainz.org/pub/musicbrainz/data/fullexport/"

response = requests.get(url, timeout=30)

print("Status code:", response.status_code)

# COMMAND ----------

# MAGIC %md
# MAGIC # 2 - Loading eligible tracks

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2.1 - Load tables

# COMMAND ----------

eligible_tracks_df = spark.table(ELIGIBLE_TRACKS_TABLE)

listening_df = spark.table(
    f"{CATALOG}.{SCHEMA}.listening_history_bronze"
)

# COMMAND ----------

MUSICBRAINZ_PATH = "/Volumes/musicdiscovery/data_ingestion/lastfm_data/raw/musicbrainz"

display(dbutils.fs.ls(MUSICBRAINZ_PATH))

# COMMAND ----------

recording_df = spark.read.csv(
    MUSICBRAINZ_PATH + "/recording",
    sep="\t",
    header=False,
    quote=""
)

recording_df = recording_df.select(
    F.col("_c0").alias("recording_id"),
    F.col("_c1").alias("track_mbid")
)

display(recording_df.limit(5))

# COMMAND ----------

recording_tag_df = spark.read.csv(
    MUSICBRAINZ_PATH + "/recording_tag",
    sep="\t",
    header=False,
    quote=""
)

recording_tag_df = recording_tag_df.select(
    F.col("_c0").alias("recording_id"),
    F.col("_c1").alias("tag_id"),
    F.col("_c2").cast("int").alias("tag_count")
)

display(recording_tag_df.limit(5))

# COMMAND ----------

tag_df = spark.read.csv(
    MUSICBRAINZ_PATH + "/tag",
    sep="\t",
    header=False,
    quote=""
)

tag_df = tag_df.select(
    F.col("_c0").alias("tag_id"),
    F.col("_c1").alias("tag_name")
)

display(tag_df.limit(5))

# COMMAND ----------

genre_df = spark.read.csv(
    MUSICBRAINZ_PATH + "/genre",
    sep="\t",
    header=False,
    quote=""
)

genre_df = genre_df.select(
    F.col("_c2").alias("genre")
)

display(genre_df.limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2.3 - MusicBrainz IDs

# COMMAND ----------

musicbrainz_tracks_df = (
    listening_df
    .select(
        "artist_name",
        "track_name",
        "artist_mbid",
        "track_mbid"
    )
    .distinct()
    .join(
        eligible_tracks_df,
        ["artist_name", "track_name"],
        "inner"
    )
)

display(musicbrainz_tracks_df.limit(10))

# COMMAND ----------

display(
    musicbrainz_tracks_df.agg(
        F.count("*").alias("total_records"),
        F.count("artist_mbid").alias("artist_mbid_available"),
        F.count("track_mbid").alias("track_mbid_available")
    )
)

# COMMAND ----------

conflicting_tracks_df = (
    musicbrainz_tracks_df
    .groupBy("artist_name", "track_name")
    .agg(
        F.countDistinct("track_mbid").alias("distinct_mbids")
    )
    .filter(F.col("distinct_mbids") > 1)
)

print(f"Tracks with conflicting MBIDs: {conflicting_tracks_df.count():,}")

display(conflicting_tracks_df.limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Duplicated MB IDs are identified

# COMMAND ----------

mbid_frequency_df = (
    listening_df
    .filter(F.col("track_mbid").isNotNull())
    .groupBy("artist_name", "track_name", "track_mbid")
    .agg(F.count("*").alias("mbid_frequency"))
)

display(mbid_frequency_df.limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2.4 - Choosing one unique MD id

# COMMAND ----------

#Choosing the most frequent

preferred_mbid_df = (
    mbid_frequency_df
    .groupBy("artist_name", "track_name")
    .agg(
        F.max_by("track_mbid", "mbid_frequency").alias("track_mbid")
    )
)

display(preferred_mbid_df.limit(10))

# COMMAND ----------

# Joining the preferred mbid with the eligible tracks. keeping also the ones without it.

musicbrainz_tracks_df = (
    eligible_tracks_df
    .join(
        preferred_mbid_df,
        ["artist_name", "track_name"],
        "left"
    )
)

display(musicbrainz_tracks_df.limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Quick validation

# COMMAND ----------

display(
    musicbrainz_tracks_df.agg(
        F.count("*").alias("total_tracks"),
        F.count("track_mbid").alias("tracks_with_mbid"),
        F.count(
            F.when(F.col("track_mbid").isNull(), 1)
        ).alias("tracks_without_mbid")
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC # 3 - Genre Extraction

# COMMAND ----------

#Removing useless tags
recording_tag_df = recording_tag_df.filter(
    F.col("tag_count") > 0
)

# COMMAND ----------

recording_genres_df = recording_df.join(
    recording_tag_df,
    on="recording_id",
    how="inner"
)

display(recording_genres_df.limit(5))

# COMMAND ----------

recording_genres_df = recording_genres_df.join(
    tag_df,
    on="tag_id",
    how="inner"
)

display(recording_genres_df.limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Filtering only tags with genres

# COMMAND ----------

recording_genres_df = recording_genres_df.join(
    genre_df,
    recording_genres_df["tag_name"] == genre_df["genre"],
    how="inner"
)

recording_genres_df = recording_genres_df.select(
    "track_mbid",
    "genre"
).dropDuplicates()

display(recording_genres_df.limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Gathering multiple genres rows into only single row, inside a set

# COMMAND ----------

musicbrainz_genres_df = (
    recording_genres_df
    .groupBy("track_mbid")
    .agg(F.collect_set("genre").alias("genres"))
)

display(musicbrainz_genres_df.limit(10))

# COMMAND ----------

print("Recordings with genres:", musicbrainz_genres_df.count())

print(
    "Distinct genres:",
    recording_genres_df.select("genre").distinct().count()
)

# COMMAND ----------

# MAGIC %md
# MAGIC # 4 - Saving the tables inside DBT

# COMMAND ----------

musicbrainz_genres_df.write \
    .format("delta") \
    .mode("overwrite") \
    .saveAsTable("musicdiscovery.data_ingestion.musicbrainz_genres")

# COMMAND ----------

display(
    spark.table("musicdiscovery.data_ingestion.musicbrainz_genres")
    .limit(10)
)

# COMMAND ----------

