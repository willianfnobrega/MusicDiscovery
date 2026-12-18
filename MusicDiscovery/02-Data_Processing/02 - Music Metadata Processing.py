# Databricks notebook source
# MAGIC %md
# MAGIC # 01 - Data Loading
# MAGIC
# MAGIC     For this notebook we work with the metadata from lastfm and AcousticBrainz for processing.

# COMMAND ----------

from pyspark.sql import functions as F

# COMMAND ----------

lastfm_df = spark.table(
    "musicdiscovery.data_ingestion.lastfm_track_metadata_consolidated"
)

acousticbrainz_df = spark.table(
    "musicdiscovery.data_ingestion.acousticbrainz_track_metadata_consolidated"
)

# COMMAND ----------

# MAGIC %md
# MAGIC # 02 - Data Assesment

# COMMAND ----------

# LastFM Assesment
display(
    lastfm_df.agg(
        F.count("*").alias("total_records"),
        F.count("album").alias("album_count"),
        F.countDistinct("album").alias("distinct_albums"),
        F.count("duration").alias("duration_count"),
        F.count("duration").alias("durations")
    )
)

# COMMAND ----------

# AcousticBrainz Assesment

display(
    acousticbrainz_df.agg(
        F.count("*").alias("total_records"),
        F.count("bpm").alias("bpm_count"),
        F.min("bpm").alias("min_bpm"),
        F.max("bpm").alias("max_bpm"),
    )
)

# COMMAND ----------

# Keep only the successful extractions

acousticbrainz_clean_df = (
    acousticbrainz_df
    .filter(F.col("extraction_status") == "success")
    .filter(F.col("bpm") > 0)
    .select("track_mbid", "bpm")
)

print("Valid records:", acousticbrainz_clean_df.count())

# COMMAND ----------

# LastFM Assesment

lastfm_clean_df = (
    lastfm_df
    .filter(F.col("extraction_status") == "success")
    .select("artist_name", "track_name", "album", "duration")
)

# COMMAND ----------

# Clean album names
lastfm_clean_df = lastfm_clean_df.withColumn(
    "album",
    F.when(F.trim("album") == "", None)
    .otherwise(F.trim("album"))
)

# COMMAND ----------

# Clean track duration
lastfm_clean_df = lastfm_clean_df.withColumn(
    "duration_seconds",
    F.expr("try_cast(duration AS DOUBLE)") / 1000
)

# COMMAND ----------

lastfm_clean_df = lastfm_clean_df.withColumn(
    "duration_seconds",
    F.when(F.col("duration_seconds") > 0,
           F.col("duration_seconds"))
    .otherwise(None)
).drop("duration")

# COMMAND ----------

# Validation

display(
    lastfm_clean_df.agg(
        F.count("*").alias("total_records"),
        F.count("album").alias("valid_albums"),
        F.count("duration_seconds").alias("valid_durations"),
        F.min("duration_seconds").alias("min_duration"),
        F.max("duration_seconds").alias("max_duration"),
        F.round(F.avg("duration_seconds"), 2).alias("mean_duration"),
        F.round(F.stddev("duration_seconds"), 2).alias("stddev_duration")
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Error with the duration
# MAGIC Clearly a distortion happened, below we deal with it.

# COMMAND ----------

duration_distribution_df = (
    lastfm_clean_df
    .withColumn(
        "duration_range",
        F.when(F.col("duration_seconds").isNull(), "Missing")
        .when(F.col("duration_seconds") < 10, "Under 10 seconds")
        .when(F.col("duration_seconds") < 60, "10 to 59 seconds")
        .when(F.col("duration_seconds") < 300, "1 to 5 minutes")
        .when(F.col("duration_seconds") < 600, "5 to 10 minutes")
        .when(F.col("duration_seconds") < 1800, "10 to 30 minutes")
        .when(F.col("duration_seconds") < 3600, "30 to 60 minutes")
        .otherwise("1 hour or more")
    )
    .groupBy("duration_range")
    .count()
)

display(duration_distribution_df)

# COMMAND ----------

display(
    duration_check_df
    .filter(F.col("duration_seconds").between(1, 10))
    .orderBy("duration_seconds")
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Outlier treatment
# MAGIC
# MAGIC We do not want to remove the songs, but only the invalid information.

# COMMAND ----------

lastfm_clean_df = lastfm_clean_df.withColumn(
    "duration_seconds",
    F.when(
        F.col("duration_seconds").between(30, 1800),
        F.col("duration_seconds")
    ).otherwise(None)
)

# COMMAND ----------

# Validation

display(
    lastfm_clean_df.agg(
        F.count("*").alias("total_records"),
        F.count("duration_seconds").alias("valid_durations"),
        F.min("duration_seconds").alias("min_duration"),
        F.max("duration_seconds").alias("max_duration"),
        F.round(F.avg("duration_seconds"), 2).alias("mean_duration"),
        F.round(F.stddev("duration_seconds"), 2).alias("stddev_duration")
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC # 03 - Data Storage

# COMMAND ----------

lastfm_clean_df.write \
    .format("delta") \
    .mode("overwrite") \
    .saveAsTable("musicdiscovery.data_processing.lastfm_metadata_silver")

# COMMAND ----------

acousticbrainz_clean_df.write \
    .format("delta") \
    .mode("overwrite") \
    .saveAsTable("musicdiscovery.data_processing.acousticbrainz_metadata_silver")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Validation

# COMMAND ----------

print("Last.fm records:", spark.table(
    "musicdiscovery.data_processing.lastfm_metadata_silver"
).count())

print("AcousticBrainz records:", spark.table(
    "musicdiscovery.data_processing.acousticbrainz_metadata_silver"
).count())

# COMMAND ----------

