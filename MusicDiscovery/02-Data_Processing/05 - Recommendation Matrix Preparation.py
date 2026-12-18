# Databricks notebook source
# MAGIC %md
# MAGIC # 01 - Setup

# COMMAND ----------

from pyspark.sql import functions as F
from datetime import timedelta

# COMMAND ----------

# Unity Catalog configuration
CATALOG = "musicdiscovery"
SOURCE_SCHEMA = "data_ingestion"
TARGET_SCHEMA = "data_processing"

# Source table
LISTENING_TABLE = "musicdiscovery.data_processing.listening_history_silver"

#Ratios
TRAIN_RATIO = 0.70
TEST_RATIO = 0.30

# Target tables
TRAIN_TABLE = f"{CATALOG}.{TARGET_SCHEMA}.listening_train"
TEST_TABLE = f"{CATALOG}.{TARGET_SCHEMA}.listening_test"

USER_ITEM_TABLE = f"{CATALOG}.{TARGET_SCHEMA}.user_item_matrix"
ITEM_FEATURE_TABLE = f"{CATALOG}.{TARGET_SCHEMA}.item_feature_matrix"
USER_PROFILE_TABLE = f"{CATALOG}.{TARGET_SCHEMA}.user_profiles"

# COMMAND ----------

# MAGIC %md
# MAGIC # 02 - Data Loading

# COMMAND ----------

# MAGIC %md
# MAGIC ## 02.01 - Data Processing

# COMMAND ----------

listening_df = spark.table(
    "musicdiscovery.data_processing.listening_history_silver"
)

lastfm_df = spark.table(
    "musicdiscovery.data_processing.lastfm_metadata_silver"
)

acousticbrainz_df = spark.table(
    "musicdiscovery.data_processing.acousticbrainz_metadata_silver"
)

genre_df = spark.table(
    "musicdiscovery.data_processing.genre_metadata_silver"
)

# COMMAND ----------

# Convert timestamp data type
listening_df = listening_df.withColumn(
    "timestamp",
    F.to_timestamp("timestamp")
)

# Observation period
date_range = listening_df.agg(
    F.min("timestamp").alias("start_date"),
    F.max("timestamp").alias("end_date")
).first()

start_date = date_range["start_date"]
end_date = date_range["end_date"]

# COMMAND ----------

print("Start date:", start_date)
print("End date:", end_date)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 02.02 - Yearly Distribution

# COMMAND ----------

total_count = listening_df.count()

yearly_distribution_df = (
    listening_df
    .groupBy(F.year("timestamp").alias("year"))
    .agg(F.count("*").alias("total_plays"))
    .withColumn(
        "percentage",
        F.round(F.col("total_plays") / total_count * 100, 4)
    )
    .orderBy("year")
)

display(yearly_distribution_df)

# COMMAND ----------

# Restrict the observation period
valid_listening_df = listening_df.filter(
    F.year("timestamp").between(2005, 2009)
)

# Retrieve the corrected date range
date_range = valid_listening_df.agg(
    F.min("timestamp").alias("start_date"),
    F.max("timestamp").alias("end_date")
).first()

start_date = date_range["start_date"]
end_date = date_range["end_date"]

# Recalculate the cutoff date
total_period = end_date - start_date
cutoff_date = start_date + (total_period * TRAIN_RATIO)

print("Start date:", start_date)
print("Cutoff date:", cutoff_date)
print("End date:", end_date)

# COMMAND ----------

# MAGIC %md
# MAGIC # 03 - Train-Test Split

# COMMAND ----------

# Apply the split to the corrected observation period
train_df = valid_listening_df.filter(
    F.col("timestamp") < cutoff_date
)

test_df = valid_listening_df.filter(
    F.col("timestamp") >= cutoff_date
)

# COMMAND ----------

#Brief summary

train_count = train_df.count()
test_count = test_df.count()

total_count = train_count + test_count

display(spark.createDataFrame([
    (
        "Training",
        train_count,
        round(train_count / total_count * 100, 2)
    ),
    (
        "Testing",
        test_count,
        round(test_count / total_count * 100, 2)
    )
], ["Dataset", "Listening Events", "Percentage"]))

# COMMAND ----------

# MAGIC %md
# MAGIC # 04 - Training Data Preparation

# COMMAND ----------

# MAGIC %md
# MAGIC ## 04.01 - Data summary

# COMMAND ----------

# Calculate track statistics
train_tracks_df = (
    train_df
    .groupBy("artist_name", "track_name")
    .agg(
        F.count("*").alias("total_plays"),
        F.countDistinct("user_id").alias("unique_listeners")
    )
)

display(train_tracks_df.limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 04.02 - Filtering the data

# COMMAND ----------

# Keep tracks with more than one listening event
eligible_train_tracks_df = (
    train_tracks_df
    .filter(F.col("total_plays") > 1)
)

total_tracks = train_tracks_df.count()
eligible_tracks = eligible_train_tracks_df.count()
removed_tracks = total_tracks - eligible_tracks

print(f"Total training tracks: {total_tracks:,}")
print(f"Eligible tracks: {eligible_tracks:,}")
print(f"Removed tracks: {removed_tracks:,}")
print(f"Retained: {eligible_tracks / total_tracks * 100:.2f}%")

# COMMAND ----------

# MAGIC %md
# MAGIC # 05 - User-Item Matrix
# MAGIC Represents the interactions Users x Tracks
# MAGIC
# MAGIC We use the listening frequency as a form of feedback for the tracks as well.

# COMMAND ----------

# Here we work only with the tracks from the training set and with eligible data.
train_interactions_df = (
    train_df
    .join(
        eligible_train_tracks_df.select(
            "artist_name",
            "track_name"
        ),
        ["artist_name", "track_name"],
        "inner"
    )
)

# COMMAND ----------

# Calculate listening frequency per user and track
user_item_df = (
    train_interactions_df
    .groupBy(
        "user_id",
        "artist_name",
        "track_name"
    )
    .agg(
        F.count("*").alias("play_count")
    )
)

display(user_item_df.limit(10))

# COMMAND ----------

# Saving the matrix

USER_ITEM_TABLE = "musicdiscovery.data_processing.user_item_matrix"

# Store user-item interactions
user_item_df.write \
    .format("delta") \
    .mode("overwrite") \
    .saveAsTable(USER_ITEM_TABLE)

print("User-item matrix successfully stored.")

# COMMAND ----------

# Quick view

display(
    spark.table(USER_ITEM_TABLE)
    .agg(
        F.count("*").alias("total_interactions"),
        F.countDistinct("user_id").alias("unique_users"),
        F.countDistinct(
            "artist_name", "track_name"
        ).alias("unique_tracks")
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC # 06 - Item-Feature Matrix
# MAGIC Relationship between tracks and caracteristics

# COMMAND ----------

track_catalog_df = user_item_df.select(
    "artist_name",
    "track_name"
).distinct()

# COMMAND ----------

EXPORT_PATH = "/Volumes/musicdiscovery/data_ingestion/lastfm_data/raw/training_tracks"

eligible_train_tracks_df.write \
    .mode("overwrite") \
    .parquet(EXPORT_PATH)

# COMMAND ----------

lastfm_metadata_df = (
    spark.table("musicdiscovery.data_ingestion.lastfm_track_metadata")
    .filter(F.col("extraction_status") == "success")
    .select(
        "artist_name",
        "track_name",
        "album",
        "tags",
        F.expr("try_cast(duration AS DOUBLE) / 1000").alias("duration_seconds")
    )
    .dropDuplicates(["artist_name", "track_name"])
)

# COMMAND ----------

item_feature_df = track_catalog_df.join(
    lastfm_df,
    on=["artist_name", "track_name"],
    how="left"
)

display(item_feature_df.limit(10))

# COMMAND ----------

#LastFM validation
display(
    item_feature_df.agg(
        F.count("*").alias("total_tracks"),
        F.count("album").alias("tracks_with_album"),
        F.count("duration_seconds").alias("tracks_with_duration")
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## MusicBrainz Identifier Integration

# COMMAND ----------

max_count_df = track_mbids_df.groupBy(
    "artist_name", "track_name"
).agg(
    F.max("count").alias("count")
)

preferred_mbids_df = (
    track_mbids_df
    .join(max_count_df, ["artist_name", "track_name", "count"])
    .groupBy("artist_name", "track_name")
    .agg(F.min("track_mbid").alias("track_mbid"))
)

# COMMAND ----------

item_feature_df = item_feature_df.drop("track_mbid")

item_feature_df = item_feature_df.join(
    preferred_mbids_df,
    on=["artist_name", "track_name"],
    how="left"
)

# COMMAND ----------

display(
    item_feature_df.agg(
        F.count("*").alias("total_tracks"),
        F.count("track_mbid").alias("tracks_with_mbid"),
        F.countDistinct("track_mbid").alias("distinct_mbids")
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## AcousticBrainz Integration

# COMMAND ----------

item_feature_df = item_feature_df.join(
    acousticbrainz_df.select("track_mbid", "bpm"),
    on="track_mbid",
    how="left"
)

# COMMAND ----------

display(
    item_feature_df.agg(
        F.count("*").alias("total_tracks"),
        F.count("bpm").alias("tracks_with_bpm"),
        F.round(F.avg("bpm"), 2).alias("avg_bpm"),
        F.min("bpm").alias("min_bpm"),
        F.max("bpm").alias("max_bpm")
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## MusicBrainz Integration

# COMMAND ----------

training_genres_df = (
    item_feature_df
    .select("track_mbid")
    .dropna()
    .distinct()
    .join(genre_df, on="track_mbid", how="inner")
)

# COMMAND ----------

genre_distribution_df = (
    training_genres_df
    .groupBy("genre")
    .count()
    .orderBy(F.desc("count"))
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Genre Encoding

# COMMAND ----------

# Genre vocabulary

genres = [
    row["genre"]
    for row in genre_distribution_df.orderBy("genre").collect()
]

genre_vocabulary_df = spark.createDataFrame(
    [(genre, i) for i, genre in enumerate(genres)],
    ["genre", "genre_index"]
)

display(genre_vocabulary_df)

# COMMAND ----------

# Sparse encoding, we will keep only the "Yes" positions

genre_encoded_df = (
    training_genres_df
    .join(genre_vocabulary_df, on="genre")
    .groupBy("track_mbid")
    .agg(
        F.sort_array(
            F.collect_set("genre_index")
        ).alias("genre_indices")
    )
)

display(genre_encoded_df)

# COMMAND ----------

#Integrate genres
item_feature_df = item_feature_df.drop("genre_indices")

item_feature_df = item_feature_df.join(
    genre_encoded_df,
    on="track_mbid",
    how="left"
)

# COMMAND ----------

display(
    item_feature_df.agg(
        F.count("*").alias("total_tracks"),
        F.count("genre_indices").alias("tracks_with_genre"),
        F.round(
            F.avg(F.size("genre_indices")), 2
        ).alias("avg_genres_per_track")
    )
)

print("Genre vocabulary size:", len(genres))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Sentiment Feature Integration

# COMMAND ----------

#Loading

sentiment_df = spark.table(
    "musicdiscovery.data_processing.lyrics_sentiment_silver"
).select(
    "artist_name",
    "track_name",
    "lyrics_id",
    "language",
    "sentiment.*"
)

# COMMAND ----------

#Integrating sentiment features

item_feature_df = item_feature_df.drop(
    "lyrics_id", "language",
    "positive", "negative", "neutral", "compound"
)

item_feature_df = item_feature_df.join(
    sentiment_df,
    on=["artist_name", "track_name"],
    how="left"
)

# COMMAND ----------

#Validation

display(
    item_feature_df.agg(
        F.count("*").alias("total_tracks"),
        F.count("lyrics_id").alias("tracks_with_lyrics"),
        F.count("compound").alias("tracks_with_sentiment"),
        F.round(F.avg("compound"), 4).alias("avg_compound")
    )
)

# COMMAND ----------

item_feature_df.write \
    .format("delta") \
    .mode("overwrite") \
    .saveAsTable(
        "musicdiscovery.data_processing.item_features_intermediate"
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ## Emotion Feature Integration

# COMMAND ----------

#Loading 

emotion_columns = [
    "emotion_anger",
    "emotion_disgust",
    "emotion_fear",
    "emotion_joy",
    "emotion_neutral",
    "emotion_sadness",
    "emotion_surprise"
]

emotion_df = spark.table(
    "musicdiscovery.data_processing.lyrics_features_silver"
).select(
    "lyrics_id",
    *emotion_columns
).distinct()

# COMMAND ----------

# Integrating features

item_feature_df = spark.table(
    "musicdiscovery.data_processing.item_features_intermediate"
)

item_feature_df = item_feature_df.join(
    emotion_df,
    on="lyrics_id",
    how="left"
)

# COMMAND ----------

display(
    item_feature_df.agg(
        F.count("*").alias("total_tracks"),
        F.count("album").alias("tracks_with_album"),
        F.count("duration_seconds").alias("tracks_with_duration"),
        F.count("bpm").alias("tracks_with_bpm"),
        F.count("genre_indices").alias("tracks_with_genre"),
        F.count("compound").alias("tracks_with_sentiment"),
        F.count("emotion_joy").alias("tracks_with_emotions")
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Saving Consolidated Item Features

# COMMAND ----------

item_feature_df.write \
    .format("delta") \
    .mode("overwrite") \
    .saveAsTable(
        "musicdiscovery.data_processing.item_features_silver"
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ## BPM and Duration Normalization
# MAGIC
# MAGIC Using the formula: x = (x-xmin) / (xmax - xmin)

# COMMAND ----------

numerical_columns = ["bpm", "duration_seconds"]

for column in numerical_columns:

    stats = item_feature_df.agg(
        F.min(column).alias("min"),
        F.max(column).alias("max")
    ).first()

    item_feature_df = item_feature_df.withColumn(
        f"{column}_normalized",
        (F.col(column) - stats["min"]) /
        (stats["max"] - stats["min"])
    )

# COMMAND ----------

display(
    item_feature_df.select(
        "bpm_normalized",
        "duration_seconds_normalized"
    ).summary("min", "max")
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Feature Vector Preparation
# MAGIC Preparing the features for cosine similarity

# COMMAND ----------

numerical_features = [
    "bpm_normalized",
    "duration_seconds_normalized",
    "positive",
    "negative",
    "neutral",
    "compound",
    "emotion_anger",
    "emotion_disgust",
    "emotion_fear",
    "emotion_joy",
    "emotion_neutral",
    "emotion_sadness",
    "emotion_surprise"
]

item_feature_df = item_feature_df.withColumn(
    "numerical_vector",
    F.array(*[
        F.coalesce(F.col(c).cast("double"), F.lit(0.0))
        for c in numerical_features
    ])
)

# COMMAND ----------

display(
    item_feature_df.select(
        "artist_name",
        "track_name",
        "album",
        "numerical_vector",
        "genre_indices"
    ).limit(5)
)

# COMMAND ----------

item_feature_df.write \
    .format("delta") \
    .mode("overwrite") \
    .saveAsTable(
        "musicdiscovery.data_processing.item_features_final"
    )

# COMMAND ----------

genre_vocabulary_df.write \
    .format("delta") \
    .mode("overwrite") \
    .saveAsTable(
        "musicdiscovery.data_processing.genre_vocabulary"
    )

# COMMAND ----------

