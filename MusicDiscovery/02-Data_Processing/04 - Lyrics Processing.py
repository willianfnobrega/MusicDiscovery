# Databricks notebook source
# MAGIC %md
# MAGIC # 01 - Data Loading
# MAGIC     In this notebook we work processing the lyrics we imported from the LRCLIB database.

# COMMAND ----------

# MAGIC %pip install transformers torch

# COMMAND ----------

# MAGIC %pip install vaderSentiment

# COMMAND ----------

# MAGIC %pip install langdetect

# COMMAND ----------

from pyspark.sql import functions as F
from langdetect import detect, DetectorFactory
from langdetect.lang_detect_exception import LangDetectException
from pyspark.sql.types import StringType

import time

# COMMAND ----------

lyrics_df = spark.table(
    "musicdiscovery.data_ingestion.lrclib_track_metadata"
)

lyrics_df.printSchema()

print("Total records:", lyrics_df.count())

# COMMAND ----------

# MAGIC %md
# MAGIC # 02 - Text Cleaning

# COMMAND ----------

#Removing timestamps

lyrics_clean_df = lyrics_df.withColumn(
    "clean_lyrics",
    F.regexp_replace(
        "plain_lyrics",
        r"\[\d{1,3}:\d{2}(?:\.\d+)?\]",
        ""
    )
)

# COMMAND ----------

#Removing annotations, such as [Chorus], [Verse 1]...

lyrics_clean_df = lyrics_clean_df.withColumn(
    "clean_lyrics",
    F.regexp_replace(
        "clean_lyrics",
        r"(?im)^[ \t]*\[(Intro|Verse|Chorus|Bridge|Outro|Pre-Chorus)( \d+)?\][ \t]*$",
        ""
    )
)

# COMMAND ----------

# Removing useless whitespace

lyrics_clean_df = lyrics_clean_df.withColumn(
    "clean_lyrics",
    F.trim(
        F.regexp_replace("clean_lyrics", r"[ \t]+", " ")
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC # 03 - Language Detection

# COMMAND ----------

def detect_language(text):

    DetectorFactory.seed = 0

    if text is None or text.strip() == "":
        return None

    try:
        return detect(text)

    except LangDetectException:
        return None

# COMMAND ----------

#Detecting the languages

language_udf = F.udf(detect_language, StringType())

lyrics_clean_df = lyrics_clean_df.withColumn(
    "language",
    language_udf("clean_lyrics")
)

# COMMAND ----------

# Language distribution

language_distribution_df = (
    lyrics_clean_df
    .groupBy("language")
    .count()
    .orderBy(F.desc("count"))
)

display(language_distribution_df)

# COMMAND ----------

lyrics_clean_df.write \
    .format("delta") \
    .mode("overwrite") \
    .saveAsTable("musicdiscovery.data_processing.lyrics_language_silver")

# COMMAND ----------

# MAGIC %md
# MAGIC # 04 - Sentiment Analysis
# MAGIC     We are using VADER to evaluate the sentiment in english lyrics.

# COMMAND ----------

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# COMMAND ----------

lyrics_clean_df = spark.table(
    "musicdiscovery.data_processing.lyrics_language_silver"
)

# COMMAND ----------

analyzer = SentimentIntensityAnalyzer()

def calculate_sentiment(text, language):

    if language != "en" or not text or not text.strip():
        return None

    scores = analyzer.polarity_scores(text)

    return (
        scores["pos"],
        scores["neg"],
        scores["neu"],
        scores["compound"]
    )

# COMMAND ----------

sentiment_udf = F.udf(
    calculate_sentiment,
    "struct<positive:double, negative:double, neutral:double, compound:double>"
)

# COMMAND ----------

lyrics_sentiment_df = lyrics_clean_df.withColumn(
    "sentiment",
    sentiment_udf("clean_lyrics", "language")
)

# COMMAND ----------

lyrics_clean_df.printSchema()

print("Total records:", lyrics_clean_df.count())

# COMMAND ----------

lyrics_sentiment_df.write \
    .format("delta") \
    .mode("overwrite") \
    .saveAsTable(
        "musicdiscovery.data_processing.lyrics_sentiment_silver"
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ## Sentiment score validation

# COMMAND ----------

lyrics_sentiment_df = spark.table(
    "musicdiscovery.data_processing.lyrics_sentiment_silver"
)

# COMMAND ----------

lyrics_sentiment_df.printSchema()

# COMMAND ----------

lyrics_sentiment_df = lyrics_sentiment_df.select(
    "*",
    "sentiment.positive",
    "sentiment.negative",
    "sentiment.neutral",
    "sentiment.compound"
).drop("sentiment")

# COMMAND ----------

#Score distribution

sentiment_distribution_df = (
    lyrics_sentiment_df
    .withColumn(
        "sentiment_category",
        F.when(F.col("compound").isNull(), "Unavailable")
        .when(F.col("compound") <= -0.9, "Very Negative")
        .when(F.col("compound") < -0.05, "Negative")
        .when(F.col("compound") <= 0.05, "Neutral")
        .when(F.col("compound") < 0.9, "Positive")
        .otherwise("Very Positive")
    )
    .groupBy("sentiment_category")
    .count()
)

display(sentiment_distribution_df)

# COMMAND ----------

# MAGIC %md
# MAGIC # 05 - Emotion Classification
# MAGIC     We will use DistilRoberta model to complement VADER review and get emotional classification from the lyrics

# COMMAND ----------

from transformers import pipeline

emotion_classifier = pipeline(
    "text-classification",
    model="j-hartmann/emotion-english-distilroberta-base",
    top_k=None
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Model testing

# COMMAND ----------

emotion_classifier("I feel lonely and miss you every day.")

# COMMAND ----------

emotion_classifier("I am so happy to be alive today!")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Sample testing

# COMMAND ----------

lyrics_sentiment_df = spark.table(
    "musicdiscovery.data_processing.lyrics_sentiment_silver"
)

test_lyrics = (
    lyrics_sentiment_df
    .filter(F.col("language") == "en")
    .select("clean_lyrics")
    .limit(100)
    .collect()
)

# COMMAND ----------

texts = [row["clean_lyrics"] for row in test_lyrics]

start_time = time.time()

emotion_results = emotion_classifier(
    texts,
    truncation=True,
    max_length=512,
    batch_size=8
)

elapsed_time = time.time() - start_time

# COMMAND ----------

# Performance review

print("Lyrics processed:", len(emotion_results))

print("Execution time (seconds):", round(elapsed_time, 2))

lyrics_per_second = len(emotion_results) / elapsed_time

print("Lyrics per second:", round(lyrics_per_second, 2))

estimated_hours = 355797 / lyrics_per_second / 3600

print("Estimated total hours:", round(estimated_hours, 2))

# COMMAND ----------

emotion_results[0]

# COMMAND ----------

# MAGIC %md
# MAGIC ## Export it to run it locally in my laptop, due to computational limitations of DBT

# COMMAND ----------

test_df = spark.createDataFrame(test_lyrics)

test_df.write \
    .mode("overwrite") \
    .parquet(
        "/Volumes/musicdiscovery/data_ingestion/lastfm_data/raw/emotion_test"
    )

# COMMAND ----------

emotion_input_df = (
    lyrics_sentiment_df
    .filter(F.col("language") == "en")
    .select("lyrics_id", "clean_lyrics")
    .dropDuplicates()
)

print("Lyrics to process:", emotion_input_df.count())

# COMMAND ----------

emotion_input_df.write \
    .mode("overwrite") \
    .parquet(
        "/Volumes/musicdiscovery/data_ingestion/lastfm_data/processed/emotion_input"
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ## Load the emotion features

# COMMAND ----------

from pyspark.sql import functions as F

# COMMAND ----------

emotion_df = spark.read.parquet(
    "/Volumes/musicdiscovery/data_ingestion/lastfm_data/processed/emotion_results"
)

# COMMAND ----------

display(
    emotion_df.agg(
        F.count("*").alias("total_records"),
        F.countDistinct("lyrics_id").alias("distinct_lyrics"),
        F.count("emotion_joy").alias("successful_predictions")
    )
)

# COMMAND ----------

display(emotion_df.limit(5))

# COMMAND ----------

emotion_columns = [
    "emotion_anger",
    "emotion_disgust",
    "emotion_fear",
    "emotion_joy",
    "emotion_neutral",
    "emotion_sadness",
    "emotion_surprise"
]

display(emotion_df.select(emotion_columns).summary())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Feature Consolidation
# MAGIC To consolidate the VADER and Roberta analysis

# COMMAND ----------

#Loading sentiment features
sentiment_df = spark.table(
    "musicdiscovery.data_processing.lyrics_sentiment_silver"
).select(
    "lyrics_id",
    "artist_name",
    "track_name",
    "language",
    "sentiment.*"
)

# COMMAND ----------

lyrics_features_df = sentiment_df.join(
    emotion_df,
    on="lyrics_id",
    how="left"
)

# COMMAND ----------

display(
    lyrics_features_df.agg(
        F.count("*").alias("total_tracks"),
        F.countDistinct("lyrics_id").alias("distinct_lyrics"),
        F.count("compound").alias("tracks_with_sentiment"),
        F.count("emotion_joy").alias("tracks_with_emotions")
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Saving Lyrics Features

# COMMAND ----------

lyrics_features_df.write \
    .format("delta") \
    .mode("overwrite") \
    .saveAsTable(
        "musicdiscovery.data_processing.lyrics_features_silver"
    )