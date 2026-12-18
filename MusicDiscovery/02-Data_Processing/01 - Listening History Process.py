# Databricks notebook source
# MAGIC %md
# MAGIC # 01 - Setup

# COMMAND ----------

from pyspark.sql import functions as F

# COMMAND ----------


# Unity Catalog
CATALOG = "musicdiscovery"
SOURCE_SCHEMA = "data_ingestion"
TARGET_SCHEMA = "data_processing"


# COMMAND ----------

# Table
SOURCE_TABLE = f"{CATALOG}.{SOURCE_SCHEMA}.listening_history_bronze"
TARGET_TABLE = f"{CATALOG}.{TARGET_SCHEMA}.listening_history_silver"


# COMMAND ----------

# Schema
spark.sql(f"""
    CREATE SCHEMA IF NOT EXISTS {CATALOG}.{TARGET_SCHEMA}
""")

# COMMAND ----------

# MAGIC %md
# MAGIC # 02 - Data Loading

# COMMAND ----------

# Load Bronze listening history
listening_df = spark.table(SOURCE_TABLE)

# Display the first 10 records
display(listening_df.limit(10))

# COMMAND ----------

# Inspect data structure
listening_df.printSchema()

# Dataset dimensions
print("Total records:", f"{listening_df.count():,}")
print("Total columns:", len(listening_df.columns))

# COMMAND ----------

# MAGIC %md
# MAGIC # 03 - Data Review

# COMMAND ----------

# MAGIC %md
# MAGIC ## 03.01 - Overview

# COMMAND ----------

display(
    listening_df.agg(
        F.count("*").alias("total_listening_events"),
        F.countDistinct("user_id").alias("unique_users"),
        F.countDistinct("artist_name").alias("unique_artists"),
        F.countDistinct(
            "artist_name", "track_name"
        ).alias("unique_tracks"),
        F.min("timestamp").alias("first_listening_event"),
        F.max("timestamp").alias("last_listening_event")
    )
)

# COMMAND ----------

summary = []

for column in listening_df.columns:

    summary.extend([
        F.count(column).alias(f"{column}_count"),
        F.countDistinct(column).alias(f"{column}_distinct")
    ])

stats = listening_df.agg(*summary).first()

results = [
    (
        column,
        stats[f"{column}_count"],
        stats[f"{column}_distinct"]
    )
    for column in listening_df.columns
]

display(
    spark.createDataFrame(
        results,
        ["Column", "Count", "Distinct"]
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC # 04 - Data Cleaning

# COMMAND ----------

# MAGIC %md
# MAGIC ## Missing Values Treatment

# COMMAND ----------

listening_clean_df = listening_df.dropna(
    subset=[
        "user_id",
        "timestamp",
        "artist_name",
        "track_name"
    ]
)

# COMMAND ----------

original_count = listening_df.count()
clean_count = listening_clean_df.count()

print("Original records:", original_count)
print("Clean records:", clean_count)
print("Removed records:", original_count - clean_count)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Dtype Conversion

# COMMAND ----------

listening_clean_df = listening_clean_df.withColumn(
    "timestamp",
    F.to_timestamp("timestamp")
)

# COMMAND ----------

listening_clean_df.printSchema()

# COMMAND ----------

#Check for conversion errors
invalid_timestamps = listening_clean_df.filter(
    F.col("timestamp").isNull()
).count()

print("Invalid timestamps:", invalid_timestamps)

# COMMAND ----------

total_count = listening_clean_df.count()

yearly_distribution_df = (
    listening_clean_df
    .groupBy(F.year("timestamp").alias("year"))
    .agg(F.count("*").alias("total_plays"))
    .withColumn(
        "percentage",
        F.round(F.col("total_plays") / total_count * 100, 2)
    )
    .orderBy("year")
)

display(yearly_distribution_df)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Outlier removal

# COMMAND ----------

listening_clean_df = listening_clean_df.filter(
    F.year("timestamp").between(2005, 2009)
)

# COMMAND ----------

display(
    listening_clean_df
    .groupBy(F.year("timestamp").alias("year"))
    .count()
    .orderBy("year")
)

# COMMAND ----------

print("Remaining records:", listening_clean_df.count())

# COMMAND ----------

total_records = listening_clean_df.count()

unique_records = listening_clean_df.distinct().count()

duplicate_records = total_records - unique_records

print("Total records:", total_records)
print("Unique records:", unique_records)
print("Duplicate records:", duplicate_records)

print("Duplicate percentage:",
      round(duplicate_records / total_records * 100, 2))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Duplicate Analysis

# COMMAND ----------

total_records = listening_clean_df.count()

unique_records = listening_clean_df.distinct().count()

duplicate_records = total_records - unique_records

print("Total records:", total_records)
print("Unique records:", unique_records)
print("Duplicate records:", duplicate_records)

print("Duplicate percentage:",
      round(duplicate_records / total_records * 100, 2))

# COMMAND ----------

#Removal

listening_clean_df = listening_clean_df.dropDuplicates()

print("Final records:", listening_clean_df.count())

# COMMAND ----------

# MAGIC %md
# MAGIC # 05 - Data Storage

# COMMAND ----------

listening_clean_df.write \
    .format("delta") \
    .mode("overwrite") \
    .saveAsTable("musicdiscovery.data_processing.listening_history_silver")

# COMMAND ----------

# Final Validation
listening_silver_df = spark.table(
    "musicdiscovery.data_processing.listening_history_silver"
)

print("Total records:", listening_silver_df.count())

listening_silver_df.printSchema()