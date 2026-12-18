# Databricks notebook source
# MAGIC %md
# MAGIC # 01 - Data Loading
# MAGIC     For this notebook we work exclusively processing the genre of the songs we collected from the musicbrainz database.

# COMMAND ----------

from pyspark.sql import functions as F


# COMMAND ----------

genre_df = spark.table(
    "musicdiscovery.data_ingestion.musicbrainz_genres"
)

display(genre_df.limit(10))

# COMMAND ----------

genre_df.printSchema()

print("Total recordings:", genre_df.count())
print("Unique MBIDs:", genre_df.select("track_mbid").distinct().count())

# COMMAND ----------

# MAGIC %md
# MAGIC # 02 - Genre Transformation

# COMMAND ----------

# Exploding the genre sets
genre_clean_df = (
    genre_df
    .select("track_mbid", F.explode("genres").alias("genre"))
    .dropna()
    .dropDuplicates()
    .withColumn("value", F.lit(1))
)

display(genre_clean_df.limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC The hot encoding will be done in the next steps so we can avoid losing processing time and efficiency by encoding songs that won't be used.

# COMMAND ----------

# MAGIC %md
# MAGIC # 03 - Data Storage

# COMMAND ----------

genre_clean_df.write \
    .format("delta") \
    .mode("overwrite") \
    .saveAsTable("musicdiscovery.data_processing.genre_metadata_silver")