# Databricks notebook source
# MAGIC %md
# MAGIC # 01 - Data Loading
# MAGIC     Loading the matrices so we can build a content-based recommendation system with cosine similarity

# COMMAND ----------

import pandas as pd
import numpy as np

from scipy.sparse import csr_matrix, hstack
from sklearn.preprocessing import normalize

from pyspark.sql import functions as F


# COMMAND ----------

item_feature_df = spark.table(
    "musicdiscovery.data_processing.item_features_final"
)

user_item_df = spark.table(
    "musicdiscovery.data_processing.user_item_matrix"
)

genre_vocabulary_df = spark.table(
    "musicdiscovery.data_processing.genre_vocabulary"
)

# COMMAND ----------

# MAGIC %md
# MAGIC # 02 - Sparse Feature Matrix

# COMMAND ----------

# MAGIC %md
# MAGIC ## Numerical Features

# COMMAND ----------

items = item_feature_df.select(
    "artist_name",
    "track_name",
    "album",
    "numerical_vector",
    "genre_indices"
).toPandas()

numerical_matrix = csr_matrix(
    np.vstack(items["numerical_vector"]).astype(np.float32)
)

print("Matrix shape:", numerical_matrix.shape)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Genre Feature Matrix

# COMMAND ----------

genre_count = genre_vocabulary_df.count()

rows = []
cols = []

for i, indices in enumerate(items["genre_indices"]):
    if indices is not None:
        for index in indices:
            rows.append(i)
            cols.append(index)

genre_matrix = csr_matrix(
    (np.ones(len(rows), dtype=np.float32), (rows, cols)),
    shape=(len(items), genre_count)
)

print("Genre matrix shape:", genre_matrix.shape)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Artist and Album Encoding

# COMMAND ----------

artist_codes, artists = pd.factorize(items["artist_name"])

artist_matrix = csr_matrix(
    (
        np.ones(len(items), dtype=np.float32),
        (np.arange(len(items)), artist_codes)
    ),
    shape=(len(items), len(artists))
)

print("Artist matrix shape:", artist_matrix.shape)

# COMMAND ----------

valid_albums = items["album"].notna()

album_keys = pd.MultiIndex.from_frame(
    items.loc[valid_albums, ["artist_name", "album"]]
)

album_codes, albums = pd.factorize(album_keys)

album_matrix = csr_matrix(
    (
        np.ones(len(album_codes), dtype=np.float32),
        (np.flatnonzero(valid_albums), album_codes)
    ),
    shape=(len(items), len(albums))
)

print("Album matrix shape:", album_matrix.shape)

# COMMAND ----------

#Final Feature Matrix

feature_matrix = hstack([
    numerical_matrix,
    genre_matrix,
    artist_matrix,
    album_matrix
], format="csr")

feature_matrix = normalize(feature_matrix, norm="l2")

print("Final matrix shape:", feature_matrix.shape)
print("Non-zero values:", feature_matrix.nnz)


# COMMAND ----------

# MAGIC %md
# MAGIC # 03 - User Preference Profile
# MAGIC     Building a musical profile for each user based on the songs they heard

# COMMAND ----------

# Map tracks to matrix indices

items["item_index"] = np.arange(len(items))

interactions = user_item_df.toPandas()

interactions = interactions.merge(
    items[["artist_name", "track_name", "item_index"]],
    on=["artist_name", "track_name"],
    how="inner"
)

user_codes, users = pd.factorize(interactions["user_id"])

# COMMAND ----------

# User-Item Sparse Matrix
#Represents how many times each user heard a song

interaction_matrix = csr_matrix(
    (
        interactions["play_count"].astype(np.float32),
        (user_codes, interactions["item_index"])
    ),
    shape=(len(users), len(items))
)

print("Interaction matrix shape:", interaction_matrix.shape)

# COMMAND ----------

# Generate User Profiles

user_profiles = interaction_matrix @ feature_matrix

user_profiles = normalize(user_profiles, norm="l2")

print("User profiles shape:", user_profiles.shape)

# COMMAND ----------

# MAGIC %md
# MAGIC # 04 - Recommendation System
# MAGIC     Using cosine similarity between user preference profiles and track feature vectors.
# MAGIC
# MAGIC     Remove the previously listened tracks and recommend 10 most similar unseen tracks

# COMMAND ----------

def recommend_tracks(user_id, top_n=10):

    user_index = users.get_loc(user_id)

    # Calculate cosine similarity
    scores = (
        feature_matrix @ user_profiles[user_index].T
    ).toarray().flatten()

    # Exclude previously listened tracks
    listened_tracks = interaction_matrix[user_index].indices

    scores[listened_tracks] = -np.inf

    # Select top recommendations
    top_indices = np.argsort(scores)[::-1][:top_n]

    recommendations = items.iloc[top_indices][
        ["artist_name", "track_name", "album"]
    ].copy()

    recommendations["similarity"] = scores[top_indices]

    return recommendations.reset_index(drop=True)

# COMMAND ----------

user_id = users[0]

print("User:", user_id)

display(recommend_tracks(user_id))

# COMMAND ----------

# MAGIC %md
# MAGIC # 05 - Model Evaluation
# MAGIC     We evaluate by checking if the user listened to the track in the future.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Load Test Data

# COMMAND ----------

listening_df = spark.table(
    "musicdiscovery.data_processing.listening_history_silver"
)

dates = listening_df.agg(
    F.min("timestamp").alias("start_date"),
    F.max("timestamp").alias("end_date")
).first()

cutoff_date = dates["start_date"] + (
    dates["end_date"] - dates["start_date"]
) * 0.70

test_df = listening_df.filter(
    F.col("timestamp") >= cutoff_date
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Prepare Relevant Trakcs

# COMMAND ----------

test_interactions = test_df.select(
    "user_id",
    "artist_name",
    "track_name"
).distinct().toPandas()

test_interactions = test_interactions.merge(
    items[["artist_name", "track_name", "item_index"]],
    on=["artist_name", "track_name"],
    how="inner"
)

test_interactions = test_interactions[
    test_interactions["user_id"].isin(users)
]

print("Test interactions:", len(test_interactions))
print("Test users:", test_interactions["user_id"].nunique())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Precision and Recall
# MAGIC     To review how many of the songs were actually relevant and how many of the relevant songs we were able to recommend.
# MAGIC
# MAGIC     A song will be relevant if the user heard in the testing period, had not heard it in the training period or is available in the recommender catalog

# COMMAND ----------

evaluation_results = []

for user_id, group in test_interactions.groupby("user_id"):

    user_index = users.get_loc(user_id)

    # Exclude previously listened tracks
    listened = interaction_matrix[user_index].indices

    relevant = group[~group["item_index"].isin(listened)]

    if relevant.empty:
        continue

    relevant_tracks = set(zip(
        relevant["artist_name"],
        relevant["track_name"]
    ))

    # Generate recommendations
    recommendations = recommend_tracks(user_id, top_n=10)

    recommended_tracks = set(zip(
        recommendations["artist_name"],
        recommendations["track_name"]
    ))

    # Calculate metrics
    hits = len(recommended_tracks & relevant_tracks)

    evaluation_results.append({
        "user_id": user_id,
        "hits": hits,
        "precision_at_10": hits / 10,
        "recall_at_10": hits / len(relevant_tracks)
    })

evaluation_df = pd.DataFrame(evaluation_results)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Results

# COMMAND ----------

print("Evaluated users:", len(evaluation_df))

print("Precision@10:",
      round(evaluation_df["precision_at_10"].mean() * 100, 4), "%")

print("Recall@10:",
      round(evaluation_df["recall_at_10"].mean() * 100, 4), "%")

print("Total hits:", evaluation_df["hits"].sum())

print("Users with successful recommendations:",
      (evaluation_df["hits"] > 0).sum())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Popularity-Based Recommender
# MAGIC     We use here a regular recommender to compare the performance

# COMMAND ----------

popularity_scores = np.asarray(
    interaction_matrix.sum(axis=0)
).flatten()

popular_indices = np.argsort(popularity_scores)[::-1]

# COMMAND ----------

baseline_results = []

for user_id, group in test_interactions.groupby("user_id"):

    user_index = users.get_loc(user_id)

    listened = set(interaction_matrix[user_index].indices)

    relevant = set(group["item_index"]) - listened

    if not relevant:
        continue

    # Recommend popular unseen tracks
    recommendations = [
        index for index in popular_indices
        if index not in listened
    ][:10]

    hits = len(set(recommendations) & relevant)

    baseline_results.append({
        "user_id": user_id,
        "hits": hits,
        "precision_at_10": hits / 10,
        "recall_at_10": hits / len(relevant)
    })

baseline_df = pd.DataFrame(baseline_results)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Model comparison

# COMMAND ----------

comparison_df = pd.DataFrame({
    "Model": [
        "Content-Based",
        "Popularity-Based"
    ],
    "Precision@10 (%)": [
        evaluation_df["precision_at_10"].mean() * 100,
        baseline_df["precision_at_10"].mean() * 100
    ],
    "Recall@10 (%)": [
        evaluation_df["recall_at_10"].mean() * 100,
        baseline_df["recall_at_10"].mean() * 100
    ],
    "Total Hits": [
        evaluation_df["hits"].sum(),
        baseline_df["hits"].sum()
    ],
    "Successful Users": [
        (evaluation_df["hits"] > 0).sum(),
        (baseline_df["hits"] > 0).sum()
    ]
})

display(comparison_df.round(4))

# COMMAND ----------

