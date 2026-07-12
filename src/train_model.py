from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


# ==================================================
# CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "Crop_recommendation.csv"

MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

SCALER_PATH = MODELS_DIR / "scaler.pkl"
MODEL_PATH = MODELS_DIR / "kmeans_model.pkl"

ELBOW_PLOT_PATH = OUTPUTS_DIR / "elbow_plot.png"
SILHOUETTE_PLOT_PATH = OUTPUTS_DIR / "silhouette_plot.png"

CLUSTERED_DATA_PATH = OUTPUTS_DIR / "clustered_data.csv"
METRICS_PATH = OUTPUTS_DIR / "model_metrics.txt"


FEATURE_COLUMNS = [
    "N",
    "P",
    "K",
    "temperature",
    "humidity",
    "ph",
    "rainfall",
]


K_VALUES = list(range(2, 11))

FINAL_K = 7

RANDOM_STATE = 42
N_INIT = 10


# ==================================================
# CREATE DIRECTORIES
# ==================================================

MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# LOAD DATASET
# ==================================================

print("\n" + "=" * 60)
print("FARMER GUIDER AI - MODEL TRAINING")
print("=" * 60)


df = pd.read_csv(DATA_PATH)


print("\nDataset loaded successfully.")
print("Dataset shape:", df.shape)


# ==================================================
# VALIDATE DATASET
# ==================================================

required_columns = FEATURE_COLUMNS + ["label"]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]


if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )


# ==================================================
# HANDLE MISSING VALUES
# ==================================================

missing_values = df[FEATURE_COLUMNS].isnull().sum().sum()


print("\nMissing values:", missing_values)


if missing_values > 0:

    df[FEATURE_COLUMNS] = (
        df[FEATURE_COLUMNS]
        .fillna(df[FEATURE_COLUMNS].median())
    )

    print("Missing values filled using medians.")


# ==================================================
# PREPARE INPUT FEATURES
#
# label is NOT used for model training.
# ==================================================

X = df[FEATURE_COLUMNS]


print("\nFeatures used for clustering:")

for feature in FEATURE_COLUMNS:
    print("-", feature)


# ==================================================
# STANDARDIZE DATA
# ==================================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)


print("\nData scaling completed.")

print(
    "Scaled means:",
    X_scaled.mean(axis=0),
)

print(
    "Scaled standard deviations:",
    X_scaled.std(axis=0),
)


# ==================================================
# SAVE SCALER
# ==================================================

joblib.dump(
    scaler,
    SCALER_PATH,
)


print("\nScaler saved:")
print(SCALER_PATH)


# ==================================================
# EVALUATE K VALUES
# ==================================================

inertias = []

silhouette_scores = []


print("\n" + "=" * 60)
print("K-MEANS EVALUATION")
print("=" * 60)


for k in K_VALUES:

    evaluation_model = KMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        n_init=N_INIT,
    )

    evaluation_labels = (
        evaluation_model.fit_predict(X_scaled)
    )

    inertia = evaluation_model.inertia_

    score = silhouette_score(
        X_scaled,
        evaluation_labels,
    )

    inertias.append(inertia)

    silhouette_scores.append(score)

    print(
        f"K = {k} | "
        f"Inertia = {inertia:.2f} | "
        f"Silhouette Score = {score:.4f}"
    )


# ==================================================
# FIND BEST SILHOUETTE K
# ==================================================

best_score = max(silhouette_scores)

best_index = silhouette_scores.index(best_score)

best_k = K_VALUES[best_index]


print("\nBest K according to Silhouette Score:", best_k)

print(
    "Best Silhouette Score:",
    f"{best_score:.4f}",
)


# ==================================================
# FINAL K INFORMATION
# ==================================================

final_k_index = K_VALUES.index(FINAL_K)

final_silhouette_score = silhouette_scores[
    final_k_index
]


print("\nSelected Final K:", FINAL_K)

print(
    "Final Model Silhouette Score:",
    f"{final_silhouette_score:.4f}",
)


# ==================================================
# ELBOW PLOT
# ==================================================

plt.figure(figsize=(9, 6))

plt.plot(
    K_VALUES,
    inertias,
    marker="o",
)

plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")

plt.title("Elbow Method for Optimal K")

plt.xticks(K_VALUES)

plt.grid(True)

plt.tight_layout()

plt.savefig(
    ELBOW_PLOT_PATH,
    dpi=300,
    bbox_inches="tight",
)

plt.close()


print("\nElbow plot saved:")
print(ELBOW_PLOT_PATH)


# ==================================================
# SILHOUETTE PLOT
# ==================================================

plt.figure(figsize=(9, 6))

plt.plot(
    K_VALUES,
    silhouette_scores,
    marker="o",
)

plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")

plt.title("Silhouette Score for Different K Values")

plt.xticks(K_VALUES)

plt.grid(True)

plt.tight_layout()

plt.savefig(
    SILHOUETTE_PLOT_PATH,
    dpi=300,
    bbox_inches="tight",
)

plt.close()


print("\nSilhouette plot saved:")
print(SILHOUETTE_PLOT_PATH)


# ==================================================
# TRAIN FINAL MODEL
# ==================================================

print("\n" + "=" * 60)
print("TRAINING FINAL K-MEANS MODEL")
print("=" * 60)


final_model = KMeans(
    n_clusters=FINAL_K,
    random_state=RANDOM_STATE,
    n_init=N_INIT,
)


final_labels = final_model.fit_predict(
    X_scaled
)


print("\nFinal model trained successfully.")


# ==================================================
# SAVE FINAL MODEL
# ==================================================

joblib.dump(
    final_model,
    MODEL_PATH,
)


print("\nFinal model saved:")
print(MODEL_PATH)


# ==================================================
# CREATE CLUSTERED DATASET
# ==================================================

result_df = df.copy()

result_df["cluster"] = final_labels


result_df.to_csv(
    CLUSTERED_DATA_PATH,
    index=False,
)


print("\nClustered dataset saved:")
print(CLUSTERED_DATA_PATH)


# ==================================================
# CLUSTER SIZES
# ==================================================

cluster_sizes = (
    result_df["cluster"]
    .value_counts()
    .sort_index()
)


cluster_percentages = (
    result_df["cluster"]
    .value_counts(normalize=True)
    .sort_index()
    * 100
)


print("\n" + "=" * 60)
print("FINAL CLUSTER SIZES")
print("=" * 60)


for cluster_id, size in cluster_sizes.items():

    percentage = cluster_percentages[cluster_id]

    print(
        f"Cluster {cluster_id}: "
        f"{size} samples "
        f"({percentage:.2f}%)"
    )


# ==================================================
# SAVE MODEL METRICS
# ==================================================

with open(
    METRICS_PATH,
    "w",
    encoding="utf-8",
) as file:

    file.write("FARMER GUIDER AI - MODEL METRICS\n")

    file.write("=" * 50 + "\n\n")


    file.write("DATASET INFORMATION\n")

    file.write("-" * 50 + "\n")

    file.write(f"Dataset rows: {len(df)}\n")

    file.write(
        f"Number of input features: "
        f"{len(FEATURE_COLUMNS)}\n"
    )

    file.write(
        "Features: "
        + ", ".join(FEATURE_COLUMNS)
        + "\n"
    )

    file.write(
        "Crop label used during training: No\n\n"
    )


    file.write("K-MEANS EVALUATION RESULTS\n")

    file.write("-" * 50 + "\n")


    for k, inertia, score in zip(
        K_VALUES,
        inertias,
        silhouette_scores,
    ):

        file.write(
            f"K = {k} | "
            f"Inertia = {inertia:.2f} | "
            f"Silhouette Score = {score:.4f}\n"
        )


    file.write("\nMODEL SELECTION RESULTS\n")

    file.write("-" * 50 + "\n")

    file.write(
        f"Best K according to Silhouette Score: "
        f"{best_k}\n"
    )

    file.write(
        f"Best Silhouette Score: "
        f"{best_score:.4f}\n"
    )

    file.write(
        f"Selected Final K: "
        f"{FINAL_K}\n"
    )

    file.write(
        f"Final Model Silhouette Score: "
        f"{final_silhouette_score:.4f}\n"
    )

    file.write(
        "\nSelection Reason: "
        "K=7 was selected after considering the "
        "Elbow Method, Silhouette Score, cluster "
        "interpretability, and usefulness for "
        "farmer recommendations.\n"
    )


    file.write("\nCLUSTER SIZES\n")

    file.write("-" * 50 + "\n")


    for cluster_id, size in cluster_sizes.items():

        percentage = cluster_percentages[
            cluster_id
        ]

        file.write(
            f"Cluster {cluster_id}: "
            f"{size} samples "
            f"({percentage:.2f}%)\n"
        )


# ==================================================
# FINISHED
# ==================================================

print("\nModel metrics saved:")
print(METRICS_PATH)


print("\n" + "=" * 60)
print("TRAINING PIPELINE COMPLETED SUCCESSFULLY")
print("=" * 60)