from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.decomposition import PCA


# ==================================================
# PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "Crop_recommendation.csv"

MODEL_PATH = BASE_DIR / "models" / "kmeans_model.pkl"
SCALER_PATH = BASE_DIR / "models" / "scaler.pkl"

OUTPUTS_DIR = BASE_DIR / "outputs"

CLUSTER_ANALYSIS_PATH = OUTPUTS_DIR / "cluster_analysis.csv"
CROP_COMPOSITION_PATH = OUTPUTS_DIR / "crop_composition.csv"
CLUSTER_PLOT_PATH = OUTPUTS_DIR / "cluster_plot.png"


# ==================================================
# FEATURES
# ==================================================

FEATURE_COLUMNS = [
    "N",
    "P",
    "K",
    "temperature",
    "humidity",
    "ph",
    "rainfall",
]


# ==================================================
# LOAD DATA
# ==================================================

print("\n" + "=" * 60)
print("FARMER GUIDER AI - CLUSTER ANALYSIS")
print("=" * 60)


df = pd.read_csv(DATA_PATH)


print("\nDataset loaded successfully.")
print("Dataset shape:", df.shape)


# ==================================================
# LOAD MODEL AND SCALER
# ==================================================

scaler = joblib.load(SCALER_PATH)

kmeans_model = joblib.load(MODEL_PATH)


print("\nScaler loaded successfully.")
print("K-Means model loaded successfully.")

print(
    "Number of clusters:",
    kmeans_model.n_clusters,
)


# ==================================================
# PREPARE FEATURES
# ==================================================

X = df[FEATURE_COLUMNS]

X_scaled = scaler.transform(X)


# ==================================================
# PREDICT CLUSTERS
# ==================================================

df["cluster"] = kmeans_model.predict(X_scaled)


print("\nCluster predictions completed.")


# ==================================================
# CLUSTER SIZES
# ==================================================

cluster_sizes = (
    df["cluster"]
    .value_counts()
    .sort_index()
)


print("\nCLUSTER SIZES")
print("-" * 60)

print(cluster_sizes)


# ==================================================
# CLUSTER FEATURE ANALYSIS
# ==================================================

cluster_analysis = (
    df.groupby("cluster")[FEATURE_COLUMNS]
    .mean()
    .round(2)
)


cluster_analysis["farmer_count"] = cluster_sizes


cluster_analysis.to_csv(
    CLUSTER_ANALYSIS_PATH
)


print("\nCLUSTER ANALYSIS")
print("-" * 60)

print(cluster_analysis)


# ==================================================
# CROP COMPOSITION
#
# label is used only after clustering for
# interpretation. It was not used for training.
# ==================================================

crop_composition = pd.crosstab(
    df["cluster"],
    df["label"],
)


crop_composition.to_csv(
    CROP_COMPOSITION_PATH
)


print("\nCrop composition saved:")
print(CROP_COMPOSITION_PATH)


# ==================================================
# TOP CROPS PER CLUSTER
# ==================================================

print("\nTOP CROPS PER CLUSTER")
print("-" * 60)


for cluster_id in sorted(
    df["cluster"].unique()
):

    cluster_data = df[
        df["cluster"] == cluster_id
    ]

    top_crops = (
        cluster_data["label"]
        .value_counts()
        .head(5)
    )


    print(f"\nCluster {cluster_id}")

    print(
        f"Total samples: "
        f"{len(cluster_data)}"
    )


    for crop, count in top_crops.items():

        percentage = (
            count / len(cluster_data)
        ) * 100


        print(
            f"{crop}: "
            f"{count} samples "
            f"({percentage:.2f}%)"
        )


# ==================================================
# PCA FOR 2D VISUALIZATION
# ==================================================

pca = PCA(
    n_components=2
)


X_pca = pca.fit_transform(
    X_scaled
)


explained_variance = (
    pca.explained_variance_ratio_
)


total_explained_variance = (
    explained_variance.sum()
)


print("\nPCA RESULTS")
print("-" * 60)


print(
    "PC1 explained variance:",
    f"{explained_variance[0]:.4f}",
)


print(
    "PC2 explained variance:",
    f"{explained_variance[1]:.4f}",
)


print(
    "Total explained variance:",
    f"{total_explained_variance:.4f}",
)


# ==================================================
# PCA DATAFRAME
# ==================================================

pca_df = pd.DataFrame(
    {
        "PC1": X_pca[:, 0],
        "PC2": X_pca[:, 1],
        "cluster": df["cluster"],
    }
)


# ==================================================
# TRANSFORM CLUSTER CENTERS
#
# K-Means cluster centers are already in the
# standardized feature space.
# ==================================================

centers_pca = pca.transform(
    kmeans_model.cluster_centers_
)


# ==================================================
# CREATE SCATTER PLOT
# ==================================================

plt.figure(
    figsize=(10, 7)
)


scatter = plt.scatter(
    pca_df["PC1"],
    pca_df["PC2"],
    c=pca_df["cluster"],
    cmap="tab10",
    alpha=0.65,
    s=25,
)


plt.scatter(
    centers_pca[:, 0],
    centers_pca[:, 1],
    marker="X",
    s=250,
    edgecolor="black",
    linewidth=1.5,
    label="Cluster Centers",
)


plt.xlabel("Principal Component 1")

plt.ylabel("Principal Component 2")

plt.title(
    "Farmer Clusters Visualized Using PCA"
)


plt.colorbar(
    scatter,
    label="Cluster",
)


plt.legend()

plt.grid(True)

plt.tight_layout()


plt.savefig(
    CLUSTER_PLOT_PATH,
    dpi=300,
    bbox_inches="tight",
)


plt.close()


print("\nCluster plot saved:")
print(CLUSTER_PLOT_PATH)


print("\nCluster analysis saved:")
print(CLUSTER_ANALYSIS_PATH)


print("\n" + "=" * 60)
print("CLUSTER ANALYSIS COMPLETED SUCCESSFULLY")
print("=" * 60)