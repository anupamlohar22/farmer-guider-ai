from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "outputs" / "clustered_data.csv"
OUTPUT_PATH = BASE_DIR / "outputs" / "cluster_sizes.png"


df = pd.read_csv(DATA_PATH)

cluster_sizes = (
    df["cluster"]
    .value_counts()
    .sort_index()
)


plt.figure(figsize=(9, 6))

plt.bar(
    cluster_sizes.index.astype(str),
    cluster_sizes.values,
)

plt.xlabel("Cluster")
plt.ylabel("Number of Samples")
plt.title("Distribution of Farmers Across Clusters")

plt.tight_layout()

plt.savefig(
    OUTPUT_PATH,
    dpi=300,
    bbox_inches="tight",
)

plt.close()

print("Bonus cluster-size chart saved:")
print(OUTPUT_PATH)