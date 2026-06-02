import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_moons, make_blobs

# =========================
# 1. Generate example 2D data
# =========================

np.random.seed(42)

# Generate two crescent-shaped clusters
X_moons, _ = make_moons(
    n_samples=350,
    noise=0.06,
    random_state=42
)

# Shift moon data slightly
X_moons[:, 0] = X_moons[:, 0] * 1.2
X_moons[:, 1] = X_moons[:, 1] * 1.2

# Generate one compact circular cluster
X_blob, _ = make_blobs(
    n_samples=120,
    centers=[[3.0, 0.6]],
    cluster_std=0.25,
    random_state=42
)

# Generate scattered noise points
noise = np.random.uniform(
    low=[-1.5, -1.2],
    high=[4.0, 1.8],
    size=(60, 2)
)

# Combine all points
X = np.vstack([X_moons, X_blob, noise])

# =========================
# 2. Apply DBSCAN
# =========================

eps = 0.18
min_samples = 6

dbscan = DBSCAN(
    eps=eps,
    min_samples=min_samples
)

labels = dbscan.fit_predict(X)

# Cluster labels:
# -1 means noise
unique_labels = sorted(set(labels))
cluster_labels = [label for label in unique_labels if label != -1]

print(f"DBSCAN eps = {eps}")
print(f"DBSCAN min_samples = {min_samples}")
print(f"Number of clusters: {len(cluster_labels)}")
print(f"Number of noise points: {np.sum(labels == -1)}")

# =========================
# 3. Visualization
# =========================

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# -------------------------
# Left: before clustering
# -------------------------
axes[0].scatter(
    X[:, 0],
    X[:, 1],
    s=25,
    alpha=0.8
)

axes[0].set_title("Before DBSCAN: Raw 2D Points")
axes[0].set_xlabel("X")
axes[0].set_ylabel("Y")
axes[0].grid(True, alpha=0.3)
axes[0].set_aspect("equal", adjustable="box")

# -------------------------
# Right: after DBSCAN
# -------------------------
cmap = plt.get_cmap("tab10")

for i, label in enumerate(cluster_labels):
    cluster_mask = labels == label
    axes[1].scatter(
        X[cluster_mask, 0],
        X[cluster_mask, 1],
        s=25,
        alpha=0.8,
        color=cmap(i),
        label=f"Cluster {label}"
    )

# Plot noise points
noise_mask = labels == -1
axes[1].scatter(
    X[noise_mask, 0],
    X[noise_mask, 1],
    s=35,
    color="black",
    marker="x",
    label="Noise"
)

axes[1].set_title("After DBSCAN: Clusters and Noise")
axes[1].set_xlabel("X")
axes[1].set_ylabel("Y")
axes[1].grid(True, alpha=0.3)
axes[1].set_aspect("equal", adjustable="box")
axes[1].legend()

plt.tight_layout()

# Save figure
output_path = "dbscan_2d_principle_visualization.png"
plt.savefig(output_path, dpi=300)
plt.show()

print(f"Figure saved as: {output_path}")