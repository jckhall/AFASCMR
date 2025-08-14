from config.paths import path_manager
import pandas as pd
from matplotlib import pyplot as plt
import numpy as np
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

df = pd.read_csv(path_manager.data_dir / "AFASCMR_Summary.csv")
# print(df.columns.to_list())

cols = [
    "Study Number",
    "LV_Mass_CMR_T1",
    "LV_Mass_CMR_T2",
    "Z_INS_F_T1",
    "Z_INS_F_T2",
    "Z_INS_CHANGE",
]

ZVA_INS_df = df[cols].copy()
ZVA_INS_df["LV_Mass_Change"] = (
    ZVA_INS_df["LV_Mass_CMR_T2"] - ZVA_INS_df["LV_Mass_CMR_T1"]
)

clean_df = ZVA_INS_df[ZVA_INS_df["Study Number"] != "AFAS 03"]

print("Mean change", ZVA_INS_df["Z_INS_CHANGE"].mean())

# clean_df = ZVA_INS_df

fig1, ax1 = plt.subplots(figsize=(8, 6))
x_pos = [0, 1]
for _, r in clean_df.iterrows():
    ax1.plot(
        x_pos,
        [r["Z_INS_F_T1"], r["Z_INS_F_T2"]],
        marker="o",
        lw=1,
        alpha=0.35,
    )
ax1.plot(
    x_pos,
    [clean_df["Z_INS_F_T1"].mean(), clean_df["Z_INS_F_T2"].mean()],
    lw=4,
    marker="o",
    markersize=7,
    color="red",
    label="Mean",
)
ax1.set_xticks(x_pos)
ax1.set_xticklabels(["Baseline", "Post TAVI"])
ax1.set_xlim(-0.15, 1.15)
ax1.set_ylabel("ZVA-INS dynes/cm^5")
ax1.set_title("ZVA-INS: Baseline vs Post-TAVI")
ax1.legend()
plt.tight_layout()
plt.show()

# Second figure - Correlation plots
fig2, axes = plt.subplots(2, 2, figsize=(12, 10))

ax2 = axes[0, 0]
r_baseline, p_baseline = stats.pearsonr(
    clean_df["Z_INS_F_T1"], clean_df["LV_Mass_CMR_T1"]
)
ax2.scatter(clean_df["Z_INS_F_T1"], clean_df["LV_Mass_CMR_T1"], alpha=0.7)
z = np.polyfit(clean_df["Z_INS_F_T1"], clean_df["LV_Mass_CMR_T1"], 1)
p = np.poly1d(z)
ax2.plot(clean_df["Z_INS_F_T1"], p(clean_df["Z_INS_F_T1"]), "r--", alpha=0.8)
ax2.set_xlabel("Baseline ZVA-INS")
ax2.set_ylabel("Baseline LV Mass (g)")
ax2.set_title(f"Baseline: r={r_baseline:.3f}, p={p_baseline:.3f}")

ax3 = axes[0, 1]
r_post, p_post = stats.pearsonr(clean_df["Z_INS_F_T2"], clean_df["LV_Mass_CMR_T2"])
ax3.scatter(clean_df["Z_INS_F_T2"], clean_df["LV_Mass_CMR_T2"], alpha=0.7)
z = np.polyfit(clean_df["Z_INS_F_T2"], clean_df["LV_Mass_CMR_T2"], 1)
p = np.poly1d(z)
ax3.plot(clean_df["Z_INS_F_T2"], p(clean_df["Z_INS_F_T2"]), "r--", alpha=0.8)
ax3.set_xlabel("Post-TAVI ZVA-INS")
ax3.set_ylabel("Post-TAVI LV Mass (g)")
ax3.set_title(f"Post-TAVI: r={r_post:.3f}, p={p_post:.3f}")

ax4 = axes[1, 0]
r_change, p_change = stats.pearsonr(
    clean_df["Z_INS_CHANGE"], clean_df["LV_Mass_Change"]
)
ax4.scatter(clean_df["Z_INS_CHANGE"], clean_df["LV_Mass_Change"], alpha=0.7)
z = np.polyfit(clean_df["Z_INS_CHANGE"], clean_df["LV_Mass_Change"], 1)
p = np.poly1d(z)
ax4.plot(clean_df["Z_INS_CHANGE"], p(clean_df["Z_INS_CHANGE"]), "r--", alpha=0.8)
ax4.set_xlabel("Change in ZVA-INS")
ax4.set_ylabel("Change in LV Mass (g)")
ax4.set_title(f"Changes: r={r_change:.3f}, p={p_change:.3f}")

# Hide the empty subplot
axes[1, 1].axis("off")

plt.tight_layout()
plt.show()

# K-means clustering on change variables
X = clean_df[["Z_INS_CHANGE", "LV_Mass_Change"]].dropna()

# Standardize the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Perform k-means clustering with 2 clusters
kmeans = KMeans(n_clusters=2, random_state=42)
cluster_labels = kmeans.fit_predict(X_scaled)

# Create clustering visualization
fig3, ax = plt.subplots(figsize=(10, 8))

# Plot points colored by cluster
colors = ["red", "blue"]
for i in range(2):
    mask = cluster_labels == i
    ax.scatter(
        X.iloc[mask, 0],
        X.iloc[mask, 1],
        c=colors[i],
        alpha=0.7,
        s=60,
        label=f"Cluster {i+1}",
    )

# Plot cluster centers (transform back from scaled space)
centers_original = scaler.inverse_transform(kmeans.cluster_centers_)
ax.scatter(
    centers_original[:, 0],
    centers_original[:, 1],
    c="black",
    marker="x",
    s=200,
    linewidths=3,
    label="Centroids",
)

ax.set_xlabel("Change in ZVA-INS")
ax.set_ylabel("Change in LV Mass (g)")
ax.set_title("K-means Clustering: Change in ZVA-INS vs Change in LV Mass")
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print("\n=== K-means Clustering Results ===")
print(f"Cluster centers (original scale):")
print(
    f"Cluster 1: ZVA-INS Change = {centers_original[0, 0]:.3f}, LV Mass Change = {centers_original[0, 1]:.3f}"
)
print(
    f"Cluster 2: ZVA-INS Change = {centers_original[1, 0]:.3f}, LV Mass Change = {centers_original[1, 1]:.3f}"
)
print(f"\nCluster assignments:")
for i, label in enumerate(cluster_labels):
    print(f"Patient {i+1}: Cluster {label+1}")
