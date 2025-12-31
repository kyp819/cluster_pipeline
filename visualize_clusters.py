import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import glob

# Set your output directory
results_dir = "C:/Users/Kirtan/Downloads/cloud_project/data/results"

# Use glob to automatically detect Spark output file
csv_files = glob.glob(os.path.join(results_dir, "part-00000*.csv")) or \
            glob.glob(os.path.join(results_dir, "part-00000*"))

if not csv_files:
    raise FileNotFoundError("No result file found in the results folder.")

file_path = csv_files[0]  # Use the first matching file
print(f" Loading file: {file_path}")

# Read CSV
df = pd.read_csv(file_path)

# Validate 'cluster' column exists
if 'cluster' not in df.columns:
    raise ValueError("The 'cluster' column is missing from the dataset.")

# ===== PAIRPLOT =====
print(" Generating pairplot...")
sns.pairplot(df, hue="cluster", palette="tab10")
plt.suptitle("Economic Clusters Based on World Bank Indicators", y=1.02)
plt.tight_layout()
pairplot_path = os.path.join(results_dir, "economic_clusters_pairplot.png")
plt.savefig(pairplot_path)
plt.show()

# ===== HEATMAP =====
print(" Generating heatmap of cluster-wise averages...")
cluster_summary = df.groupby("cluster").mean(numeric_only=True)
plt.figure(figsize=(10, 6))
sns.heatmap(cluster_summary, annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Cluster-wise Average Economic Indicators")
heatmap_path = os.path.join(results_dir, "economic_clusters_heatmap.png")
plt.savefig(heatmap_path)
plt.show()

print(f"\n Visualizations saved to:\n- {pairplot_path}\n- {heatmap_path}")
