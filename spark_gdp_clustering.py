from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.clustering import KMeans

# ---------------------------------------
# Step 1: Start Spark session
# ---------------------------------------
spark = SparkSession.builder \
    .appName("Global GDP Growth Insight Engine") \
    .getOrCreate()

# ---------------------------------------
# Step 2: Load the final long-format CSV
# ---------------------------------------
df = spark.read.option("header", True).option("inferSchema", True) \
    .csv("clustered_economic_data.csv")

# ---------------------------------------
# Step 3: Drop rows with missing values
# ---------------------------------------
df_clean = df.dropna(subset=["GDP_Growth", "Inflation", "Trade"])

# ---------------------------------------
# Step 4: Assemble features
# ---------------------------------------
assembler = VectorAssembler(
    inputCols=["GDP_Growth", "Inflation", "Trade"],
    outputCol="features"
)
assembled_df = assembler.transform(df_clean)

# ---------------------------------------
# Step 5: Apply KMeans clustering
# ---------------------------------------
kmeans = KMeans(k=3, seed=42, featuresCol="features", predictionCol="cluster")
model = kmeans.fit(assembled_df)
clustered_df = model.transform(assembled_df)

# ---------------------------------------
# Step 6: Show result
# ---------------------------------------
clustered_df.select("Country", "Year", "GDP_Growth", "Inflation", "Trade", "cluster") \
    .show(20, truncate=False)

# ---------------------------------------
# Step 7: Cluster summary statistics
# ---------------------------------------
clustered_df.groupBy("cluster") \
    .avg("GDP_Growth", "Inflation", "Trade") \
    .show()

# ---------------------------------------
# Step 8: Save result to CSV
# ---------------------------------------
clustered_df.select("Country", "Year", "GDP_Growth", "Inflation", "Trade", "cluster") \
    .write.option("header", True).mode("overwrite").csv("szrk_cluster_output")

# ---------------------------------------
# Optional: Stop Spark session
# ---------------------------------------
spark.stop()