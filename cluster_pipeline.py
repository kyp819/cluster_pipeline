from pyspark.sql import SparkSession
from pyspark.sql.functions import col, mean, when
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from functools import reduce
import os

# Step 1: Create Spark session
spark = SparkSession.builder.appName("EconomicClusteringFinal").getOrCreate()

# Step 2: Set path to data inside EMR
base_path = "/home/hadoop/data/"

# Step 3: File mapping
files = {
    "GDP_Growth": "API_NY.GDP.MKTP.KD.ZG_DS2_en_csv_v2_122369.csv",
    "Inflation": "API_FP.CPI.TOTL.ZG_DS2_en_csv_v2_122376.csv",
    "Trade": "API_NE.TRD.GNFS.ZS_DS2_en_csv_v2_122459.csv",
    "Population": "API_SP.POP.TOTL_DS2_en_csv_v2_38144.csv",
    "Unemployment": "API_SL.UEM.TOTL.ZS_DS2_en_csv_v2_122378.csv"
}

years = [str(y) for y in range(2015, 2024)]

# Step 4: Load and rename columns
def load_and_prepare(file_path, indicator_name):
    df = spark.read.option("header", "true").option("inferSchema", "true").csv(os.path.join(base_path, file_path))
    df = df.select(["Country Name"] + years)
    for y in years:
        df = df.withColumnRenamed(y, f"{indicator_name}_{y}")
    return df.withColumnRenamed("Country Name", "Country")

dfs = {name: load_and_prepare(path, name) for name, path in files.items()}

# Step 5: Join all dataframes
def join_all(dfs_dict):
    return reduce(lambda df1, df2: df1.join(df2, on="Country", how="outer"), dfs_dict.values())

full_df = join_all(dfs)

# Step 6: Report missing values
print("Missing Values Report:")
for name in dfs:
    for y in years:
        col_name = f"{name}_{y}"
        missing = full_df.filter(col(col_name).isNull()).count()
        if missing > 0:
            print(f"{col_name}: {missing}")

# Step 7: Fill missing values with column averages
for column in full_df.columns:
    if column != "Country":
        avg = full_df.select(mean(col(column))).first()[0]
        full_df = full_df.withColumn(column, when(col(column).isNull(), avg).otherwise(col(column)))

# Step 8: Compute averages per indicator
indicators = ["GDP_Growth", "Inflation", "Trade", "Population", "Unemployment"]
for ind in indicators:
    cols = [f"{ind}_{y}" for y in years]
    full_df = full_df.withColumn(f"{ind}_avg", sum([col(c) for c in cols]) / len(cols))

# Step 9: Prepare final features
final_df = full_df.select("Country", *(f"{ind}_avg" for ind in indicators))

# Step 10: Assemble features
vec_assembler = VectorAssembler(inputCols=[f"{ind}_avg" for ind in indicators], outputCol="features")
vec_df = vec_assembler.transform(final_df)

# Step 11: Standardize features
scaler = StandardScaler(inputCol="features", outputCol="scaledFeatures")
scaler_model = scaler.fit(vec_df)
scaled_df = scaler_model.transform(vec_df)

# Step 12: KMeans clustering
kmeans = KMeans(k=4, seed=42, featuresCol="scaledFeatures", predictionCol="cluster")
model = kmeans.fit(scaled_df)
result = model.transform(scaled_df)

# Step 13: Evaluate
evaluator = ClusteringEvaluator(featuresCol="scaledFeatures", predictionCol="cluster", metricName="silhouette")
score = evaluator.evaluate(result)
print(f"\nSilhouette Score: {score:.4f}")

# Step 14: Final result
final_result = result.select("Country", *(f"{ind}_avg" for ind in indicators), "cluster")
final_result.show(50, truncate=False)

# Step 15: Save to CSV
output_path = os.path.join(base_path, "results")
final_result.coalesce(1).write.option("header", "true").mode("overwrite").csv(output_path)

# Step 16: Stop Spark
spark.stop()