from pyspark.sql import SparkSession
from pyspark.sql.functions import col
import pandas as pd
import matplotlib.pyplot as plt

# Start Spark
spark = SparkSession.builder \
    .appName("Water Leakage Detection") \
    .getOrCreate()

# Load dataset from HDFS
df = spark.read.csv(
    "hdfs://localhost:9000/water_project/location_aware_gis_leakage_dataset.csv",
    header=True,
    inferSchema=True
)

print("Schema:")
df.printSchema()

print("Sample Data:")
df.show(5)

# Select important sensor columns
sensor_df = df.select(
    "Pressure",
    "Flow_Rate",
    "Temperature",
    "Vibration",
    "RPM",
    "Leakage_Flag"
)

# Convert to pandas for analysis
pdf = sensor_df.toPandas()

# Statistical anomaly detection
flow_mean = pdf["Flow_Rate"].mean()
flow_std = pdf["Flow_Rate"].std()

threshold = flow_mean + 2 * flow_std

pdf["Predicted_Leak"] = pdf["Flow_Rate"] > threshold

# Compare with actual leakage
correct = (pdf["Predicted_Leak"] == pdf["Leakage_Flag"]).sum()
accuracy = correct / len(pdf)

print("Flow Mean:", flow_mean)
print("Flow Std:", flow_std)
print("Threshold:", threshold)
print("Model Accuracy:", accuracy)

# Visualization
plt.figure(figsize=(10,6))
plt.scatter(pdf.index, pdf["Flow_Rate"], label="Flow Rate")
plt.axhline(threshold, color="red", linestyle="--", label="Leak Threshold")

plt.title("Water Leakage Detection using Flow Rate")
plt.xlabel("Sample")
plt.ylabel("Flow Rate")
plt.legend()

plt.show()

# Save detected leaks
leaks = pdf[pdf["Predicted_Leak"] == True]
leaks.to_csv("detected_leaks.csv", index=False)

print("Total leaks detected:", len(leaks))

spark.stop()