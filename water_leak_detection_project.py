from pyspark.sql import SparkSession
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# -------------------------------
# 1. Create Spark Session
# -------------------------------
spark = SparkSession.builder \
    .appName("Water Leakage Detection") \
    .getOrCreate()

# -------------------------------
# 2. Load Dataset from HDFS
# -------------------------------
file_path = "hdfs://localhost:9000/water_project/location_aware_gis_leakage_dataset.csv"

sensor_df = spark.read.csv(file_path, header=True, inferSchema=True)

print("\nSchema:")
sensor_df.printSchema()

print("\nSample Data:")
sensor_df.show(5)

# -------------------------------
# 3. Convert to Pandas
# -------------------------------
pdf = sensor_df.select("Flow_Rate", "Leakage_Flag").toPandas()

# -------------------------------
# 4. Compute Statistics
# -------------------------------
mean_flow = pdf['Flow_Rate'].mean()
std_flow = pdf['Flow_Rate'].std()

print("\nMean Flow:", mean_flow)
print("Std Dev:", std_flow)

# -------------------------------
# 5. Tune Threshold (k)
# -------------------------------
best_k = None
best_f1 = 0
results = []

k_values = [0.5, 0.8, 1.0, 1.2, 1.5, 1.8, 2.0]

for k in k_values:
    threshold = mean_flow + k * std_flow

    pdf['Predicted_Leak'] = (pdf['Flow_Rate'] > threshold).astype(int)

    acc = accuracy_score(pdf['Leakage_Flag'], pdf['Predicted_Leak'])
    prec = precision_score(pdf['Leakage_Flag'], pdf['Predicted_Leak'], zero_division=0)
    rec = recall_score(pdf['Leakage_Flag'], pdf['Predicted_Leak'], zero_division=0)
    f1 = f1_score(pdf['Leakage_Flag'], pdf['Predicted_Leak'], zero_division=0)

    results.append((k, acc, prec, rec, f1))

    if f1 > best_f1:
        best_f1 = f1
        best_k = k

# -------------------------------
# 6. Print Tuning Results
# -------------------------------
print("\nTuning Results:")
for r in results:
    print(f"k={r[0]} | Accuracy={round(r[1],4)} | Precision={round(r[2],4)} | Recall={round(r[3],4)} | F1={round(r[4],4)}")

print("\nBest k selected:", best_k)

# -------------------------------
# 7. Apply Best k
# -------------------------------
threshold = mean_flow + best_k * std_flow
pdf['Predicted_Leak'] = (pdf['Flow_Rate'] > threshold).astype(int)

# -------------------------------
# 8. Final Metrics
# -------------------------------
accuracy = accuracy_score(pdf['Leakage_Flag'], pdf['Predicted_Leak'])
precision = precision_score(pdf['Leakage_Flag'], pdf['Predicted_Leak'], zero_division=0)
recall = recall_score(pdf['Leakage_Flag'], pdf['Predicted_Leak'], zero_division=0)
f1 = f1_score(pdf['Leakage_Flag'], pdf['Predicted_Leak'], zero_division=0)

print("\nFinal Model Performance (Optimized):")
print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))

# -------------------------------
# 9. Leak Count
# -------------------------------
leaks_detected = pdf['Predicted_Leak'].sum()
print("Total leaks detected:", leaks_detected)

# -------------------------------
# 10. Graph 1: k vs F1 Score
# -------------------------------
k_list = [r[0] for r in results]
f1_list = [r[4] for r in results]

plt.figure()
plt.plot(k_list, f1_list, marker='o')
plt.scatter(best_k, best_f1)

plt.title("k vs F1 Score")
plt.xlabel("k value")
plt.ylabel("F1 Score")

plt.savefig("k_vs_f1.png")
plt.show()

# -------------------------------
# 11. Graph 2: Flow vs Threshold
# -------------------------------
plt.figure()

# Plot normal vs leak points
normal = pdf[pdf['Predicted_Leak'] == 0]
leak = pdf[pdf['Predicted_Leak'] == 1]

plt.scatter(normal.index, normal['Flow_Rate'], label="Normal")
plt.scatter(leak.index, leak['Flow_Rate'], label="Leak")

# Threshold line
plt.axhline(y=threshold, linestyle='--', label="Threshold")

plt.title("Leak Detection using Threshold")
plt.xlabel("Data Index")
plt.ylabel("Flow Rate")

plt.legend()

plt.savefig("threshold_leaks.png")
plt.show()

# -------------------------------
# 12. Save Output
# -------------------------------
pdf.to_csv("detected_leaks.csv", index=False)

# -------------------------------
# 13. Stop Spark
# -------------------------------
spark.stop()