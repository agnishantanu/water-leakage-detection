Scalable Water Leakage Detection using Apache Spark

Overview



This project presents a scalable data-driven system for detecting water leakages in large-scale pipeline networks. It leverages Apache Hadoop (HDFS) for distributed storage and Apache Spark (PySpark) for processing sensor data efficiently. The system uses statistical anomaly detection to identify abnormal flow patterns indicative of leakage.



The primary objective is to design a solution that is both computationally efficient and interpretable, making it suitable for real-world smart water management systems.



Problem Statement



Water distribution networks generate large volumes of sensor data, including flow rate, pressure, and operational parameters. Detecting leakages in such environments is challenging due to:



High data volume and velocity

Imbalanced datasets (few leak events compared to normal conditions)

Need for real-time or near real-time detection



This project addresses these challenges using a scalable architecture and a statistically grounded detection approach.



Approach



The system uses statistical thresholding based on:



Threshold=μ+k⋅σ



Where:



μ is the mean flow rate

σ is the standard deviation

k is a tunable parameter



Any data point exceeding this threshold is classified as a potential leakage event.



The value of k is optimized using F1 score to balance detection sensitivity and false positives.



Technology Stack

Apache Hadoop (HDFS) – Distributed storage

Apache Spark (PySpark) – Distributed data processing

Python – Core implementation

Pandas – Data handling

Matplotlib – Visualization

Dataset Description



The dataset consists of simulated sensor readings from a water pipeline network, including:



Pressure

Flow Rate

Temperature

Vibration

RPM

Operational Hours

Location details (Zone, Block, Pipe)

Latitude and Longitude

Leakage Flag (Ground truth)

System Workflow

Data is stored in HDFS

Spark reads the dataset in a distributed manner

Statistical parameters (mean and standard deviation) are computed

Threshold is calculated using optimized k

Leakage events are detected

Model performance is evaluated using classification metrics

Results are visualized

Results



Final optimized model performance:



Accuracy: 0.8354

Precision: 0.2642

Recall: 0.8669

F1 Score: 0.4049



The model achieves high recall, ensuring that most leakage events are detected. This is critical in real-world systems where missing a leak can lead to significant water loss and infrastructure damage.



Key Insights

The system prioritizes recall over precision to minimize missed leak events

Statistical thresholding provides a simple yet effective anomaly detection method

Apache Spark enables scalable processing of large datasets

The model is interpretable and does not rely on complex black-box algorithms

How to Run

1\. Start Hadoop (HDFS)

cd C:\\hadoop\\hadoop-3.3.6\\sbin

.\\start-dfs.cmd

2\. Upload dataset to HDFS

cd C:\\hadoop\\hadoop-3.3.6\\bin

.\\hdfs dfs -mkdir /water\_project

.\\hdfs dfs -put path\\to\\dataset.csv /water\_project/

3\. Run Spark job

cd path\\to\\project

spark-submit --conf spark.pyspark.python=python water\_leak\_detection\_project.py

Project Structure

water-leakage-detection/

│

├── water\_leak\_detection\_project.py

├── dataset\_sample.csv

├── README.md

├── requirements.txt

└── results/

&#x20;   ├── threshold\_graph.png

&#x20;   └── k\_vs\_f1.png

Limitations

Lower precision due to higher sensitivity (false positives)

Assumes approximately normal distribution of flow data

Does not incorporate temporal patterns or seasonality

No real-time streaming or deployment layer

Future Work

Integration with time-series models (LSTM/ARIMA)

Real-time streaming using Apache Kafka and Spark Streaming

Deployment via REST APIs or dashboards

Hybrid models combining statistical and machine learning approaches

Improved precision through feature engineering

Conclusion



This project demonstrates a scalable and interpretable approach to water leakage detection using big data technologies. While simpler than advanced machine learning models, the system is effective in identifying leakage events and can be extended for real-world deployment with additional enhancements.



Author: Shantanu Agnihotri



