import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans 

df = pd.read_csv("data/menu.csv")

df.head()

print(df.shape)

df.info()

df.isnull().sum()

features = [
    'Calories', 'Total Fat', 'Saturated Fat',
    'Cholesterol', 'Sodium', 'Carbohydrates',
    'Sugars', 'Protein'
]

data = df[features]

data.describe()

scaler = StandardScaler()
scaled_data = scaler.fit_transform(data)

wcss = []

for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(scaled_data)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(8,5))
plt.plot(range(1, 11), wcss, marker='o')
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.title("Elbow Method for Optimal K")
plt.show()

kmeans = KMeans(n_clusters=4, random_state=42)
df['Cluster'] = kmeans.fit_predict(scaled_data)

plt.figure(figsize=(8,5))
sns.scatterplot(
    x=df['Calories'],
    y=df['Protein'],
    hue=df['Cluster'],
    palette='Set1'
)
plt.title("Customer Segmentation Based on Nutrition")
plt.xlabel("Calories")
plt.ylabel("Protein")
plt.show()

cluster_summary = df.groupby('Cluster')[features].mean()
cluster_summary

plt.figure(figsize=(8,5))
sns.scatterplot(
    x=df['Protein'],
    y=df['Calories'],
    hue=df['Cluster'],
    palette='Dark2'
)
plt.title("Protein vs Calories Segmentation")
plt.xlabel("Protein")
plt.ylabel("Calories")
plt.show()

plt.figure(figsize=(7,5))
df.groupby('Cluster')['Calories'].mean().plot(kind='bar')
plt.title("Average Calories per Cluster")
plt.xlabel("Cluster")
plt.ylabel("Average Calories")
plt.show()

plt.figure(figsize=(7,5))
df.groupby('Cluster')['Protein'].mean().plot(kind='bar')
plt.title("Average Protein per Cluster")
plt.xlabel("Cluster")
plt.ylabel("Average Protein")
plt.show()

