import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset
df = pd.read_csv("customer_data.csv")

# Display First 5 Records
print("\nCUSTOMER DATA")
print(df.head())

# Dataset Information
print("\nDATASET INFORMATION")
df.info()

# Dataset Statistics
print("\nCUSTOMER STATISTICS")
print(df.describe())

# Check Missing Values
print("\nMISSING VALUES")
print(df.isnull().sum())

# Gender Distribution
print("\nGENDER DISTRIBUTION")
print(df["Gender"].value_counts())

# Average Annual Income
print("\nAVERAGE ANNUAL INCOME:")
print(df["AnnualIncome"].mean())

# Average Spending Score
print("\nAVERAGE SPENDING SCORE:")
print(df["SpendingScore"].mean())


# Visualization 1: Gender Distribution
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="Gender")
plt.title("Customer Gender Distribution")
plt.xlabel("Gender")
plt.ylabel("Number of Customers")
plt.savefig("gender_distribution.png")
plt.close()


# Visualization 2: Annual Income Distribution
plt.figure(figsize=(7, 4))
sns.histplot(data=df, x="AnnualIncome", bins=10, kde=True)
plt.title("Annual Income Distribution")
plt.xlabel("Annual Income")
plt.ylabel("Number of Customers")
plt.savefig("income_distribution.png")
plt.close()


# Visualization 3: Spending Score Distribution
plt.figure(figsize=(7, 4))
sns.histplot(data=df, x="SpendingScore", bins=10, kde=True)
plt.title("Customer Spending Score Distribution")
plt.xlabel("Spending Score")
plt.ylabel("Number of Customers")
plt.savefig("spending_distribution.png")
plt.close()


# Visualization 4: Income vs Spending
plt.figure(figsize=(7, 5))
sns.scatterplot(
    data=df,
    x="AnnualIncome",
    y="SpendingScore",
    hue="Gender"
)
plt.title("Annual Income vs Spending Score")
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.savefig("income_vs_spending.png")
plt.close()


print("\nCUSTOMER DATA ANALYSIS COMPLETED!")
print("All four graphs saved successfully!")

# STEP 5: CUSTOMER SEGMENTATION USING K-MEANS

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Select Features for Clustering
X = df[["AnnualIncome", "SpendingScore"]]

# Standardize Data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Elbow Method
inertia = []

for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)

# Elbow Graph
plt.figure(figsize=(7, 5))
plt.plot(range(1, 11), inertia, marker="o")
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")
plt.savefig("elbow_method.png")
plt.close()

# Apply K-Means Clustering
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X_scaled)

# Display Customer Segments
print("\nCUSTOMER SEGMENTATION RESULTS")
print(df[["CustomerID", "AnnualIncome", "SpendingScore", "Cluster"]])

# Cluster Summary
print("\nCLUSTER SUMMARY")
print(df.groupby("Cluster")[["AnnualIncome", "SpendingScore"]].mean())

# Visualize Customer Segments
plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=df,
    x="AnnualIncome",
    y="SpendingScore",
    hue="Cluster",
    palette="viridis",
    s=100
)

plt.title("Customer Segmentation Using K-Means")
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.savefig("customer_segments.png")
plt.close()

# Save Segmented Dataset
df.to_csv("segmented_customers.csv", index=False)

print("\nCUSTOMER SEGMENTATION COMPLETED!")
print("Segmented dataset saved successfully!")