# Task 2: Exploratory Data Analysis (EDA)

# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create folders if they don't exist
os.makedirs("images", exist_ok=True)
os.makedirs("output", exist_ok=True)

# Load the dataset
df = pd.read_csv("dataset/Titanic-Dataset.csv")

# Display first 5 rows
print("First 5 Rows:")
print(df.head())

# Dataset Information
print("\nDataset Information:")
df.info()

# Summary Statistics
print("\nSummary Statistics:")
print(df.describe())

# Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# -------------------------------
# Histograms
# -------------------------------
df.hist(figsize=(12, 10))
plt.tight_layout()
plt.savefig("images/histograms.png", dpi=300, bbox_inches="tight")
plt.show()

# -------------------------------
# Boxplots
# -------------------------------
plt.figure(figsize=(10, 6))
sns.boxplot(data=df.select_dtypes(include=np.number))
plt.xticks(rotation=45)
plt.title("Boxplots of Numerical Features")
plt.savefig("images/boxplots.png", dpi=300, bbox_inches="tight")
plt.show()

# -------------------------------
# Correlation Matrix
# -------------------------------
plt.figure(figsize=(10, 8))
sns.heatmap(
    df.select_dtypes(include=np.number).corr(),
    annot=True,
    cmap="coolwarm"
)
plt.title("Correlation Matrix")
plt.savefig("images/correlation_matrix.png", dpi=300, bbox_inches="tight")
plt.show()

# -------------------------------
# Pairplot
# -------------------------------
pair_plot = sns.pairplot(
    df[['Survived', 'Pclass', 'Age', 'Fare']].dropna()
)
pair_plot.savefig("images/pairplot.png", dpi=300)
plt.show()

# -------------------------------
# Save Summary Statistics
# -------------------------------
summary = df.describe()
summary.to_csv("output/summary_statistics.csv", index=True)

print("\nSummary statistics saved successfully!")

# -------------------------------
# Basic Observations
# -------------------------------
print("\nBasic Observations:")
print("1. Age contains missing values.")
print("2. Fare contains outliers.")
print("3. Most passengers traveled in 3rd class.")
print("4. Higher-class passengers had better survival rates.")
print("5. Fare distribution is right-skewed.")

print("\nEDA Completed Successfully!")