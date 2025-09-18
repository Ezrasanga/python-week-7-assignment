# analyzing_data.py
# Analyzing Data with Pandas and Visualizing Results with Matplotlib (using iris.data file)

import pandas as pd
import matplotlib.pyplot as plt

# ----------------------------
# Task 1: Load and Explore the Dataset
# ----------------------------

# Define column names (from iris.names documentation)
columns = ["sepal_length", "sepal_width", "petal_length", "petal_width", "species"]

# Load the dataset from iris.data
df = pd.read_csv("iris.data", header=None, names=columns)

# Display first few rows
print("First 5 rows of dataset:")
print(df.head(), "\n")

# Display info about dataset
print("Dataset info:")
print(df.info(), "\n")

# Check for missing values
print("Missing values per column:")
print(df.isnull().sum(), "\n")

# ----------------------------
# Task 2: Basic Data Analysis
# ----------------------------

# Summary statistics
print("Summary statistics:")
print(df.describe(), "\n")

# Grouping by species and calculating mean of numerical columns
print("Mean values per species:")
print(df.groupby('species').mean(), "\n")

# Example: interesting observation
print("Observation: Virginica flowers generally have larger petal dimensions compared to Setosa.\n")

# ----------------------------
# Task 3: Data Visualization
# ----------------------------

# Line chart: Example with cumulative sepal length
df['sepal_length'].cumsum().plot(kind='line', title="Cumulative Sepal Length")
plt.xlabel("Index")
plt.ylabel("Cumulative Sepal Length")
plt.show()

# Bar chart: Average petal length per species
df.groupby('species')['petal_length'].mean().plot(kind='bar', title="Average Petal Length per Species")
plt.ylabel("Average Petal Length")
plt.show()

# Histogram: Distribution of sepal length
df['sepal_length'].plot(kind='hist', bins=20, title="Sepal Length Distribution")
plt.xlabel("Sepal Length")
plt.show()

# Scatter plot: Sepal length vs Petal length
df.plot(kind='scatter', x='sepal_length', y='petal_length', title="Sepal Length vs Petal Length")
plt.show()
