import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================
# STEP 1: Load the CSV File
# ============================================

# Dynamically find the CSV path
base_dir = os.path.dirname(os.path.dirname(__file__))  # goes up from 'ml'
csv_path = os.path.join(base_dir, 'data', 'heart.csv')  # points to data/heart.csv

# Read dataset
df = pd.read_csv(csv_path)
print("✅ CSV loaded successfully with shape:", df.shape)

# ============================================
# STEP 2: Basic Info and Statistics
# ============================================
print("\n🔹 First 5 rows of dataset:")
print(df.head())

print("\n🔹 Dataset Info:")
print(df.info())

print("\n🔹 Missing Values:")
print(df.isnull().sum())

print("\n🔹 Statistical Summary:")
print(df.describe())

# ============================================
# STEP 3: Univariate Analysis
# ============================================
print("\n📊 Generating Univariate Graphs...")

# Continuous numerical columns
num_cols = ['Age', 'RestingBP', 'Cholesterol', 'MaxHR', 'Oldpeak']

for col in num_cols:
    plt.figure(figsize=(6,4))
    sns.histplot(df[col], kde=True, color='royalblue')
    plt.title(f'Distribution of {col}')
    plt.tight_layout()
    plt.show()

# Categorical columns
cat_cols = ['Sex', 'ChestPainType', 'RestingECG', 'ExerciseAngina', 'ST_Slope', 'HeartDisease']

for col in cat_cols:
    plt.figure(figsize=(6,4))
    sns.countplot(x=col, data=df, palette='coolwarm')
    plt.title(f'Count of {col}')
    plt.tight_layout()
    plt.show()

# ============================================
# STEP 4: Bivariate Analysis
# ============================================
print("\n📈 Generating Bivariate Graphs...")

# Numerical vs Target
for col in num_cols:
    plt.figure(figsize=(6,4))
    sns.boxplot(x='HeartDisease', y=col, data=df, palette='Set2')
    plt.title(f'{col} vs Heart Disease')
    plt.tight_layout()
    plt.show()

# Categorical vs Target
for col in cat_cols:
    if col != 'HeartDisease':
        plt.figure(figsize=(6,4))
        sns.countplot(x=col, hue='HeartDisease', data=df, palette='Spectral')
        plt.title(f'{col} vs Heart Disease')
        plt.tight_layout()
        plt.show()

# ============================================
# STEP 5: Multivariate Analysis
# ============================================
print("\n📊 Generating Multivariate Graphs...")

plt.figure(figsize=(10,8))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Heatmap')
plt.tight_layout()
plt.show()

# Pairplot for major numeric variables
sns.pairplot(df, vars=num_cols, hue='HeartDisease', palette='husl')
plt.show()

# ============================================
# STEP 6: Insights Summary
# ============================================
print("\n✅ EDA Completed Successfully!")
print("🔹 Use the graphs above to identify patterns, relationships, and variable importance.")
print("🔹 Next step: you can save these visuals or integrate insights into your Django dashboard.")
