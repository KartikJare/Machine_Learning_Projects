#######################################################################
# File Name    : diabetescasestudy.py
# Description  : Machine Learning based Diabetes Prediction System.
#                The program performs data preprocessing, handles
#                missing values, standardizes features, trains multiple
#                classification models, compares their accuracies, and
#                generates prediction results in a CSV file.
# Author       : Kartik Ganesh Jare
# Date         : 03/04/2026
#######################################################################

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import accuracy_score

#----------------------------------------------------------------------
# Step 1 : Load Dataset
#
# Read the diabetes dataset from CSV file into a DataFrame.
# Display sample records for verification.
#----------------------------------------------------------------------

df = pd.read_csv("diabetes.csv")

print("First 5 rows of dataset:")
print(df.head())

#----------------------------------------------------------------------
# Step 2 : Dataset Information
#
# Display dataset structure, data types, missing values,
# and statistical summary.
#----------------------------------------------------------------------

print("Dataset Information:")
print(df.info())

print("Missing Values:")
print(df.isnull().sum())

print("Statistical Summary:")
print(df.describe())

#----------------------------------------------------------------------
# Step 3 : Visualize Outliers
#
# Generate boxplots for all features to identify potential
# outliers and abnormal data distributions.
#----------------------------------------------------------------------

plt.figure(figsize=(12,6))
sns.boxplot(data=df)
plt.xticks(rotation=90)
plt.show()

#----------------------------------------------------------------------
# Step 4 : Handle Missing Values
#
# Replace invalid zero values with NaN and fill missing
# values using column mean.
#----------------------------------------------------------------------

cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']

for col in cols:
    df[col] = df[col].replace(0, np.nan)
    df[col].fillna(df[col].mean(), inplace=True)

#----------------------------------------------------------------------
# Step 5 : Separate Features and Target Variable
#
# X contains independent variables.
# Y contains diabetes outcome labels.
#----------------------------------------------------------------------

X = df.drop(columns=['Outcome'])
Y = df['Outcome']

#----------------------------------------------------------------------
# Step 6 : Feature Scaling
#
# Standardize features to improve model performance.
#----------------------------------------------------------------------

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

#----------------------------------------------------------------------
# Step 7 : Split Dataset
#
# Training Data : 80%
# Testing Data  : 20%
#
# random_state ensures reproducibility.
#----------------------------------------------------------------------

X_train, X_test, Y_train, Y_test = train_test_split(
    X_scaled, Y, test_size=0.2, random_state=42
)

#----------------------------------------------------------------------
# Step 8 : Train Logistic Regression Model
#
# Fit Logistic Regression classifier and generate predictions.
#----------------------------------------------------------------------

lr = LogisticRegression()
lr.fit(X_train, Y_train)
Y_pred_lr = lr.predict(X_test)

#----------------------------------------------------------------------
# Step 9 : Train K-Nearest Neighbors Model
#
# Fit KNN classifier and generate predictions.
#----------------------------------------------------------------------

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, Y_train)
Y_pred_knn = knn.predict(X_test)

#----------------------------------------------------------------------
# Step 10 : Train Decision Tree Model
#
# Fit Decision Tree classifier and generate predictions.
#----------------------------------------------------------------------

dt = DecisionTreeClassifier()
dt.fit(X_train, Y_train)
Y_pred_dt = dt.predict(X_test)

#----------------------------------------------------------------------
# Step 11 : Evaluate Model Performance
#
# Compare accuracy scores of all trained models.
#----------------------------------------------------------------------

print("Logistic Regression Accuracy :", accuracy_score(Y_test, Y_pred_lr))
print("KNN Accuracy :", accuracy_score(Y_test, Y_pred_knn))
print("Decision Tree Accuracy :", accuracy_score(Y_test, Y_pred_dt))

#----------------------------------------------------------------------
# Step 12 : Generate Final Predictions
#
# Use Logistic Regression model for final prediction output.
#----------------------------------------------------------------------

final_predictions = lr.predict(X_test)

#----------------------------------------------------------------------
# Step 13 : Create Prediction DataFrame
#
# Store actual and predicted values for comparison.
#----------------------------------------------------------------------

output = pd.DataFrame({
    "Actual": Y_test.values,
    "Predicted": final_predictions
})

#----------------------------------------------------------------------
# Step 14 : Export Predictions
#
# Save prediction results into a CSV file.
#----------------------------------------------------------------------

output.to_csv("predictions.csv", index=False)

print("\nPredictions saved successfully in predictions.csv")