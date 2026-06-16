#------------------------------------------------------------------------------
# File Name    : BaggingRandomForestBreastCancer.py
# Description  : Implementation of Random Forest Classification on the
#                Breast Cancer Dataset. The program loads the dataset,
#                performs data preprocessing, trains a Random Forest model,
#                generates predictions, and evaluates model performance
#                using Accuracy Score and Confusion Matrix.
# Author       : Kartik Ganesh Jare
# Date         : 20/04/2026
#------------------------------------------------------------------------------

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix

#------------------------------------------------------------------------------
# Step 1 : Load the Dataset
#
# Read the Breast Cancer dataset from CSV file and display
# basic information for verification.
#------------------------------------------------------------------------------

df = pd.read_csv("breast_cancer.csv")

print("Shape of dataset : ",df.shape)
print("Frist 5 records : ",df.head())

#------------------------------------------------------------------------------
# Step 2 : Separate Features and Labels
#
# X contains input features.
# Y contains target labels.
#------------------------------------------------------------------------------

X = df.drop("target",axis=1)
Y = df["target"]

#------------------------------------------------------------------------------
# Step 3 : Split Dataset into Training and Testing Sets
#
# Training Data : 80%
# Testing Data  : 20%
#
# random_state ensures reproducible results.
#------------------------------------------------------------------------------

X_train,X_test,Y_train,Y_test = train_test_split(X,Y,test_size=0.2,random_state=42)

#------------------------------------------------------------------------------
# Step 4 : Create Random Forest Model
#
# n_estimators specifies the number of trees in the forest.
# random_state ensures consistent model behavior.
#------------------------------------------------------------------------------

rf_model = RandomForestClassifier(
    n_estimators=10,
     random_state=42
)

#------------------------------------------------------------------------------
# Step 5 : Train Model
#
# Train the Random Forest model using training data.
#------------------------------------------------------------------------------

rf_model.fit(X_train,Y_train)

#------------------------------------------------------------------------------
# Step 6 : Test Model
#
# Generate predictions for testing data.
#------------------------------------------------------------------------------

Y_pred = rf_model.predict(X_test)

#------------------------------------------------------------------------------
# Step 7 : Evaluate Model
#
# Accuracy Score   : Overall prediction accuracy.
# Confusion Matrix : Classification performance summary.
#------------------------------------------------------------------------------

print("Bagging Accuracy : ",accuracy_score(Y_test,Y_pred))

print("Confustion matrix : ")
print(confusion_matrix(Y_test,Y_pred))