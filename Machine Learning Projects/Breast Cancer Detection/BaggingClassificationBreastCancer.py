#------------------------------------------------------------------------------
# File Name    : BaggingBreastCancer.py
# Description  : Implementation of Bagging Ensemble Learning using
#                Decision Tree Classifier on Breast Cancer Dataset.
#                The program loads the dataset, trains a Bagging model,
#                performs predictions, and evaluates the model using
#                accuracy score and confusion matrix.
# Author       : Kartik Ganesh Jare
# Date         : 20/04/2026
#------------------------------------------------------------------------------

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix

#------------------------------------------------------------------------------
# Step 1 : Load the dataset
#
# Read the Breast Cancer dataset from CSV file into a DataFrame.
# Display dataset dimensions and first few records for verification.
#------------------------------------------------------------------------------

df = pd.read_csv("breast_cancer.csv")

print("Shape of dataset : ",df.shape)
print("Frist 5 records : ",df.head())

#------------------------------------------------------------------------------
# Step 2 : Separate features and labels
#
# X contains all independent variables (input features).
# Y contains the dependent variable (target/output label).
#------------------------------------------------------------------------------

X = df.drop("target",axis=1)
Y = df["target"]

#------------------------------------------------------------------------------
# Step 3 : Split dataset into training and testing sets
#
# Training Data : 80%
# Testing Data  : 20%
#
# random_state is used to ensure reproducibility of results.
#------------------------------------------------------------------------------

X_train,X_test,Y_train,Y_test = train_test_split(X,Y,test_size=0.2,random_state=42)

#------------------------------------------------------------------------------
# Step 4 : Create Base Model
#
# Decision Tree is used as the base estimator for the Bagging ensemble.
#------------------------------------------------------------------------------

base_model = DecisionTreeClassifier(random_state=42)

#------------------------------------------------------------------------------
# Step 5 : Create Bagging Model
#
# estimator     : Base model used in each bootstrap sample.
# n_estimators  : Number of decision trees to be created.
# random_state  : Ensures consistent results across executions.
#------------------------------------------------------------------------------

bagging_model = BaggingClassifier(
    estimator=base_model,
    n_estimators=10,
    random_state=42
)

#------------------------------------------------------------------------------
# Step 6 : Train Bagging Model
#
# Fit the Bagging ensemble using training data.
#------------------------------------------------------------------------------

bagging_model.fit(X_train,Y_train)

#------------------------------------------------------------------------------
# Step 7 : Test Bagging Model
#
# Perform predictions on unseen testing data.
#------------------------------------------------------------------------------

Y_pred = bagging_model.predict(X_test)

#------------------------------------------------------------------------------
# Step 8 : Evaluate Bagging Model
#
# Accuracy Score    : Overall prediction accuracy.
# Confusion Matrix  : Detailed classification performance.
#------------------------------------------------------------------------------

print("Bagging Accuracy : ",accuracy_score(Y_test,Y_pred))

print("Confustion matrix : ")
print(confusion_matrix(Y_test,Y_pred))