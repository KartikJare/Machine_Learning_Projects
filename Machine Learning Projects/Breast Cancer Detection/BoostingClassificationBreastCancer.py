#------------------------------------------------------------------------------
# File Name    : BoostingClassificationBreastCancer.py
# Description  : Implementation of AdaBoost Classification on the
#                Breast Cancer Dataset. The program loads the dataset,
#                trains an AdaBoost model, performs predictions,
#                and evaluates model performance using Accuracy Score
#                and Confusion Matrix.
# Author       : Kartik Ganesh Jare
# Date         : 20/04/2026
#------------------------------------------------------------------------------

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix

#------------------------------------------------------------------------------
# Step 1 : Load the Dataset
#
# Read the Breast Cancer dataset from CSV file and display
# basic dataset information.
#------------------------------------------------------------------------------

df = pd.read_csv("breast_cancer.csv")

print("Shape of dataset : ",df.shape)
print("Frist 5 records : ",df.head())

#------------------------------------------------------------------------------
# Step 2 : Separate Features and Labels
#
# X contains input features.
# Y contains output labels.
#------------------------------------------------------------------------------

X = df.drop("target",axis=1)
Y = df["target"]

#------------------------------------------------------------------------------
# Step 3 : Split Dataset into Training and Testing Sets
#
# Training Data : 80%
# Testing Data  : 20%
#
# random_state ensures reproducibility.
#------------------------------------------------------------------------------

X_train,X_test,Y_train,Y_test = train_test_split(X,Y,test_size=0.2,random_state=42)

#------------------------------------------------------------------------------
# Step 4 : Create Boosting Model (AdaBoost)
#
# n_estimators : Number of weak learners.
# learning_rate: Contribution of each weak learner.
# random_state : Ensures consistent execution results.
#------------------------------------------------------------------------------

boost_model = AdaBoostClassifier(
    n_estimators=50,
    learning_rate=1.0,
    random_state=42
)

#------------------------------------------------------------------------------
# Step 5 : Train Boosting Model
#
# Fit the AdaBoost model using training data.
#------------------------------------------------------------------------------

boost_model.fit(X_train,Y_train)

#------------------------------------------------------------------------------
# Step 6 : Test Boosting Model
#
# Predict target values for testing data.
#------------------------------------------------------------------------------

Y_pred = boost_model.predict(X_test)

#------------------------------------------------------------------------------
# Step 7 : Evaluate Boosting Model
#
# Accuracy Score   : Measures overall prediction accuracy.
# Confusion Matrix : Displays classification performance.
#------------------------------------------------------------------------------

print("Booting Accuracy : ",accuracy_score(Y_test,Y_pred))

print("Confustion matrix : ")
print(confusion_matrix(Y_test,Y_pred))