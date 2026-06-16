#------------------------------------------------------------------------------
# File Name    : BaggingRegressionCalifornia.py
# Description  : Implementation of Bagging Regression using Decision Tree
#                Regressor on California Housing Dataset. The program
#                trains a Bagging Regressor model and evaluates its
#                performance using Mean Squared Error and R² Score.
# Author       : Kartik Ganesh Jare
# Date         : 24/04/2026
#------------------------------------------------------------------------------

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import BaggingRegressor
from sklearn.metrics import mean_squared_error,r2_score

#------------------------------------------------------------------------------
# Step 1 : Load the Dataset
#
# Read California Housing dataset from CSV file.
#------------------------------------------------------------------------------

df = pd.read_csv("california_housing.csv")

print("Shape of dataset : ",df.shape)
print("Frist 5 records : ",df.head())

#------------------------------------------------------------------------------
# Step 2 : Separate Features and Labels
#
# X contains input features.
# Y contains target house price values.
#------------------------------------------------------------------------------

X = df.drop("target",axis=1)
Y = df["target"]

#------------------------------------------------------------------------------
# Step 3 : Split Dataset into Training and Testing Sets
#
# Training Data : 80%
# Testing Data  : 20%
#------------------------------------------------------------------------------

X_train,X_test,Y_train,Y_test = train_test_split(X,Y,test_size=0.2,random_state=42)

#------------------------------------------------------------------------------
# Step 4 : Create Base Regression Model
#
# Decision Tree Regressor is used as the base estimator.
#------------------------------------------------------------------------------

base_model = DecisionTreeRegressor(random_state=42)

#------------------------------------------------------------------------------
# Step 5 : Create Bagging Regression Model
#
# n_estimators specifies the number of Decision Trees.
#------------------------------------------------------------------------------

bagging_model = BaggingRegressor(
    estimator=base_model,
    n_estimators=10,
    random_state=42
)

#------------------------------------------------------------------------------
# Step 6 : Train Bagging Regression Model
#
# Fit the Bagging Regressor using training data.
#------------------------------------------------------------------------------

bagging_model.fit(X_train,Y_train)

#------------------------------------------------------------------------------
# Step 7 : Test Bagging Regression Model
#
# Predict target values for testing dataset.
#------------------------------------------------------------------------------

Y_pred = bagging_model.predict(X_test)

#------------------------------------------------------------------------------
# Step 8 : Evaluate Bagging Regression Model
#
# Mean Squared Error : Measures prediction error.
# R² Score           : Measures goodness of fit.
#------------------------------------------------------------------------------

print("MeanSauaredError : ",mean_squared_error(Y_test,Y_pred))
print("R square : ",r2_score(Y_test,Y_pred))