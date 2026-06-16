#------------------------------------------------------------------------------
# File Name    : BoostingRegressionCalifornia.py
# Description  : Implementation of Gradient Boosting Regression on the
#                California Housing Dataset. The program trains a
#                Gradient Boosting Regressor and evaluates its
#                performance using Mean Squared Error and R² Score.
# Author       : Kartik Ganesh Jare
# Date         : 24/04/2026
#------------------------------------------------------------------------------

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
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
# Step 4 : Create Gradient Boosting Regression Model
#
# n_estimators  : Number of boosting stages.
# learning_rate : Controls contribution of each stage.
# max_depth     : Maximum depth of individual regression trees.
#------------------------------------------------------------------------------

boost_model = GradientBoostingRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    random_state=42
)

#------------------------------------------------------------------------------
# Step 5 : Train Gradient Boosting Regression Model
#
# Fit the model using training dataset.
#------------------------------------------------------------------------------

boost_model.fit(X_train,Y_train)

#------------------------------------------------------------------------------
# Step 6 : Test Gradient Boosting Regression Model
#
# Predict target values using testing dataset.
#------------------------------------------------------------------------------

Y_pred = boost_model.predict(X_test)

#------------------------------------------------------------------------------
# Step 7 : Evaluate Gradient Boosting Regression Model
#
# Mean Squared Error : Measures prediction error.
# R² Score           : Measures model performance.
#------------------------------------------------------------------------------

print("MeanSauaredError : ",mean_squared_error(Y_test,Y_pred))
print("R square : ",r2_score(Y_test,Y_pred))