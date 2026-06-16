#------------------------------------------------------------------------------
# File Name    : CalifirniaHousingDataPreparation.py
# Description  : Dataset preparation utility for California Housing Dataset.
#                The program downloads the California Housing dataset from
#                Scikit-Learn, converts it into a Pandas DataFrame, adds
#                the target variable, and exports the dataset into a CSV file
#                for further Machine Learning and Deep Learning projects.
# Author       : Kartik Ganesh Jare
# Date         : 24/04/2026
#------------------------------------------------------------------------------

import pandas as pd
from sklearn.datasets import fetch_california_housing

#------------------------------------------------------------------------------
# Step 1 : Load California Housing Dataset
#
# Fetch the California Housing dataset from Scikit-Learn.
#------------------------------------------------------------------------------

data = fetch_california_housing()

#------------------------------------------------------------------------------
# Step 2 : Convert Dataset into DataFrame
#
# Create a DataFrame using feature values and feature names.
#------------------------------------------------------------------------------

df = pd.DataFrame(data.data,columns=data.feature_names)

#------------------------------------------------------------------------------
# Step 3 : Add Target Variable
#
# Append the target column containing house price values.
#------------------------------------------------------------------------------

df["target"] = data.target

#------------------------------------------------------------------------------
# Step 4 : Export Dataset to CSV File
#
# Save the prepared dataset into a CSV file for future use.
#------------------------------------------------------------------------------

df.to_csv("california_housing.csv",index=False)

#------------------------------------------------------------------------------
# Step 5 : Display Success Message
#
# Confirm successful creation of dataset file.
#------------------------------------------------------------------------------

print("california_housing.csv file gets created successfully")