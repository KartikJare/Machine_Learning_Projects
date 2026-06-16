#------------------------------------------------------------------------------
# File Name    : WineClassifierKNN.py
# Description  : Wine Classification System using K-Nearest Neighbors (KNN).
#                This application loads the Wine dataset, performs data
#                preprocessing, feature scaling, hyperparameter tuning,
#                model training, performance evaluation, and visualization.
#
#                Major Functionalities:
#                1. Dataset Loading
#                2. Data Cleaning
#                3. Feature and Target Selection
#                4. Dataset Splitting
#                5. Feature Scaling
#                6. Hyperparameter Tuning (K Selection)
#                7. Accuracy Visualization
#                8. KNN Model Training
#                9. Model Evaluation
#               10. Confusion Matrix Generation
#               11. Classification Report Generation
#
# Author       : Kartik Ganesh Jare
# Date         : 15/04/2026
#------------------------------------------------------------------------------

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
from sklearn.preprocessing import StandardScaler

def MarvellousClassifier(DataPath):
    broder = "-"*40

    # Step 1 : Load the dataset from CSV file

    print(broder)
    print("Step 1 : Load the dataset from CSV file")
    print(broder) 
    
    df = pd.read_csv(DataPath)
    print(broder)
    print("Some entries from the dataset : ")
    print(df.head)
    print(broder)

    # Step 2 : Clean the dataset by removing empty rows

    print(broder)
    print("Step 2 : Clean the dataset by removing empty rows")
    print(broder) 

    df.dropna(inplace=True)
    print("Total record : ",df.shape[0])
    print("Total Cloums : ",df.shape[1])
    
    # Step 3 : Separate indepemdent & Dependent Variable
    #------------------------------------------------------------------------------
    # Feature Information
    #
    # Input Features :
    # 1. Alcohol
    # 2. Malic Acid
    # 3. Ash
    # 4. Alcalinity of Ash
    # 5. Magnesium
    # 6. Total Phenols
    # 7. Flavanoids
    # 8. Nonflavanoid Phenols
    # 9. Proanthocyanins
    # 10. Color Intensity
    # 11. Hue
    # 12. OD280/OD315 of Diluted Wines
    # 13. Proline
    #
    # Target Variable :
    # Class
    #------------------------------------------------------------------------------

    print(broder)
    print("Step 3 : Separate indepemdent & Dependent Variable")
    print(broder) 

    X = df.drop(columns=['Class'])
    Y = df['Class']

    print("Shape of X : ",X.shape)
    print("Shape of Y : ",Y.shape)

    print(broder)
    print("Input cloumns : ",X.columns.tolist())
    print("Output cloums : Class")

    # Step 4 : Split the dataset for training and testing

    print(broder)
    print("Step 4 : Split the dataset for training and testing")
    print(broder)

    X_train,X_test,Y_tain,Y_test = train_test_split(X,Y,test_size=0.2,random_state=42,stratify=Y)

    print(broder)
    print("Information of training and testing data")
    print("X_train shape : ",X_train.shape)
    print("X_test shape : ",X_test.shape)
    print("Y_train shape : ",Y_tain.shape)
    print("Y_test shape : ",Y_test.shape)

    # Step 5 : Feature Scaling

    print(broder)
    print("Step 5 : Feature Scaling")
    print(broder)

    scalar = StandardScaler()
    # Independent variable scalling
    X_train_scaled = scalar.fit_transform(X_train)
    X_test_scaled = scalar.fit_transform(X_test)

    print("Feature scaling is done")

    #------------------------------------------------------------------------------
    # Step 6 : Explore the multiple values of k 
    #
    # Evaluate multiple K values (1 to 20) and determine
    # the optimal value based on classification accuracy.
    # Hyperparameter tuning (K)
    # Machine learn pipeline
    #------------------------------------------------------------------------------

    print(broder)
    print("Step 6 : Explore the multiple values of k")
    print(broder)

    accuracy_scores = []
    K_values = range(1,21)

    for k in K_values:
        model = KNeighborsClassifier(n_neighbors=k)
        model.fit(X_train_scaled,Y_tain)
        Y_pred = model.predict(X_test_scaled)
        accuracy = accuracy_score(Y_test,Y_pred)
        accuracy_scores.append(accuracy)

    print(broder)
    print("Accuracy report of all K values from 1 to 20")
    for value in accuracy_scores:
        print(value)
    print(broder)

    # Step 7 : Plot graph of K Vs Accuracy 

    print(broder)
    print("Step 7 : Plot graph of K Vs Accuracy")
    print(broder)

    plt.figure(figsize=(8,5)) # size of page
    plt.plot(K_values,accuracy_scores,marker = 'o')
    plt.title("K values vs Accuracy")
    plt.xlabel("Values of K")
    plt.ylabel("Accuracy")
    plt.grid(True)
    plt.xticks(list(K_values))
    plt.show()

    # Step 8 : Find best value of K

    print(broder)
    print("Step 8 : Find best value of K")
    print(broder)

    best_k = list(K_values)[accuracy_scores.index(max(accuracy_scores))] 

    print("Best Values of K is : ",best_k)

    #------------------------------------------------------------------------------
    # Step 9 : Bulid final model using best value of k
    #
    # Create and train the final KNN model using
    # the optimal value of K.
    #------------------------------------------------------------------------------

    print(broder)
    print("Step 9 : Bulid final model using best value of k")
    print(broder)

    finally_model = KNeighborsClassifier(n_neighbors=best_k)

    finally_model.fit(X_train_scaled,Y_tain)
    Y_pred = finally_model.predict(X_test_scaled)

    # Step 10 : Calculate final accuracy

    print(broder)
    print("Step 10 : Calculate final accuracy")
    print(broder)

    accuracy = accuracy_score(Y_test,Y_pred)
    print("Accuracy of model is : ",accuracy*100)


    # Step 11 : Display confusion matrix

    print(broder)
    print("Step 11 : Display confusion matrix")
    print(broder)

    cm = confusion_matrix(Y_test,Y_pred)

    print(cm)

    # Step 12 : Display Classification report

    print(broder)
    print("Step 12 : Display Classification report")
    print(broder)

    print(classification_report(Y_test,Y_pred))    

def main():

    broder = "-"*40
    print(broder)
    print("Wine Classifier using KNN")
    print(broder)

    MarvellousClassifier("WinePredictor.csv")

if __name__ == "__main__":
    main()    


# add featuresimport in code 