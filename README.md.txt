# House Price Prediction using KNN Regression

## Overview
Predict median house value using KNN Regression with features like location, rooms, population, and income.

## Dataset
Columns: longitude, latitude, housing_median_age, total_rooms, total_bedrooms, population, households, median_income, ocean_proximity
Target: median_house_value

## Algorithm
KNN Regression with RandomizedSearchCV for hyperparameter tuning.

## Workflow
1. Load dataset
2. Scale numerical features
3. Encode categorical features
4. Train-test split
5. Train KNN model and tune hyperparameters
6. Predict on test data
7. Evaluate with R2 score
8. Save model

## Evaluation
Training and testing R2 scores to check performance.

## Technologies
Python, Pandas, NumPy, Scikit-learn, Matplotlib, Joblib
