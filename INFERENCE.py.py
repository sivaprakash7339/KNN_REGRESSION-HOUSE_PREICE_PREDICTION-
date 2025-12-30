import pandas as pd
import joblib
import numpy as np


# MODEL:
# ======================================
model = joblib.load(r"C:\Users\sivan\Desktop\ML_DATASET\KNN_REGRESSION\KNN_REGRESSION_SAVED_MODEL(HOUSE_PRICE_PRED).pkl")

user_input = input ("Enter==>>:longitude,latitude,housing_median_age,total_rooms,total_bedrooms,population,household,median_income,ocean_proximity \n")

# STRING_TO_LIST
user_input = list(map(float,user_input.split(",")))
print(user_input)

# LIST_TO_ARRAY_TO_2DIM
user_input = np.array(user_input).reshape(1, -1)
out = model.predict(user_input)

print(f"HOUSE_PRED {out[0]}.RS")
