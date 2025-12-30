# IMPORT NEEDED LIBERIES
# ===================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.model_selection import RandomizedSearchCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, accuracy_score, r2_score


# DATASET:
# ====================
house_dataset=pd.read_csv(r"C:\Users\sivan\Desktop\ML_DATASET\KNN_REGRESSION\House_price_predication.csv ")
# print(house_dataset.columns)

x=house_dataset.drop("median_house_value", axis=1)
print(x.columns)
y=house_dataset["median_house_value"]


# EDA:
# ========================
# print("shape\n",house_dataset.shape)
# print("NULL_COUNT\n",house_dataset.isnull().sum())
# print("INFO\n",house_dataset.info())
# print("DESCRIBE\n",house_dataset.describe())
# print("HEAD\n",house_dataset.head())

# OUTLIERS REMOVING:
# ==========================================================
numerical_feature=x.select_dtypes(include=np.number)
# print("numerical_feature\n",numerical_feature)

sc=StandardScaler()
for  feature in numerical_feature:
    x[feature]=sc.fit_transform(x[[feature]])

for feature in numerical_feature:
    q1=x[feature].quantile(0.25)
    q2=x[feature].quantile(0.75)
    iqr = q2 - q1
    lower_bound=q1-1.5*iqr
    upper_bound=q2+1.5*iqr
    # print(x[feature].min(),x[feature].max())
    median_value = x[feature].median()
    x[feature] = x[feature].where((x[feature] >= lower_bound) & (x[feature] <= upper_bound))
    x[feature] = x[feature].fillna(median_value)
    # print(x[feature].min(),x[feature].max())

# CATEGORICAL COLUMNS:
# ==============================================
categorical_values=x.select_dtypes(exclude=np.number).columns
for  feature in categorical_values:
    le=LabelEncoder()
    x[feature]=le.fit_transform(x[feature])
# print(x.head())

# TRAIN TEST SPLIT
# ======================================
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2)


# MODEL BUILDING AND  RANDOIOMIZED_SEARCH
# ==================================================
model=KNeighborsRegressor()

param_grid={"n_neighbors":list(range(1,25)),
            "weights":["uniform"],
            "metric":["euclidean","manhattan"]}

random_search=RandomizedSearchCV(model,param_distributions=param_grid,n_iter=10,cv=5,scoring="neg_mean_squared_error")
random_search.fit(x_train,y_train)

best_parameter=random_search.best_params_
print("BEST_PARAMETER:\n",best_parameter)
best_model=random_search.best_estimator_

# MODEL_PREDICATION:
# ======================================================
y_pre=best_model.predict(x_test)

# OVERFITTING_UNDERFITTING CHECKING:
# =======================================================
training_accuracy=r2_score(y_train,best_model.predict(x_train))
print("TRAINING_ACCURACY:",training_accuracy)

testing_accuracy=r2_score(y_test,y_pre)
print("TESTING_ACCURACY:",testing_accuracy)

# MODEL_GRAPH:
# =========================================================
plt.scatter(y_test[0:10], y_pre[0:10])

# SAVED_MODEL:
# ==========================================================
import joblib

save_path = r"C:\Users\sivan\Desktop\ML_DATASET\KNN_REGRESSION\KNN_REGRESSION_SAVED_MODEL(HOUSE_PRICE_PRED).pkl"

joblib.dump(best_model,save_path)

print("MODEL_SAVED")