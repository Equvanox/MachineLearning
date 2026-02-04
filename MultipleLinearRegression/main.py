# Imports
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Random Seed
RANDOM_SEED = 42

# Dataset
dataset_df = pd.read_csv(r"MultipleLinearRegression\Datasets\50_Startups.csv")
# print(dataset_df)


# Splitting Feature(independent variable) and Label/Class(dependent variable)
# print(dataset_df.iloc[:,:-1], dataset_df.iloc[:,-1:])
X = dataset_df.iloc[:,:-1]
y = dataset_df.iloc[:,-1:]


# Data Preprocessing (Categorical Encoding/ OneHotEncoding)
categorical_data = ['State']
ct = ColumnTransformer(transformers=[('encoder', OneHotEncoder(), categorical_data)], remainder="passthrough")
# ct = ColumnTransformer(transformers=[('encoder', OneHotEncoder(), [3])], remainder="passthrough")  # index can also be given instead of list
X = np.array(ct.fit_transform(X))
# print(X)                              # Categorical Encoded "State" column turned inro 3 columns and appended at the begining


# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_SEED)
print(len(X_train), len(y_train), len(X_test), len(y_test))


# Model
model = LinearRegression()
model.fit(X_train, y_train)
print(model)
print(model.get_params())


# Inference and Visualization
y_pred = model.predict(X_test)
# print(y_pred[0], y_test.iloc[0])
np.printoptions(precision=0.2)
print(np.concatenate((y_pred, y_test), 1))