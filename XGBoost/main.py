import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score
from xgboost import XGBRegressor, XGBClassifier

RANDOM_SEED = 42

dataset = pd.read_csv(r"D:\VisualStudioCode\Python\AI\MachineLearning\XGBoost\Datasets\Data.csv")
dataset.iloc[:,-1] = dataset.iloc[:,-1].replace(2,0).replace(4,1)
X, y = dataset.iloc[:,:-1].values, dataset.iloc[:,-1:].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_SEED
)

# XGBoost Model
# model = XGBRegressor()
model = XGBClassifier()
model.fit(X_train, y_train)
print(model, model.get_params())

y_pred = model.predict(X_test)
print(confusion_matrix(y_pred, y_test))
print(accuracy_score(y_pred, y_test))