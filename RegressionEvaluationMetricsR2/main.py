import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

RANDOM_SEED = 42

dataset = pd.read_csv(r"D:\VisualStudioCode\Python\AI\MachineLearning\RegressionEvaluationMetricsR2\Datasets\Data.csv")

X, y = dataset.iloc[:,:-1].values, dataset.iloc[:,-1:].values

# splitting into training and testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
print(len(X_train), len(X_test), len(y_train), len(y_test))

model = RandomForestRegressor(n_estimators=10, random_state=RANDOM_SEED)
model.fit(X_train, y_train)
# print(model, model.get_params())
# print(model.predict([[6.5]]))

# Evaluation Metrics(R squared)
y_pred = model.predict(X_test)
print(r2_score(y_test, y_pred))