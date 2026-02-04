import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor

RANDOM_SEED = 42

dataset = pd.read_csv(r"DecisionTreeRegression\Datasets\Position_Salaries.csv")
# print(dataset)

X = dataset.iloc[:, 1:-1].values
y = dataset.iloc[:, -1:].values

model = DecisionTreeRegressor(random_state=RANDOM_SEED)
model.fit(X, y)
print(model, model.get_params())

y_pred = model.predict([[6.5]])
print(y_pred)

plt.figure(figsize=(7,5))
X_grid = np.arange(min(X), max(X), 0.1).reshape(-1, 1)
plt.scatter(X, y, c="red")
plt.plot(X_grid, model.predict(X_grid), color="blue")
plt.show()