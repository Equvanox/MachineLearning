import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor

# random seed
RANDOM_SEED = 42

# dataset
dataset = pd.read_csv(r"D:\VisualStudioCode\Python\AI\MachineLearning\RandomForestRegression\Datasets\Position_Salaries.csv")
# print(dataset)

# separating features and labels
X, y = dataset.iloc[:,1:-1].values, dataset.iloc[:,-1:].values
print(X, y)

# model
model = RandomForestRegressor(n_estimators=10, random_state=RANDOM_SEED)
model.fit(X, y)
print(model, model.get_params())

# prediction
print(model.predict([[6.5]]))

# visualization
plt.figure(figsize=(7,5))
X_grid = np.arange(min(X), max(X), 0.1).reshape(-1,1)
plt.scatter(X, model.predict(X), c="r")
plt.plot(X_grid, model.predict(X_grid), color="b")
plt.show()