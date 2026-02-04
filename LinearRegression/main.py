# Imports
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Random Seed
random_seed = 42

# Dataset
dataset_df = pd.read_csv(r"D:\VisualStudioCode\Python\AI\MachineLearning\LinearRegression\Datasets\Salary_Data.csv")
X = dataset_df.iloc[:,0].values
y = dataset_df.iloc[:,1].values

# Dataset Split
print(len(X))
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=random_seed)
print(len(X_train), len(y_train), len(X_test), len(y_test))

# Reshaping to Model
X_train = X_train.reshape(-1,1)
y_train = y_train.reshape(-1,1)

# Model Fitting
model = LinearRegression()
model.fit(X_train, y_train)
print(model, model.get_params())

# Inference
y_pred = model.predict(X_train)

# Visualize
plt.figure(figsize=(7,5))
plt.scatter(X_train, y_train, 3, 'r')
plt.plot(X_train, model.predict(X_train), color="blue")
plt.legend("Inference")
plt.show()

plt.figure(figsize=(7,5))
plt.scatter(X_test, y_test, 3, 'r')
plt.plot(X_test, model.predict(X_test.reshape(-1, 1)), color="blue")
plt.legend("Inference")
plt.show()


# my dataset is of years of exp to respective salaries, so how can i reshape to (1,-1) or (-1,1) ?
# ChatGPT said:
# Since your dataset consists of years of experience (X) as input and salaries (y) as output, you need to ensure that:
# X (years of experience) should be a 2D array with shape (-1, 1) because it represents multiple samples with one feature (years of experience).
# y (salaries) should be a 1D array since it represents the target values.