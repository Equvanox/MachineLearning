import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

dataset = pd.read_csv(r"PolynomialLinearRegression\Datasets\Position_Salaries.csv")
# print(dataset)
X = dataset.iloc[:,1:-1]
y = dataset.iloc[:,-1:]
# print(X, y)

l_model = LinearRegression()
l_model.fit(X, y)

plt.figure(figsize=(7,5))
plt.scatter(X, y, c='red')
plt.plot(X, l_model.predict(X))
plt.xlabel("X")
plt.ylabel("y")
plt.title("Linear Regression Model")
# plt.show()

transform = PolynomialFeatures(degree=2)
p_X = transform.fit_transform(X)
p_model = LinearRegression()
p_model.fit(p_X, y)

plt.figure(figsize=(7,5))
plt.scatter(X, y, c="r")
plt.plot(X, p_model.predict(p_X))
plt.xlabel("Years of Exp")
plt.ylabel("Salary")
plt.title("Polynomial Linear Regression Model")
plt.show()