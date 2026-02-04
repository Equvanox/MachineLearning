import pandas as pd
import matplotlib.pyplot as plt
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler

dataset = pd.read_csv(r"SupportVectorRegression\Datasets\Position_Salaries.csv")
# print(dataset)

X = dataset.iloc[:,1:-1].values
y = dataset.iloc[:,-1:].values
# print(X, y)

X_sc = StandardScaler()
y_sc = StandardScaler()

# since StandardScaler takes input as a 2d array
# need to convert X and y into 2D arrays
X_2d = X.reshape(len(X), 1)
y_2d = y.reshape(len(y), 1)

X_scaled = X_sc.fit_transform(X_2d)
y_scaled = y_sc.fit_transform(y_2d)
# print(X, X_2d, X_scaled)
# print(y, y_2d, y_scaled)

model = SVR(kernel="rbf", epsilon=0)            # "linear","poly","precomputed","sigmoid","rbf"
model.fit(X_scaled, y_scaled.ravel())           # without ravel() also it works but gives a warning  DataConversionWarning: A column-vector y was passed when a 1d array was expected. Please change the shape of y to (n_samples, ), for example using ravel().
print(model, model.get_params())


# here we are passing a test value of level to predict the salary 
# the X(level) has to be passed as a scaled value hence => X_sc.transform([[5.8]])
# the predicted output will also be in scaled form since we trained our model on that
# so to get actual salary we have to undo scaling transformation hence => y_sc.inverse_transform
# and .reshape(-1,1) is just to remove shape error
y_pred = y_sc.inverse_transform(model.predict(X_sc.transform([[5.8]])).reshape(-1,1))
print(y_pred)


plt.figure(figsize=(7,5))
plt.scatter(X, y, color="red")
plt.plot(X, y_sc.inverse_transform(model.predict(X_sc.transform(X_2d)).reshape(-1,1)), color="blue")
plt.xlabel("Level")
plt.ylabel("Salary")
plt.show()