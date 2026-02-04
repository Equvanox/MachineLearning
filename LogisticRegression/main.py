import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.linear_model import LogisticRegression

# random seed
RANDOM_SEED = 42

# importing dataset
dataset = pd.read_csv(r"D:\VisualStudioCode\Python\AI\MachineLearning\LogisticRegression\Datasets\Social_Network_Ads.csv")
# print(dataset)

# splitting features and labels
X, y = dataset.iloc[:,2:-1].values, dataset.iloc[:,-1:].values

# splitting dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
print(len(X_train), len(X_test), len(y_train), len(y_test))
print(X_train[:5], X_test[:5])

# Standardisation (needed in logistics regression and is evident from dataset)
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)
print(X_train[:5], X_test[:5])

# model 
model = LogisticRegression()
model.fit(X_train, y_train.ravel())
print(model, model.get_params())

# single prediction
y_pred = model.predict([[30, 18500]])
print(y_pred)

# predict test set
y_pred = model.predict(X_test)                          # generating the prediction series, will be in 1D
# print("t ", y_pred.shape)
# print("test ", y_pred.reshape(len(y_pred),1).shape)
np.set_printoptions(precision=2)                        # setting decimal value print(only until 2 places)
print(np.concatenate((                                  # to display side by side
    y_pred.reshape(len(y_pred),1),                      # changing the shape of prediction from (80,) to 80 rows and 1 column (80,1)
    y_test.reshape(len(y_test),1)                       # changing the shape of true values to (80,1), already (80,1)
),1))                                                   # axis on which these should be concatenated 0 => horizontal, 1 => vertical


# Evaluation Metrics
print(confusion_matrix(y_true=y_test, y_pred=y_pred))
print(accuracy_score(y_pred=y_pred, y_true=y_test))

# training set visualisation
X_set, y_set = sc.inverse_transform(X_train), y_train
y_set = y_set.ravel()
X1, X2 = np.meshgrid(
    np.arange(start=X_set[:,0].min() - 10, stop=X_set[:,0].max() + 10, step=0.25),
    np.arange(start=X_set[:,1].min() - 1000, stop=X_set[:,1].max() + 1000, step=0.25)
)
plt.contourf(X1,X2, model.predict(sc.transform(np.array([X1.ravel(), X2.ravel()]).T)).reshape(X1.shape), alpha=0.75, cmap=plt.cm.RdYlBu)
plt.xlim(X1.min(), X1.max())
plt.ylim(X2.min(), X2.max())
for i, j in enumerate(np.unique(y_set)):
    plt.scatter(X_set[y_set == j, 0], X_set[y_set == j, 1], c=ListedColormap(('red','green'))(i), label=j)
plt.title("Logistic Regression (Training Set)")
plt.xlabel("Age")
plt.ylabel("Salary")
plt.legend()
plt.show()


# testing set visualisation
X_set, y_set = sc.inverse_transform(X_test), y_test
y_set = y_set.ravel()
X1, X2 = np.meshgrid(
    np.arange(start=X_set[:,0].min() - 10, stop=X_set[:,0].max() + 10, step=0.25),
    np.arange(start=X_set[:,1].min() - 1000, stop=X_set[:,1].max() + 1000, step=0.25)
)
plt.contourf(X1,X2, model.predict(sc.transform(np.array([X1.ravel(), X2.ravel()]).T)).reshape(X1.shape), alpha=0.75, cmap=plt.cm.RdYlBu)
plt.xlim(X1.min(), X1.max())
plt.ylim(X2.min(), X2.max())
for i, j in enumerate(np.unique(y_set)):
    plt.scatter(X_set[y_set == j, 0], X_set[y_set == j, 1], c=ListedColormap(('red','green'))(i), label=j)
plt.title("Logistic Regression (Testing Set)")
plt.xlabel("Age")
plt.ylabel("Salary")
plt.legend()
plt.show()