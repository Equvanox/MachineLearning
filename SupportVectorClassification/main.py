import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler

RANDOM_SEED = 42

dataset = pd.read_csv(r"D:\VisualStudioCode\Python\AI\MachineLearning\SupportVectorClassification\Datasets\Social_Network_Ads.csv")
X, y = dataset.iloc[:,2:-1].values, dataset.iloc[:,-1].values
print(len(X), len(y))

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    random_state=RANDOM_SEED,
    test_size=0.25
)
print(len(X_train), len(X_test), len(y_train), len(y_test))

# StandardScaler do take features as 2D arrays, but here the features are already in 2D
# print(X_train.shape, X_test.shape)     # (320, 2) (80, 2)
sc=StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

model=SVC(
    # kernel="linear",
    kernel="rbf",
    random_state=RANDOM_SEED
)
model.fit(X_train, y_train.ravel())
print(model, model.get_params())

y_pred = model.predict(sc.transform([[30,87000]]))
print(y_pred)

y_pred = model.predict(X_test)
print(np.concatenate((
    y_pred.reshape(len(y_pred),1),
    y_test.reshape(len(y_test),1)
),1))

print(confusion_matrix(y_pred, y_test))
print(accuracy_score(y_pred, y_test))

# X_set, y_set = sc.inverse_transform(X_train), y_train
# y_set = y_set.ravel()
# X1, X2 = np.meshgrid(
#     np.arange(start=X_set[:,0].min() - 10, stop=X_set[:,0].max() + 10, step=0.25),
#     np.arange(start=X_set[:,1].min() - 1000, stop=X_set[:,1].max() + 1000, step=0.25)
# )
# plt.contourf(X1,X2, model.predict(sc.transform(np.array([X1.ravel(), X2.ravel()]).T)).reshape(X1.shape), alpha=0.75, cmap=plt.cm.RdYlBu)
# plt.xlim(X1.min(), X1.max())
# plt.ylim(X2.min(), X2.max())
# for i, j in enumerate(np.unique(y_set)):
#     plt.scatter(X_set[y_set == j, 0], X_set[y_set == j, 1], c=ListedColormap(('red','green'))(i), label=j)
# plt.title("Support Vector Classifier (Training Set)")
# plt.xlabel("Age")
# plt.ylabel("Salary")
# plt.legend()
# plt.show()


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
plt.title("Support Vector Classifier (Testing Set)")
plt.xlabel("Age")
plt.ylabel("Salary")
plt.legend()
plt.show()