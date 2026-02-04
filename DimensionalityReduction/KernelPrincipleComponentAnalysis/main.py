## Applying Dimensionality Rediuction - K PCA on Logistic Regression
## Same as PCA, difference is here we use kernel 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import KernelPCA

RANDOM_SEED = 42

dataset = pd.read_csv(r"D:\VisualStudioCode\Python\AI\MachineLearning\DimensionalityReduction\KernelPrincipleComponentAnalysis\Datasets\wine.csv")
X, y = dataset.iloc[:,1:].values, dataset.iloc[:,0:1].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, random_state=RANDOM_SEED, test_size=0.2
)
print(len(X_train), len(X_test), len(y_train), len(y_test))

sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)


## Principle Component Analysis
pca = KernelPCA(n_components=2, kernel="rbf")
X_train = pca.fit_transform(X_train)
X_test = pca.transform(X_test)


model = LogisticRegression(random_state=RANDOM_SEED)
model.fit(X_train, y_train.ravel())
print(model, model.get_params())

y_pred = model.predict(X_test)

print(confusion_matrix(y_pred, y_test))
print(accuracy_score(y_pred, y_test))

X_set, y_set =  X_test, y_test
y_set = y_set.ravel()
X1, X2 = np.meshgrid(
    np.arange(start=X_set[:,0].min() - 1, stop=X_set[:,0].max() + 1, step=0.01),
    np.arange(start=X_set[:,1].min() - 1, stop=X_set[:,1].max() + 1, step=0.01)
)
plt.contourf(X1,X2, model.predict(np.array([X1.ravel(), X2.ravel()]).T).reshape(X1.shape), alpha=0.75, cmap=ListedColormap(('red','green','blue')))
plt.xlim(X1.min(), X1.max())
plt.ylim(X2.min(), X2.max())
for i, j in enumerate(np.unique(y_set)):
    plt.scatter(X_set[y_set == j, 0], X_set[y_set == j, 1], c=ListedColormap(('red','green','blue'))(i), label=j)
plt.title("Logistic Regression with PCA (Testing Set)")
plt.xlabel("Principle Component 1")
plt.ylabel("Principle COmponent 2")
plt.legend()
plt.show()