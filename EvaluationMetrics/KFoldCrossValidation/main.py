## Calculating Evaluation Metrics on Logistic Regression
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA

RANDOM_SEED = 42

dataset = pd.read_csv(r"D:\VisualStudioCode\Python\AI\MachineLearning\EvaluationMetrics\KFoldCrossValidation\Datasets\wine.csv")
X, y = dataset.iloc[:,1:].values, dataset.iloc[:,0:1].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, random_state=RANDOM_SEED, test_size=0.2
)
print(len(X_train), len(X_test), len(y_train), len(y_test))

sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)


## Principle Component Analysis
pca = PCA(n_components=2)
X_train = pca.fit_transform(X_train)
X_test = pca.transform(X_test)


model = LogisticRegression(random_state=RANDOM_SEED)
model.fit(X_train, y_train.ravel())
print(model, model.get_params())

y_pred = model.predict(X_test)

print(confusion_matrix(y_pred, y_test))
print(accuracy_score(y_pred, y_test))

# K-Fold Cross-Validation (k/cv = 10)
overall_accuracy = cross_val_score(model, X_train, y_train, cv=10)
print(overall_accuracy)

print(overall_accuracy.mean())      # tells bias or final accuracy
print(overall_accuracy.std())       # tell variance or standard deviation