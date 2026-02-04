## Finding best set of Hyperparameters on Support Vector Machine
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler

RANDOM_SEED = 42

dataset = pd.read_csv(r"D:\VisualStudioCode\Python\AI\MachineLearning\EvaluationMetrics\GridSearchCV\Datasets\Social_Network_Ads.csv")
X, y = dataset.iloc[:,2:-1].values, dataset.iloc[:,-1].values
print(len(X), len(y))

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    random_state=RANDOM_SEED,
    test_size=0.25
)
print(len(X_train), len(X_test), len(y_train), len(y_test))

sc=StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

model=SVC(
    kernel="rbf",
    random_state=RANDOM_SEED
)
model.fit(X_train, y_train.ravel())
print(model, model.get_params())

y_pred = model.predict(X_test)

print(confusion_matrix(y_pred, y_test))
print(accuracy_score(y_pred, y_test))

# K-Fold Cross-Validation (k/cv = 10)
overall_accuracy = cross_val_score(model, X_train, y_train, cv=10)
# print(overall_accuracy)

# print(overall_accuracy.mean())      # tells bias or final accuracy
# print(overall_accuracy.std())       # tells variance or standard deviation


params = [{
    'C':[0.25, 0.5, 0.75, 1], 'kernel': ['linear']
},{
    'C':[0.25, 0.5, 0.75, 1], 'kernel':['rbf'], 'gamma':[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]
}]
gridSearch = GridSearchCV(
    estimator=model,
    param_grid=params,
    scoring='accuracy',
    cv=10,
    n_jobs=-1
)
gridSearch.fit(X_train, y_train)
print(gridSearch.best_score_)           # best accuracy
print(gridSearch.best_params_)          # best config
