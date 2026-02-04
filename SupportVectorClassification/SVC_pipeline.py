import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# X = np.array([[-1, -1], [-2, -1], [1, 1], [2, 1]])
# y = np.array([1, 1, 2, 2])

dataset = pd.read_csv(r"D:\VisualStudioCode\Python\AI\MachineLearning\SupportVectorClassifier\Datasets\Social_Network_Ads.csv")
X, y = dataset.iloc[:,2:-1].values, dataset.iloc[:,-1:].values

pipe = make_pipeline(StandardScaler(), SVC(gamma='auto'))
pipe.fit(X, y.ravel())

Pipeline(steps=[('standardscaler', StandardScaler()),
                ('svc', SVC(gamma='auto'))])

print(pipe.predict([[30, 85000]]))