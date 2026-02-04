import pandas as pd 
from sklearn.model_selection import train_test_split

# load dataset
dataset = pd.read_csv(r"MachineLearning/DataPreprocessing/Datasets/iris.csv")

# analyse the dataset
print(dataset.columns)
print(dataset.head(5))

# split features and label
X = dataset[['sepal length (cm)','sepal width (cm)','petal length (cm)','petal width (cm)']]
y = dataset['target']

# split training and testing dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# analyse the train and test split
print(len(X_train), len(y_train))
print(len(X_test), len(y_test))