import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer

# read dataset
dataset = pd.read_csv(r"MachineLearning/DataPreprocessing/Datasets/pima-indians-diabetes.csv")

# analyse dataset
print(dataset.columns)
print(dataset.head(5))

# find missing values
print(dataset.isnull().sum())

# create instance of imputer for replacing 'NAN' values with mean of that column
imp = SimpleImputer(missing_values=np.nan, strategy="mean")

# fit the imputer instance on dataset
imp.fit(dataset)

# transform the fitted dataset
imputed_dataset = imp.transform(dataset)
print(imputed_dataset)