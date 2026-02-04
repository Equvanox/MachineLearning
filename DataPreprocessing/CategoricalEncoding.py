import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer

# load the dataset
dataset = pd.read_csv(r"DataPreprocessing/Datasets/titanic.csv")

# analyse the dataset
print(dataset.columns)
print(dataset.head(5))

# find categorical data(columns)
categorical_data = ['Pclass','Sex','SibSp','Parch','Embarked']

# create instance of ColumnTransformer using OneHotEncoder
ct = ColumnTransformer(transformers=[("encoder", OneHotEncoder(), categorical_data)], remainder="passthrough")

# get transformed features by using ct instance
transform = ct.fit_transform(dataset)
X = np.array(transform)

# get label by calling instance of LabelEncoder
lt = LabelEncoder()
y = lt.fit_transform(dataset['Survived'])

print(X)
print(y)


## NOTE 
# Categorical data meaning the data or in this case columns which can only have a small set of values, 
# like for example "gender" it can only have male or female, so "gender" column can be splitted into 2 columns
# "male" and "female" so to have only binary values, instead of string values
# another example can be, let's suppose we have data for only 3 countries, so instead of having a single column
# containing the string of country name, we can have 3 columns with name of each country having only binary(0,1) values.
# 
# We can perform encoding before splitting dataset into Features(X) and Labels(y) or on complete dataset also,
# preferably we should do it after we split into X and y, so it is easier to apply different transforms on both
# 
# We can Encode the Numerical data as well, but it will be splitted into as many columns as many unique values that
# numerical column can contain(i.e. if column contain values in range 0-3, then there will be 4 columns created for it)
#    
# Encoding for categorical data can be done in multiple steps
# 1. analyse the data and find categorical columns(opening the csv in excel and applying filter can help)
# 2. use ColumnTransformer to apply transformation on column data
# 3. ColumnTransformer asks for
#   * what operation to be performed - in this case "encoder"
#   * what algorithm to use for said operation - in this case "OneHotEncoder()"
#   * On which specific columns do these operations should be applicable
#   as 1st parameter of type Tuple
#   and 
#   what to be done to the rest of the columns(remainder) - in this case, we need to keep them so "passthrough" otherwise "drop"
#   as 2nd parameter
#
# Then use this ColumnTransformer instance to transform features into OneHotEncoding
# and use LabelEncoder instance to transform labels.
# If order matters for the labels then LabelEncoder will be used(e.g size of clothes)
# If order doesn't matter and categorical data is exists then apply ColumnTransformer with One Hot Encoder