import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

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

# apply feature scaling 
sc = StandardScaler()
X_train_scaled = sc.fit_transform(X_train)
X_test_scaled = sc.fit_transform(X_test)

print(len(X_train_scaled), len(X_test_scaled))

print(X_train[:5])
print(X_train_scaled[:5])


## NOTE
# Feature Scaling is a data preprocessing technique to make sure all the features (inputs) in your data
# are on a similar scale — especially when they have very different ranges.
# |Feature	   | Example Value|
# |------------|--------------|
# |Age	       | 22           |
# |Income ($)  | 50,000       |
# |____________|______________|
# If we don’t scale them, the model might think Income is more important,
# just because it has bigger numbers — even if Age matters just as much.
# 2 ways to apply feature scaling
#       1. Normalization (Min-Max scaling)
#           x' = x - Xmin/ Xmax - Xmin
#           Gives results between 0 and 1
#           Is more effective when there is a normal distribution in features
#       2. Standardisation (Z Score)
#           x' = x - mean(x)/stdDev(x)
#           Gives results between -3 and +3
#           Works most of the times
#           StandardScaler takes input as a 2D array  
#           We shouldn't use same StandardScaler() instance sc on features and labels both since
#               once sc is fit_transform() on features it will calculate the mean and stdDev of thr feature values
#               and if it is fit_transform() again on labels the values will be corrupted  
# Feature Scaling is important in SVM, KNN, Logistic Regression, Neural Networks 
# Feature Scaling is not required in Tree Based models(Decision Trees, Random Forests) bcoz the values get calulated at every node using some conditions.
#   Situation	                                    Use
#   Bounded features needed (e.g. 0 to 1)	        Normalization
#   Unbounded data with possible outliers	        Standardization
#   Distance-based models (KNN, KMeans)	            Normalization
#   Models using gradient descent	                Standardization
#   Data follows normal distribution	            Standardization